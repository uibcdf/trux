"""Private synchronous CUDA sessions for prepared XYZ arrays and fixed weights."""

import ctypes as ct
import operator
import threading
import weakref
from pathlib import Path

import numpy as np

from .resident import MODES, Device, unpack


def bounded(a):
    mag = np.abs(a)
    if not ((mag == 0) | ((mag >= 2.0**-100) & (mag <= 2.0**100))).all():
        raise ValueError("outside the validated input range")


def positions(x, sites, frames, dtype):
    if not isinstance(x, np.ndarray) or x.dtype != dtype or x.ndim not in (2, 3):
        raise ValueError("expected a matching XYZ buffer")
    if not x.flags.c_contiguous or not x.flags.aligned or x.shape[-2:] != (sites, 3):
        raise ValueError("expected contiguous XYZ rows in fixed particle order")
    a = x[None] if x.ndim == 2 else x
    if not 1 <= len(a) <= frames:
        raise ValueError("invalid chunk length")
    bounded(a)
    return a


def weights_copy(weights, sites, dtype):
    if weights is None:
        return None
    if (
        not isinstance(weights, np.ndarray)
        or weights.shape != (sites,)
        or weights.dtype != dtype
    ):
        raise ValueError("expected one fixed weight per site in input precision")
    w = weights.copy()
    bounded(w)
    w.flags.writeable = False
    return w


def bind(library, name, *args):
    fn = getattr(library, "trx_stream_" + name)
    fn.argtypes = args
    fn.restype = ct.c_char_p
    return fn


def check(error):
    if error:
        raise RuntimeError(error.decode())


class Session:
    """Fixed device, particle order, precision and weights. Outputs own their arrays.

    Calls on one session are serialized. The caller keeps the input buffer
    stable until update returns. No previous coordinates or cells are needed
    to reconstruct the next frame.
    """

    def __init__(
        self,
        library: Path,
        sites,
        *,
        weights=None,
        mode="mixed",
        frames=1,
        step=None,
        reuse_candidates=False,
    ):
        n, b = operator.index(sites), operator.index(frames)
        step = n if step is None else operator.index(step)
        gpu = Device(library)
        if mode not in MODES or not (
            4 <= n <= gpu.max_sites
            and 1 <= b <= 256
            and b * n <= 262144
            and 1 <= step <= n
        ):
            raise ValueError("invalid session configuration")
        self._dtype = np.dtype("f4" if mode == "single" else "f8")
        self._n, self._batch, self._step = n, b, step
        self._weights = weights_copy(weights, n, self._dtype)
        self._lock = threading.Lock()
        self._meta = np.empty(5 * b + 1, dtype="u4")
        self._out = np.empty((12 * n * b, 4), dtype="i4")
        module = ct.CDLL(str(library.resolve()))
        ptr, uint = ct.c_void_p, ct.c_uint
        start = bind(
            module,
            "open",
            ct.c_char_p,
            uint,
            uint,
            uint,
            ptr,
            uint,
            ct.POINTER(ptr),
            ct.POINTER(ct.c_size_t),
        )
        self._send = bind(module, "update", ptr, ptr, uint, uint, ptr, ptr)
        close = bind(module, "close", ptr)
        self._handle = ptr()
        size = ct.c_size_t()
        check(
            start(
                gpu.uid,
                b,
                n,
                MODES.index(mode),
                None if weights is None else self._weights.ctypes.data,
                int(bool(reuse_candidates)),
                ct.byref(self._handle),
                ct.byref(size),
            )
        )
        self._release = weakref.finalize(self, close, self._handle)
        self.device_bytes = size.value
        self.last_stats = None

    def update(self, xyz):
        """Return one (cells, hidden) pair for 2D input or a list for 3D input."""
        with self._lock:
            if not self._release.alive:
                raise RuntimeError("session closed")
            p = positions(xyz, self._n, self._batch, self._dtype)
            b = len(p)
            header = self._meta[: 5 * b + 1]
            out = self._out[: 12 * b * self._n]
            self.last_stats = None
            check(
                self._send(
                    self._handle,
                    p.ctypes.data,
                    b,
                    self._step,
                    header.ctypes.data,
                    out.ctypes.data,
                )
            )
            self.last_stats = header[:-1].reshape(-1, 5)[:, [0, 3, 4]].copy()
            if np.any(self.last_stats[:, 0] & 8):
                raise RuntimeError("invalid CUDA topology")
            w = (
                None
                if self._weights is None
                else np.broadcast_to(self._weights, p.shape[:2])
            )
            results = unpack(p, w, header, out)
            return results[0] if xyz.ndim == 2 else results

    def close(self):
        with self._lock:
            self._meta = self._out = self._weights = None
            check(self._release())

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
