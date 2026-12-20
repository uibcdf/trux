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
    to reconstruct the next frame. Optional site_order maps internal
    slots to caller indices. The session copies it once. Positions,
    weights and results always use caller indices at the boundary.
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
        buffers=0,
        collect=None,
        compact=False,
        site_order=None,
        defer_buffers=False,
    ):
        n, b = operator.index(sites), operator.index(frames)
        step = n if step is None else operator.index(step)
        depth = operator.index(buffers)
        if defer_buffers and not depth:
            raise ValueError("deferred transfers require a buffer depth")
        if compact and not depth:
            raise ValueError("compact transfers require pinned buffers")
        gpu = Device(library)
        if mode not in MODES or not (
            0 <= depth <= 2
            and 4 <= n <= gpu.max_sites
            and 1 <= b <= 256
            and b * n <= 262144
            and 1 <= step <= n
        ):
            raise ValueError("invalid session configuration")
        self._dtype = np.dtype("f4" if mode == "single" else "f8")
        self._n, self._batch, self._step = n, b, step
        self._weights = weights_copy(weights, n, self._dtype)
        self._lock = threading.RLock()
        self._depth = depth
        self._index_type = ct.c_uint16 if compact else ct.c_int32
        self._prime = bool(reuse_candidates)
        self._collect = collect
        self._meta = np.empty(5 * b + 1, dtype="u4")
        self._out = np.empty((12 * n * b, 4), dtype="i4")
        module = ct.CDLL(str(library.resolve()))
        ptr, uint = ct.c_void_p, ct.c_uint
        if site_order is not None:
            if (
                not isinstance(site_order, np.ndarray)
                or site_order.dtype != np.uint16
                or site_order.shape != (n,)
            ):
                raise ValueError("expected one uint16 index per site")
            site_order = site_order.copy()
        start = bind(
            module,
            "open" if site_order is None else "open_ordered",
            ct.c_char_p,
            uint,
            uint,
            uint,
            ptr,
            uint,
            ct.POINTER(ptr),
            ct.POINTER(ct.c_size_t),
            *((ptr,) if site_order is not None else ()),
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
                *((site_order.ctypes.data,) if site_order is not None else ()),
            )
        )
        self._release = weakref.finalize(self, close, self._handle)
        self.device_bytes = size.value
        self.last_stats = None
        self.pinned_bytes = 0
        self._enable_buffers = None
        if depth:
            suffix = "16" if compact else ""
            count = ct.POINTER(ct.c_size_t)
            try:
                self._enable_buffers = bind(
                    module, "buffers" + suffix, ptr, uint, count, count
                )
                self._submit = bind(module, "submit", ptr, uint, ptr, uint, uint)
                self._receive = bind(
                    module, "receive" + suffix, ptr, uint, uint, ptr, ct.POINTER(ptr)
                )
                if not defer_buffers:
                    self._allocate_buffers()
            except BaseException:
                self.close()
                raise

    def _allocate_buffers(self):
        extra, pinned = ct.c_size_t(), ct.c_size_t()
        # Native enable releases every partially allocated slot on failure.
        # Leave the function available so a later sequence can retry.
        check(
            self._enable_buffers(
                self._handle, self._depth, ct.byref(extra), ct.byref(pinned)
            )
        )
        self.device_bytes += extra.value
        self.pinned_bytes = pinned.value
        self._enable_buffers = None

    def _decode(self, p, header, out):
        self.last_stats = header[:-1].reshape(-1, 5)[:, [0, 3, 4]].copy()
        if np.any(self.last_stats[:, 0] & 8):
            raise RuntimeError("invalid CUDA topology")
        w = (
            None
            if self._weights is None
            else np.broadcast_to(self._weights, p.shape[:2])
        )
        return unpack(p, w, header, out, collect=self._collect)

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
            if not header[0]:
                self._prime = False
            results = self._decode(p, header, out)
            return results[0] if xyz.ndim == 2 else results

    def _take(self, index, p):
        b = len(p)
        header = self._meta[: 5 * b + 1]
        ptr = ct.c_void_p()
        check(self._receive(self._handle, index, b, header.ctypes.data, ct.byref(ptr)))
        # A borrowed view is valid until the next submission to this slot.
        # unpack copies the finite cells before that happens.
        block = (self._index_type * (48 * b * self._n)).from_address(ptr.value)
        return self._decode(p, header, np.ctypeslib.as_array(block).reshape(-1, 4))

    def sequence(self, xyz):
        """Process an ordered (frames, sites, 3) array in bounded groups.

        buffers=0 runs update sequentially. With one or two pinned slots
        the GPU still owns a single mesh workspace. Two slots allow the
        next input and the previous output to travel during construction.
        compact=True transfers finite IDs as uint16 and returns owned int32 arrays.
        With defer_buffers=True reserve slots at the first pipelined batch.
        Single-frame calls and synchronous cache priming need no slots.
        Keep the array stable until the complete ordered result returns.
        """
        with self._lock:
            if not self._release.alive:
                raise RuntimeError("session closed")
            if not isinstance(xyz, np.ndarray) or xyz.ndim != 3 or not len(xyz):
                raise ValueError("expected a nonempty array of frames")
            chunks = range(0, len(xyz), self._batch)
            result, stats = [], []
            self.last_stats = None
            pending = []
            try:
                for i in chunks:
                    p = xyz[i : i + self._batch]
                    if (
                        not self._depth
                        or self._prime
                        or (self._enable_buffers is not None and len(xyz) == 1)
                    ):
                        result.extend(self.update(p))
                        stats.append(self.last_stats)
                        continue
                    positions(p, self._n, self._batch, self._dtype)
                    if self._enable_buffers is not None:
                        self._allocate_buffers()
                    slot = (i // self._batch) % self._depth
                    pending.append((slot, p))
                    check(
                        self._submit(
                            self._handle, slot, p.ctypes.data, len(p), self._step
                        )
                    )
                    if len(pending) == self._depth:
                        result.extend(self._take(*pending[0]))
                        stats.append(self.last_stats)
                        pending.pop(0)
                while pending:
                    result.extend(self._take(*pending[0]))
                    stats.append(self.last_stats)
                    pending.pop(0)
            except BaseException:
                # A failed receive may leave another copy in flight. Drain
                # native work before releasing the pinned storage.
                if pending:
                    self.close()
                self.last_stats = None
                raise
            self.last_stats = np.concatenate(stats)
            return result

    def close(self):
        with self._lock:
            self._meta = self._out = self._weights = None
            check(self._release())

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
