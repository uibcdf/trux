"""Private CPU and CUDA construction on disjoint frames of the same trajectory."""

import operator
import os
from concurrent.futures import ThreadPoolExecutor, wait
from threading import Lock, get_native_id
from time import perf_counter_ns as now

import numpy as np
import trux as trx

from .stream import Session, positions


def host_frame(x, w):
    """Widen explicit binary32 values before strict, one-core construction."""
    start = now()
    result = trx._native._host_frame(np.ascontiguousarray(x, dtype="f8"), w)
    return result, (start, now(), get_native_id())


def dispatch(gpu, pool, xyz, weights, count):
    """Use a contiguous device prefix and a bounded CPU suffix in input order."""
    split = len(xyz) - count
    if not 0 < count < len(xyz):
        raise ValueError("both devices must receive work")
    jobs = []
    try:
        for frame in xyz[split:]:
            jobs.append(pool.submit(host_frame, frame, weights))
        start = now()
        results = gpu.sequence(xyz[:split])
        end = now()
        spans = []
        for i, future in enumerate(jobs, split):
            try:
                result, span = future.result()
            except Exception as exc:
                exc.add_note(f"CPU frame {i} of the current sequence")
                raise
            results.append(result)
            spans.append(span)
        joined = now()
    finally:
        # Even on a submission failure, do not return the input buffer to
        # the caller while a worker could still be reading it.
        wait(jobs)
    if len(results) != len(xyz):
        raise RuntimeError("incomplete hybrid sequence")
    # Intersection of host call intervals with the device service window.
    # This cannot establish which CUDA instruction executed at any instant.
    overlap = sum(max(0, min(end, b) - max(start, a)) for a, b, _ in spans)
    # Clock the complete collection loop separately from the portion
    # during which the last host frame was still being constructed.
    first = min(a for a, _, _ in spans)
    last = max(b for _, b, _ in spans)
    stats = dict(
        host=count,
        device=split,
        workers=len({tid for _, _, tid in spans}),
        device_ns=end - start,
        host_span_ns=last - first,
        host_start_ns=first - start,
        host_end_ns=last - start,
        host_lag_ns=max(0, last - end),
        join_ns=joined - end,
        overlap_worker_ns=overlap,
        status=gpu.last_stats[:, 0].tolist(),
    )
    return results, stats


class HybridSession:
    """Reserve one host core for CUDA service and explicit workers for geometry."""

    def __init__(
        self, library, sites, *, frames, workers, weights=None, mode="mixed", **options
    ):
        workers = operator.index(workers)
        available = (
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else os.cpu_count() or 1
        )
        if not 1 <= workers < available:
            raise ValueError("reserve a CPU for device service")
        self._lock = Lock()
        self._device = Session(
            library, sites, weights=weights, mode=mode, frames=frames, **options
        )
        try:
            fixed = self._device._weights
            self._weights = (
                None if fixed is None else np.ascontiguousarray(fixed, dtype="f8")
            )
            self._pool = ThreadPoolExecutor(max_workers=workers)
        except BaseException:
            self._device.close()
            raise
        self.last_stats = None

    @property
    def device_bytes(self):
        return self._device.device_bytes

    @property
    def pinned_bytes(self):
        return self._device.pinned_bytes

    def prime(self, frame):
        return self.update(frame)

    def update(self, frame):
        """Serve one arriving frame immediately, without changing the split model."""
        with self._lock:
            if not self._pool:
                raise RuntimeError("session closed")
            if not isinstance(frame, np.ndarray) or frame.ndim != 2:
                raise ValueError("expected one frame")
            self.last_stats = None
            result = self._device.update(frame)
            self.last_stats = dict(status=self._device.last_stats[:, 0].tolist())
            return result

    def sequence(self, xyz, *, host_frames):
        with self._lock:
            if not self._pool:
                raise RuntimeError("session closed")
            self.last_stats = None
            gpu = self._device
            count = operator.index(host_frames)
            if (
                not isinstance(xyz, np.ndarray)
                or xyz.ndim != 3
                or not 0 < count < len(xyz)
                or count > gpu._batch
            ):
                raise ValueError("invalid hybrid split")
            # The device validates its own slices as it submits them.
            positions(xyz[-count:], gpu._n, gpu._batch, gpu._dtype)
            results, self.last_stats = dispatch(
                gpu, self._pool, xyz, self._weights, count
            )
            return results

    def close(self):
        with self._lock:
            if self._pool:
                self._pool.shutdown(wait=True)
                self._pool = self._weights = None
                self._device.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
