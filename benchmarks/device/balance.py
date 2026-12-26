"""Predict a bounded CPU suffix from earlier calls on a fixed CUDA session."""

import operator
from time import perf_counter_ns as now

import numpy as np

from .hybrid import HybridSession, dispatch
from .stream import positions


class Balance:
    """Track elapsed time per CPU wave and per effective GPU frame."""

    def __init__(self, width, workers):
        self.width = operator.index(width)
        self.workers = operator.index(workers)
        if min(self.width, self.workers) < 1:
            raise ValueError("positive group and worker counts required")
        self.wave_ns = self.frame_ns = None
        self.skipped = 0

    def units(self, frames):
        # A partial group shares the same setup and launch path. Interpolate
        # halfway between proportional cost and the cost of a full group.
        tail = frames % self.width
        return frames + (self.width - tail) / 2 if tail else frames

    def waves(self, host):
        return (host + self.workers - 1) // self.workers

    def choose(self, frames):
        if frames <= self.width:
            return 0
        if self.wave_ns is None or self.skipped >= 8:
            # Only probe on a long call. Its outputs are part of the result.
            if frames >= 3 * self.width:
                return min(self.workers, self.width)
            if self.wave_ns is None:
                return 0
        return self.predict(frames, range(1, self.width + 1))

    def predict(self, frames, counts):
        """Choose only if the predicted joint time beats device service by 5%."""
        best = 0
        limit = 0.95 * self.frame_ns * self.units(frames)
        for count in counts:
            finish = max(
                self.waves(count) * self.wave_ns,
                self.units(frames - count) * self.frame_ns,
            )
            if finish < limit:
                best, limit = count, finish
        return best

    def observe(self, stats):
        # CPU recovery in the prefix can distort both service rates.
        if any(stats["status"]):
            return
        host, device = stats["host"], stats["device"]
        if device >= self.width:
            sample = stats["device_ns"] / self.units(device)
            self.frame_ns = (
                sample if self.frame_ns is None else (sample + self.frame_ns) / 2
            )
        if host:
            sample = stats["host_span_ns"] / self.waves(host)
            self.wave_ns = (
                sample if self.wave_ns is None else (sample + self.wave_ns) / 2
            )
            self.skipped = 0
        elif device >= 3 * self.width:
            self.skipped += 1


class BalancedSession(HybridSession):
    """Allow device-only calls when the host would delay completion."""

    def __init__(self, library, sites, *, frames, workers, **options):
        self._balance = Balance(frames, workers)
        super().__init__(library, sites, frames=frames, workers=workers, **options)

    def _plan(self, xyz):
        """Return the CPU count, validated tail length and extra timing data."""
        return self._balance.choose(len(xyz)), 0, {}

    def sequence(self, xyz):
        with self._lock:
            if not self._pool:
                raise RuntimeError("session closed")
            self.last_stats = None
            if not isinstance(xyz, np.ndarray) or xyz.ndim != 3 or not len(xyz):
                raise ValueError("expected a nonempty array of frames")
            gpu = self._device
            count, checked, timing = self._plan(xyz)
            if count:
                # Finish validating the CPU suffix before launching geometry.
                # Keep validation scratch bounded by the device group size.
                if not 0 < count < len(xyz):
                    raise ValueError("invalid predicted split")
                stop = len(xyz) - checked
                for start in range(len(xyz) - count, stop, gpu._batch):
                    positions(
                        xyz[start : min(stop, start + gpu._batch)],
                        gpu._n,
                        gpu._batch,
                        gpu._dtype,
                    )
                results, stats = dispatch(gpu, self._pool, xyz, self._weights, count)
            else:
                start = now()
                results = gpu.sequence(xyz)
                stats = dict(
                    host=0,
                    device=len(xyz),
                    workers=0,
                    device_ns=now() - start,
                    host_span_ns=0,
                    host_start_ns=0,
                    host_end_ns=0,
                    host_lag_ns=0,
                    join_ns=0,
                    overlap_worker_ns=0,
                    status=gpu.last_stats[:, 0].tolist(),
                )
            stats.update(timing)
            self._balance.observe(stats)
            self.last_stats = stats
            return results
