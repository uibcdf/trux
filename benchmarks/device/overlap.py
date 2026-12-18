"""Detect simultaneous validation work despite staggered thread startup."""

from functools import partial
from threading import Barrier, BrokenBarrierError

from .adaptive import AdaptiveSession, capacity, check_slice, scan_slices


def joined_slice(gate, *args):
    """Validate even when the executor cannot start every job concurrently."""
    try:
        gate.wait()
    except BrokenBarrierError:
        pass
    return check_slice(*args)


def estimate(samples):
    """Use the common interval as a second test for full concurrency."""
    jobs = len(samples)
    cpu = sum(c for _, _, c in samples)
    span = max(b for _, b, _ in samples) - min(a for a, _, _ in samples)
    common = min(b for _, b, _ in samples) - max(a for a, _, _ in samples)
    # Charge all time off CPU to the common interval. If at least
    # one job were always idle, this sum would cover that interval.
    idle = sum(max(0, b - a - c) for a, b, c in samples)
    baseline = capacity(jobs, cpu, span)
    full = 10 * idle < 9 * common
    return cpu, span, jobs if full else baseline


class OverlapSession(AdaptiveSession):
    """Allow a short rendezvous before measuring parallel validation."""

    def _measure(self, xyz, jobs, size):
        gate = Barrier(jobs, timeout=0.0005)
        samples = scan_slices(
            self._pool, self._device, xyz, jobs, size, partial(joined_slice, gate)
        )
        origin = min(a for a, _, _ in samples)
        relative = [(a - origin, b - origin, c) for a, b, c in samples]
        cpu, span, level = estimate(relative)
        return cpu, span, level, dict(scan_windows=relative, scan_timeout=gate.broken)
