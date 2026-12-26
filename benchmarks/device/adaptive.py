"""Choose a CPU timing history from concurrent coordinate validation."""

from concurrent.futures import wait
from time import perf_counter_ns as now
from time import thread_time_ns

from .balance import BalancedSession
from .steady import SteadyBalance
from .stream import positions


def scan_shape(sites, width, workers, frames):
    """Cover a bounded suffix with equally sized validation jobs."""
    jobs = min(workers, width)
    if jobs < 2 or frames < 5 * width:
        return 0, 0
    size = min(width, 2 * width // jobs, (32768 + sites - 1) // sites)
    return jobs, size


def capacity(jobs, cpu_ns, span_ns):
    """Round concurrent CPU service up, allowing 0.1 core for clock noise."""
    if jobs < 1 or cpu_ns < 0 or span_ns <= 0:
        raise ValueError("invalid CPU sample")
    units = (10 * cpu_ns + 9 * span_ns - 1) // (10 * span_ns)
    return max(1, min(jobs, units))


def check_slice(x, sites, width, dtype):
    start = now()
    tick = thread_time_ns()
    positions(x, sites, width, dtype)
    cpu = thread_time_ns() - tick
    return start, now(), cpu


def scan_slices(pool, gpu, xyz, jobs, size, reader):
    """Drain all input readers, even if validation or submission fails."""
    futures = []
    try:
        for start in range(len(xyz) - jobs * size, len(xyz), size):
            futures.append(
                pool.submit(
                    reader,
                    xyz[start : start + size],
                    gpu._n,
                    gpu._batch,
                    gpu._dtype,
                )
            )
        return [f.result() for f in futures]
    finally:
        wait(futures)


def scan(pool, gpu, xyz, jobs, size):
    samples = scan_slices(pool, gpu, xyz, jobs, size, check_slice)
    span = max(s[1] for s in samples) - min(s[0] for s in samples)
    return sum(s[2] for s in samples), span


class AdaptiveSession(BalancedSession):
    """Infer available concurrency without a caller-provided worker update."""

    def __init__(self, library, sites, *, frames, workers, **options):
        super().__init__(library, sites, frames=frames, workers=workers, **options)
        self._ceiling = self._balance.workers
        self._models = {
            k: SteadyBalance(frames, k) for k in range(1, self._ceiling + 1)
        }
        self._balance = self._models[self._ceiling]

    def _measure(self, xyz, jobs, size):
        cpu, span = scan(self._pool, self._device, xyz, jobs, size)
        return cpu, span, capacity(jobs, cpu, span), {}

    def _plan(self, xyz):
        gpu = self._device
        jobs, size = scan_shape(gpu._n, gpu._batch, self._ceiling, len(xyz))
        cpu = span = elapsed = 0
        extra = {}
        if jobs:
            start = now()
            cpu, span, level, extra = self._measure(xyz, jobs, size)
            elapsed = now() - start
            self._balance = self._models[level]
        stats = dict(
            capacity=self._balance.workers,
            checked=jobs * size,
            scan_ns=elapsed,
            scan_cpu_ns=cpu,
            scan_span_ns=span,
            **extra,
        )
        return self._balance.choose(len(xyz)), jobs * size, stats
