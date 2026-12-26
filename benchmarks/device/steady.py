"""Repeated chunks and explicit changes to the CPU budget of a CUDA session."""

import operator
from concurrent.futures import ThreadPoolExecutor

from .balance import BalancedSession
from .sustain import RateBalance


class SteadyBalance(RateBalance):
    """Admit a shorter probe after seeing the same chunk length twice."""

    def __init__(self, width, workers):
        super().__init__(width, workers)
        self.previous = None
        self.idle = 0

    def choose(self, frames):
        count = super().choose(frames)
        if count or self.previous != frames or frames < 5 * self.width:
            return count
        # A stream just below the normal threshold can otherwise go
        # unmeasured forever. Bound repeated probes on a slow host.
        if self.wave_ns is None or self.idle >= 8:
            return min(self.workers, self.width)
        return 0

    def observe(self, stats):
        if any(stats["status"]):
            return
        super().observe(stats)
        frames = stats["device"] + stats["host"]
        if self.previous != frames or stats["host"]:
            self.idle = 0
        if not stats["host"]:
            self.idle += 1
        self.previous = frames


def resize_pool(session, workers):
    """Replace a drained pool between calls while holding the session lock."""
    pool = ThreadPoolExecutor(max_workers=workers)
    session._pool.shutdown(wait=True)
    session._pool = pool


class SteadySession(BalancedSession):
    """Use one timing history per active host budget, retaining CUDA storage."""

    balance_type = SteadyBalance

    def __init__(self, library, sites, *, frames, workers, **options):
        super().__init__(library, sites, frames=frames, workers=workers, **options)
        self._balance = self.balance_type(frames, workers)
        self._ceiling = self._balance.workers
        self._models = {self._ceiling: self._balance}

    def set_workers(self, workers):
        """Set the session-wide concurrency limit for subsequent calls."""
        workers = operator.index(workers)
        with self._lock:
            if not self._pool:
                raise RuntimeError("session closed")
            if not 1 <= workers <= self._ceiling:
                raise ValueError("worker count outside the initial budget")
            if workers == self._balance.workers:
                return
            model = self._models.get(workers)
            if model is None:
                model = self.balance_type(self._balance.width, workers)
            resize_pool(self, workers)
            self._models[workers] = self._balance = model
