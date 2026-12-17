"""Defer the first CPU sample until a chunk can cover two worker rounds."""

from .balance import Balance, BalancedSession


class SustainedBalance(Balance):
    """Use a longer initial sample, then keep the measured completion model."""

    def choose(self, frames):
        if self.wave_ns is None or self.skipped >= 8:
            # Allow the same three GPU groups per CPU round as the one-round
            # probe. Cap the sample at one full device group in all cases.
            if frames < 6 * self.width:
                return 0
            return min(self.width, 2 * self.workers)
        return super().choose(frames)

    def observe(self, stats):
        # Only eligible calls count towards the next probe. Keep adapting
        # the GPU cost after a shorter successful call.
        skipped = self.skipped
        super().observe(stats)
        if not stats["host"] and stats["device"] < 6 * self.width:
            self.skipped = skipped


class SustainedSession(BalancedSession):
    """Ordered session with the same transfer, recovery and output contract."""

    def __init__(self, library, sites, *, frames, workers, **options):
        super().__init__(library, sites, frames=frames, workers=workers, **options)
        self._balance = SustainedBalance(frames, workers)
