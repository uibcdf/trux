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


class WorkerBalance(SustainedBalance):
    """Probe one worker round, then price full rounds up to two device groups."""

    def choose(self, frames):
        if frames <= self.width:
            return 0
        # Avoid paying for a second round to fill a partial group. When
        # more workers than slots are available, sample one group at most.
        step = min(self.workers, self.width)
        if self.wave_ns is None or self.skipped >= 8:
            return step if frames >= 6 * self.width else 0
        limit = min(frames - 1, 2 * self.width)
        return self.predict(frames, range(step, limit + 1, step))


class WorkerSession(BalancedSession):
    """Use the measured CPU round cost without delaying individual updates."""

    def __init__(self, library, sites, *, frames, workers, **options):
        super().__init__(library, sites, frames=frames, workers=workers, **options)
        self._balance = WorkerBalance(frames, workers)
