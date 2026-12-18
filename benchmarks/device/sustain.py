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


class RateBalance(WorkerBalance):
    """Budget the first sample by length and isolate the cold worker cost."""

    def __init__(self, width, workers):
        super().__init__(width, workers)
        self.warm = False

    def choose(self, frames):
        step = min(self.workers, self.width)
        if self.wave_ns is None:
            # At most two rounds, each covered by six device groups.
            return step * min(2, frames // (6 * self.width))
        count = super().choose(frames)
        if count or self.warm or frames < 3 * self.width or self.skipped >= 8:
            return count
        # A cold sample can block a second measurement indefinitely. Allow
        # one warm round if it should finish well inside the device prefix,
        # even if removing a partial group saves less than 5% on the GPU.
        if self.wave_ns < 0.95 * self.frame_ns * self.units(frames - step):
            return step
        return 0

    def observe(self, stats):
        cold = self.wave_ns is not None and not self.warm
        super().observe(stats)
        if cold and stats["host"] and not any(stats["status"]):
            # Replace the cold measurement exactly once. Later calls use
            # ordinary smoothing, including after a long GPU-only stretch.
            self.wave_ns = stats["host_span_ns"] / self.waves(stats["host"])
            self.warm = True


class RateSession(BalancedSession):
    """Use a length-dependent sample and learn from warm host calls."""

    def __init__(self, library, sites, *, frames, workers, **options):
        super().__init__(library, sites, frames=frames, workers=workers, **options)
        self._balance = RateBalance(frames, workers)
