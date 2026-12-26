"""Compare CPU round counts and reserve time for a slow final worker."""

from .steady import SteadyBalance, SteadySession


class MarginBalance(SteadyBalance):
    """Keep extra CPU rounds only when the remaining prefix can cover them."""

    def choose(self, frames):
        count = super().choose(frames)
        if self.wave_ns is None or self.frame_ns is None:
            return count
        step = min(self.workers, self.width)
        while count > step:
            device = self.frame_ns * self.units(frames - count)
            if self.waves(count) * self.wave_ns <= 0.85 * device:
                break
            count -= step
        return count


class MarginSession(SteadySession):
    """Apply the same margin to the history for each requested CPU budget."""

    balance_type = MarginBalance


class OneRound(SteadyBalance):
    """Fixed control for chunks large enough to leave a full GPU group."""

    rounds = 1

    def choose(self, frames):
        count = self.rounds * min(self.workers, self.width)
        return count if frames >= count + self.width else 0


class TwoRounds(OneRound):
    rounds = 2


class OneSession(SteadySession):
    balance_type = OneRound


class TwoSession(SteadySession):
    balance_type = TwoRounds


ROUND_SESSIONS = {
    "steady": SteadySession,
    "one": OneSession,
    "two": TwoSession,
    "margin": MarginSession,
}
