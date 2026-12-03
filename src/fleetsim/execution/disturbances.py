"""Delay and breakdown injection.

Two kinds of disturbance, both pre-sampled into ``(T, n_robots)`` boolean masks so
that every execution policy is run against *exactly* the same bad luck:

* **delays** (silent): at every step each robot independently fails to complete its
  move with probability ``p`` (wheel slip, a person in the aisle, a slow lift ...).
  The robot simply stays where it is for that step. Nobody is told.
* **breakdowns** (reported): robot ``r`` stops dead from step ``start`` for
  ``duration`` steps, or forever (``duration=None``). A real robot raises a fault
  flag, so ``fault`` is visible to the fleet manager; how long it lasts is not.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class Breakdown:
    robot: int
    start: int
    duration: int | None  # None = permanent

    def active(self, t: int) -> bool:
        return t >= self.start and (self.duration is None or t < self.start + self.duration)


@dataclass
class Disturbances:
    delay: NDArray[np.bool_]  # (T, n) silent one-step delays
    breakdowns: list[Breakdown] = field(default_factory=list)

    @property
    def horizon(self) -> int:
        return int(self.delay.shape[0])

    @property
    def n(self) -> int:
        return int(self.delay.shape[1])

    def fault(self, t: int) -> NDArray[np.bool_]:
        f = np.zeros(self.n, dtype=np.bool_)
        for b in self.breakdowns:
            if b.active(t):
                f[b.robot] = True
        return f

    def stalled(self, t: int) -> NDArray[np.bool_]:
        """Robots that cannot move at step t (delayed or broken)."""
        d = (self.delay[t] if t < self.horizon else np.zeros(self.n, dtype=np.bool_))
        return np.logical_or(d, self.fault(t))

    def permanently_dead(self) -> set[int]:
        return {b.robot for b in self.breakdowns if b.duration is None}

    def transient_pending(self, t: int) -> bool:
        """Is some finite breakdown still active or yet to happen at step t?"""
        return any(b.duration is not None and t < b.start + b.duration for b in self.breakdowns)


def sample_disturbances(n: int, horizon: int, p_delay: float, seed: int,
                        breakdowns: Sequence[Breakdown] = ()) -> Disturbances:
    rng = np.random.default_rng(seed)
    delay = np.asarray(rng.random((horizon, n)) < p_delay, dtype=np.bool_)
    return Disturbances(delay, list(breakdowns))


def pick_breakdowns(paths: Sequence[Sequence[int]], k: int, duration: int | None,
                    seed: int, window: tuple[float, float] = (0.2, 0.5)) -> list[Breakdown]:
    """Choose ``k`` robots that are still travelling at the breakdown time.

    The breakdown time is drawn uniformly from ``window`` x the plan's makespan, and
    only robots with at least 3 moves left in the plan at that time are eligible
    (breaking down a robot already parked at its goal changes nothing).
    """
    rng = np.random.default_rng(seed + 7919)
    makespan = max(len(p) for p in paths) - 1
    out: list[Breakdown] = []
    lo, hi = int(window[0] * makespan), max(int(window[0] * makespan) + 1,
                                            int(window[1] * makespan))
    t0 = int(rng.integers(lo, hi))
    eligible = [i for i, p in enumerate(paths)
                if sum(1 for t in range(t0 + 1, len(p)) if p[t] != p[t - 1]) >= 3]
    if not eligible:
        return out
    chosen = rng.choice(len(eligible), size=min(k, len(eligible)), replace=False)
    for c in sorted(int(x) for x in chosen):
        out.append(Breakdown(eligible[c], t0, duration))
    return out
