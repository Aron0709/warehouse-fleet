"""WinkTPG-style windowed execution: commit only a short window, replan when late.

A full TPG commits every robot to the passing orders of the original plan until the
very end. Under delays that is wasteful: if robot A is late, robot B keeps waiting for
it at every shared cell, even when a slightly different plan would let B go first or
take another aisle. WinkTPG (windowed TPG replanning) commits only the next ``W``
steps of the plan as a TPG and replans the window from the robots' *actual* positions
when delays have accumulated.

Our variant (grid world, unit moves; no kinodynamics):

* the first window is the first ``W`` steps of the given plan, so all execution
  policies start from the same plan;
* a new window is planned with windowed CBS (w = 1.2, conflicts resolved for ``W``
  steps, as in RHCR) with prioritized planning as the fallback; the window plan is cut
  at ``W`` steps and turned into a TPG. A window plan is collision-free for its
  ``W`` steps, so the cut TPG is safe and acyclic for any delays;
* replanning is triggered when (a) a robot has finished its window but is not at its
  goal, (b) some robot is ``lag`` or more steps behind the window's schedule, or
  (c) the set of robots reporting a fault changes. A replan starts from the current
  positions, which are always collision-free, so switching TPGs is always safe;
* robots reporting a fault are planning obstacles (their cell is a wall for the
  others) until they recover; a robot whose goal is walled in holds its position.

If the planner fails, the current TPG is kept and the replan is retried next tick.
Windowed planning is incomplete (it can livelock), so if the robots' summed distance
to goal has not improved for 3 windows, one full-horizon plan (CBS w = 1.2, then
prioritized) is committed as a whole and executed without lag-triggered replans.
"""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from ..mapf.astar import space_time_astar
from ..mapf.cbs import cbs
from ..mapf.common import Constraints, Path, first_conflict
from ..mapf.prioritized import default_order, prioritized_plan, reserve
from ..warehouse import UNREACHABLE, Warehouse
from .executors import TPGPolicy
from .tpg import TemporalPlanGraph


def plan_window(wh: Warehouse, starts: Sequence[int], goals: Sequence[int], window: int,
                time_limit: float = 0.2, holds: Sequence[int] | None = None,
                use_cbs: bool = True, seed: int = 0,
                fallback: bool = True, static_fallback: bool = False) -> list[Path] | None:
    """Windowed joint plan, cut at ``window`` steps; None if every planner failed.

    ``use_cbs``: try windowed CBS (w = 1.2) first and prioritized planning second;
    otherwise the other way round. Prioritized planning is incomplete, and from the
    same start state it fails the same way every time, so ``seed`` (vary it between
    calls) reshuffles its restarts. ``static_fallback``: if both planners fail, return
    :func:`plan_with_static` (always succeeds).
    """
    def run_cbs() -> list[Path] | None:
        return cbs(wh, starts, goals, holds, window, time_limit=time_limit,
                   suboptimality=1.2).paths

    def run_pp() -> list[Path] | None:
        return prioritized_plan(wh, starts, goals, holds, window, time_limit=time_limit,
                                seed=seed).paths

    order = (run_cbs, run_pp) if use_cbs else (run_pp, run_cbs)
    for planner in order if fallback else order[:1]:
        paths = planner()
        if paths is None:
            continue
        cut = [list(p[: window + 1]) for p in paths]
        if first_conflict(cut) is None:
            return cut
    if static_fallback:
        return plan_with_static(wh, starts, goals, window, holds)
    return None


def plan_with_static(wh: Warehouse, starts: Sequence[int], goals: Sequence[int], window: int,
                     holds: Sequence[int] | None = None) -> list[Path]:
    """Last-resort window plan that always exists: prioritized planning in which every
    robot that cannot be planned becomes a static obstacle (it waits in place for the
    whole window, reserved before everybody else) and the rest are replanned. In the
    worst case everybody waits, which is trivially collision-free, but usually most
    robots still move, so a jam in front of a station can dissolve."""
    n = len(starts)
    hold = list(holds) if holds is not None else [0] * n
    static: set[int] = set()
    while True:
        table = Constraints()
        paths: list[Path] = [[s] for s in starts]
        for i in static:
            reserve(table, [starts[i]], window)
        failed: int | None = None
        for i in default_order(wh, starts, goals, hold):
            if i in static:
                continue
            res = space_time_astar(wh, starts[i], goals[i], table, window, hold[i])
            if res is None:
                failed = i
                break
            paths[i] = res[0][: window + 1]
            reserve(table, res[0], window)
        if failed is None:
            return paths
        static.add(failed)


class WindowedTPGPolicy(TPGPolicy):
    """Execute W-step TPG windows; replan from actual positions when delays pile up."""

    def __init__(self, wh: Warehouse, paths: Sequence[Sequence[int]], goals: Sequence[int],
                 window: int = 10, lag: int = 2, patience: int = 5,
                 time_limit: float = 0.2, progress_fallback: bool = True) -> None:
        self.window = window
        first = [list(p[: window + 1]) for p in paths]
        super().__init__(wh, first, goals, patience=patience)
        self.name = "wink"
        self.lag = lag
        self.time_limit = time_limit
        self.seg_t0 = 0
        self.replans = 0
        self.plan_failures = 0
        self.faulted: frozenset[int] = frozenset()
        self.full_mode = False
        self.progress_fallback = progress_fallback
        self.full_replans = 0
        self.best_rem = 1 << 30
        self.best_t = 0

    def _late(self, elapsed: int) -> int:
        g, worst = self.g, 0
        for i in range(g.n):
            if i in self.faulted or self.done[i] >= g.n_actions(i):
                continue
            worst = max(worst, elapsed - g.times[i][self.done[i] + 1])
        return worst

    def _needs_replan(self, t: int, faulted: frozenset[int]) -> bool:
        if faulted != self.faulted:
            return True
        g, pos = self.g, self.positions()
        for i in range(g.n):
            if i in faulted:
                continue
            if self.done[i] >= g.n_actions(i) and pos[i] != self.goals[i]:
                return True
        if self.full_mode:
            return False
        return self._late(t - self.seg_t0) >= self.lag

    def _no_progress(self, t: int, faulted: frozenset[int]) -> bool:
        """Windowed planning is incomplete: two robots can keep choosing windows in which
        neither gets closer (e.g. one must leave its goal so the other can pass). If
        the summed distance to goal has not improved for 3 windows, plan to the goal."""
        pos = self.positions()
        rem = sum(int(self.wh.dist[pos[i], self.goals[i]]) for i in range(self.g.n)
                  if i not in faulted)
        if rem < self.best_rem:
            self.best_rem, self.best_t = rem, t
            return False
        if t - self.best_t >= 3 * self.window:
            self.best_t = t
            return True
        return False

    def replan(self, t: int, faulted: frozenset[int], full: bool = False) -> bool:
        c0 = time.process_time()
        pos = self.positions()
        n = self.g.n
        blocked = frozenset(pos[f] for f in faulted)
        wh_b = self._blocked_wh(blocked) if blocked else self.wh
        live = [i for i in range(n) if i not in faulted]

        def target(i: int) -> int:
            gl = self.goals[i]
            if gl in blocked or wh_b.dist[pos[i], gl] >= UNREACHABLE:
                return pos[i]
            return gl

        starts, targets = [pos[i] for i in live], [target(i) for i in live]
        sub: list[Path] | None = None
        if full:
            self.full_replans += 1
            r = cbs(wh_b, starts, targets, time_limit=5 * self.time_limit, suboptimality=1.2)
            if r.paths is None:
                r = prioritized_plan(wh_b, starts, targets, time_limit=5 * self.time_limit,
                                     seed=t)
            sub = r.paths
        else:
            sub = plan_window(wh_b, starts, targets, self.window, self.time_limit, seed=t)
        self.plan_cpu_s += time.process_time() - c0
        self.replans += 1
        if sub is None:
            self.plan_failures += 1
            return False
        out: list[Path] = [[pos[i]] for i in range(n)]
        for i, p in zip(live, sub, strict=True):
            out[i] = p
        try:
            graph = TemporalPlanGraph(out)
        except ValueError:
            self.plan_failures += 1
            return False
        self.g = graph
        self.done = [0] * n
        self.seg_t0 = t
        self.faulted = faulted
        self.full_mode = full
        return True

    def step(self, t: int, stalled: NDArray[np.bool_], fault: NDArray[np.bool_]) -> None:
        faulted = frozenset(int(i) for i in np.flatnonzero(fault))
        if self.progress_fallback and self._no_progress(t, faulted):
            self.replan(t, faulted, full=True)
        elif self._needs_replan(t, faulted):
            self.replan(t, faulted)
        for j in self.move_set(self.done, stalled):
            self.done[j] += 1
