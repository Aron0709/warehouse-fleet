"""Execution policies for a MAPF plan under delays and breakdowns.

All policies are run by :func:`execute` against the same :class:`Disturbances`:

``naive``      open-loop, clock-synchronous: every robot follows its own timed path and
               advances one plan step per tick unless it is delayed. Delayed robots
               fall behind schedule; nobody notices. Collisions are counted.
``reactive``   the same clock-driven plan, plus a local safety rule: never move into a
               cell that is occupied (unless its occupant leaves in the same tick, and
               never swap). No collisions, but robots can block each other forever.
``tpg``        Temporal Plan Graph / Action Dependency Graph execution (Hönig et al.).
``btpg``       TPG whose passing orders may be switched online (first come, first
               served) when that does not close a cycle; BTPG-style relaxation.
``btpg_max``   offline BTPG-max: a maximal set of passing orders is marked
               bidirectional before execution; at run time the robot that is ready
               first goes first (see :mod:`.btpg_max`).
``wink``       WinkTPG-style windowed execution: only a W-step window of the plan is
               committed as a TPG; it is replanned from the actual positions when
               delays accumulate (see :mod:`.windowed`).
``*_repair``   adds local repair around broken robots: after a robot has reported a
               fault for ``patience`` ticks it is treated as an obstacle and only the
               robots that would get stuck behind it are replanned.

Movement model (shared with the planners and the checker): one cell per tick, two
robots may never share a cell or swap cells, and a robot may enter a cell in the
same tick that its previous occupant leaves it (following).
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from ..mapf.astar import space_time_astar
from ..mapf.cbs import cbs
from ..mapf.checker import check_paths
from ..mapf.common import Constraints, Path, first_conflict
from ..mapf.prioritized import prioritized_plan, reserve
from ..warehouse import UNREACHABLE, Warehouse
from .btpg_max import find_bidirectional, group_open, resolve_ready
from .disturbances import Disturbances
from .tpg import Pair, TemporalPlanGraph

METHODS = ("naive", "reactive", "tpg", "btpg", "tpg_repair", "btpg_repair")
TPG_METHODS = ("tpg", "btpg", "btpg_max", "tpg_repair", "btpg_repair", "btpg_max_repair")
ALL_METHODS = (*METHODS, "btpg_max", "btpg_max_repair", "wink")


# ---------------------------------------------------------------------------- results
@dataclass
class ExecResult:
    method: str
    trajectory: NDArray[np.int64]  # (T + 1, n) cell of every robot at every tick
    goals: list[int]
    dead: set[int]  # permanently broken robots (cannot finish by definition)
    completion: list[int | None]  # tick at which each robot reached its goal for good
    deadlock: bool  # stopped with a live robot short of a goal it could still reach
    collisions: int  # vertex + swap conflict events (robot pair x tick)
    colliding_pairs: int  # distinct robot pairs that collided at least once
    switches: int = 0
    repairs: int = 0
    repair_fallbacks: int = 0  # repairs that needed a global replan
    repair_failures: int = 0
    replanned_robots: int = 0
    frozen_log: list[tuple[int, frozenset[int]]] = field(default_factory=list)
    unreachable: set[int] = field(default_factory=set)  # goal walled in by a dead robot
    bidir_pairs: int = 0  # BTPG-max: pair groups marked bidirectional (summed over graphs)
    reversed_pairs: int = 0  # BTPG-max: bidirectional groups executed in reversed order
    replans: int = 0  # windowed execution: number of window replans
    plan_cpu_s: float = 0.0  # windowed execution / BTPG-max: CPU spent planning offline

    @property
    def live(self) -> list[int]:
        return [i for i in range(len(self.goals)) if i not in self.dead]

    @property
    def n_done(self) -> int:
        """Deliverable robots (live, goal still reachable) that reached their goal."""
        return sum(1 for i in self.deliverable if self.completion[i] is not None)

    @property
    def deliverable(self) -> list[int]:
        """Live robots whose goal is still reachable."""
        return [i for i in self.live if i not in self.unreachable]

    @property
    def all_done(self) -> bool:
        return all(self.completion[i] is not None for i in self.deliverable)

    @property
    def makespan(self) -> int | None:
        """Tick at which the last deliverable robot reached its goal (None if one never did)."""
        if not self.all_done:
            return None
        return max((self.completion[i] or 0 for i in self.deliverable), default=0)

    @property
    def sum_of_costs(self) -> int | None:
        if not self.all_done:
            return None
        return sum((self.completion[i] or 0) for i in self.deliverable)


def _completion(traj: NDArray[np.int64], goals: Sequence[int]) -> list[int | None]:
    out: list[int | None] = []
    for i, g in enumerate(goals):
        col = traj[:, i]
        if col[-1] != g:
            out.append(None)
            continue
        away = np.flatnonzero(col != g)
        out.append(int(away[-1]) + 1 if away.size else 0)
    return out


# ---------------------------------------------------------------------------- policies
class Policy:
    name = "policy"

    def positions(self) -> list[int]:  # pragma: no cover - interface
        raise NotImplementedError

    def step(self, t: int, stalled: NDArray[np.bool_], fault: NDArray[np.bool_]) -> None:
        raise NotImplementedError  # pragma: no cover

    def finished(self, robots: Sequence[int]) -> bool:  # pragma: no cover
        raise NotImplementedError


class ClockPolicy(Policy):
    """Open-loop timestep execution of the timed plan (``naive``/``reactive``)."""

    def __init__(self, paths: Sequence[Sequence[int]], reactive: bool) -> None:
        self.paths = [list(p) for p in paths]
        self.idx = [0] * len(paths)
        self.reactive = reactive
        self.name = "reactive" if reactive else "naive"

    def positions(self) -> list[int]:
        return [p[k] for p, k in zip(self.paths, self.idx, strict=True)]

    def finished(self, robots: Sequence[int]) -> bool:
        return all(self.idx[i] >= len(self.paths[i]) - 1 for i in robots)

    def step(self, t: int, stalled: NDArray[np.bool_], fault: NDArray[np.bool_]) -> None:
        pos = self.positions()
        movers: dict[int, int] = {}
        for i, p in enumerate(self.paths):
            k = self.idx[i]
            if k >= len(p) - 1 or fault[i]:
                continue
            if p[k + 1] == p[k]:
                self.idx[i] += 1  # a planned wait: nothing can go wrong, the clock advances
            elif not stalled[i]:
                movers[i] = p[k + 1]
        if self.reactive:
            movers = _safe_moves(pos, movers)
        for i in movers:
            self.idx[i] += 1


def _safe_moves(pos: Sequence[int], movers: dict[int, int]) -> dict[int, int]:
    """Largest subset of moves with no shared cell and no swap (following allowed)."""
    m = dict(movers)
    occupant = {c: i for i, c in enumerate(pos)}
    changed = True
    while changed:
        changed = False
        claimed: dict[int, int] = {}
        for i in sorted(m):
            v = m[i]
            r = occupant.get(v)
            bad = r is not None and (r not in m or m[r] == pos[i])
            if bad or v in claimed:
                del m[i]
                changed = True
                break
            claimed[v] = i
    return m


class TPGPolicy(Policy):
    """TPG execution, optionally with online order switching and local repair."""

    def __init__(self, wh: Warehouse, paths: Sequence[Sequence[int]], goals: Sequence[int],
                 switching: bool = False, repair: bool = False, patience: int = 5,
                 repair_time_limit: float = 1.0, bidir_max: bool = False) -> None:
        self.wh = wh
        self.goals = list(goals)
        self.g = TemporalPlanGraph(paths)
        self.done = [0] * self.g.n
        self.switching = switching
        self.repair = repair
        self.patience = patience
        self.repair_time_limit = repair_time_limit
        self.bidir_max = bidir_max
        base = "btpg_max" if bidir_max else ("btpg" if switching else "tpg")
        self.name = base + ("_repair" if repair else "")
        self.bidir: list[list[Pair]] = []
        self.bidir_pairs = 0
        self.reversed_pairs = 0
        self.plan_cpu_s = 0.0
        self._resolved: set[int] = set()
        if bidir_max:
            self._set_bidir()
        self.fault_run = [0] * self.g.n
        self.frozen: set[int] = set()
        self.retry_at: int | None = None
        self.local_restarts = 5
        self.switches = 0
        self.repairs = 0
        self.repair_fallbacks = 0
        self.repair_failures = 0
        self.replanned_robots = 0
        self.frozen_log: list[tuple[int, frozenset[int]]] = []
        self._wh_cache: dict[frozenset[int], Warehouse] = {}

    # -------------------------------------------------------------- BTPG-max
    def _set_bidir(self) -> None:
        c0 = time.process_time()
        self.bidir = find_bidirectional(self.g)
        self.plan_cpu_s += time.process_time() - c0
        self.bidir_pairs += len(self.bidir)
        self._resolved = set()

    def _ready(self, stalled: Sequence[bool] | NDArray[np.bool_]) -> list[bool]:
        """Robots that try to move this tick and whose *fixed* dependencies are met."""
        g, done = self.g, self.done
        open_pairs = {id(p) for grp in self.bidir if group_open(grp, done) for p in grp}
        out = []
        for j in range(g.n):
            if stalled[j] or done[j] >= g.n_actions(j):
                out.append(False)
                continue
            ok = all(done[p.leave[0]] >= p.leave[1] for p in g.gate.get((j, done[j] + 1), ())
                     if id(p) not in open_pairs)
            out.append(ok)
        return out

    def _resolve_bidir(self, stalled: NDArray[np.bool_]) -> None:
        resolve_ready(self.g, self.bidir, self.done, self._ready(stalled))

    def _count_resolved(self) -> None:
        for n, grp in enumerate(self.bidir):
            if n in self._resolved or group_open(grp, self.done):
                continue
            self._resolved.add(n)
            self.reversed_pairs += grp[0].switched

    # -------------------------------------------------------------- state helpers
    def positions(self) -> list[int]:
        return [self.g.cells[i][self.done[i]] for i in range(self.g.n)]

    def finished(self, robots: Sequence[int]) -> bool:
        pos = self.positions()
        return all(self.done[i] >= self.g.n_actions(i) and pos[i] == self.goals[i]
                   for i in robots)

    def move_set(self, done: Sequence[int],
                 stalled: Sequence[bool] | NDArray[np.bool_]) -> list[int]:
        """Robots whose next action is enabled this tick (greatest fixpoint).

        A dependency is met if its event already happened, or happens in this same
        tick (the predecessor leaves the cell as we enter: following). Swaps are
        excluded explicitly as a second line of defence.
        """
        g = self.g
        m = {j for j in range(g.n) if not stalled[j] and done[j] < g.n_actions(j)}
        changed = True
        while changed:
            changed = False
            for j in sorted(m):
                ok = True
                for p in g.gate.get((j, done[j] + 1), ()):
                    i, k1 = p.leave
                    if done[i] >= k1 or (i in m and done[i] + 1 == k1):
                        continue
                    ok = False
                    break
                if ok:
                    here, there = g.cells[j][done[j]], g.cells[j][done[j] + 1]
                    for i in m:
                        if i != j and g.cells[i][done[i]] == there and \
                                g.cells[i][done[i] + 1] == here:
                            ok = False
                            break
                if not ok:
                    m.discard(j)
                    changed = True
        return sorted(m)

    def _try_switch(self, stalled: NDArray[np.bool_]) -> None:
        g, done = self.g, self.done
        for j in range(g.n):
            if stalled[j] or done[j] >= g.n_actions(j):
                continue
            node = (j, done[j] + 1)
            blocking = [p for p in g.gate.get(node, ()) if done[p.leave[0]] < p.leave[1]]
            if not blocking:
                continue
            # switch only if *every* ordering that holds us back can be reversed:
            # a partial switch would reorder robots without letting anyone move
            flipped = []
            for p in blocking:
                if not g.can_switch(p, done):
                    break
                g.switch(p)
                flipped.append(p)
            if len(flipped) == len(blocking):
                self.switches += len(flipped)
            else:
                for p in reversed(flipped):
                    g.switch(p)  # undo (switching is an involution)

    def step(self, t: int, stalled: NDArray[np.bool_], fault: NDArray[np.bool_]) -> None:
        for i in range(self.g.n):
            self.fault_run[i] = self.fault_run[i] + 1 if fault[i] else 0
        if self.repair:
            pos = self.positions()
            new = {i for i in range(self.g.n) if self.fault_run[i] == self.patience
                   and i not in self.frozen
                   and not (self.done[i] >= self.g.n_actions(i) and pos[i] == self.goals[i])}
            recovered = {i for i in self.frozen if not fault[i]}
            if new or recovered:
                self.frozen = (self.frozen | new) - recovered
                self.frozen_log.append((t, frozenset(self.frozen)))
                self._repair(t)
            elif self.retry_at is not None and t >= self.retry_at:
                self._repair(t)
        if self.switching:
            self._try_switch(stalled)
        if self.bidir:
            self._resolve_bidir(stalled)
        for j in self.move_set(self.done, stalled):
            self.done[j] += 1
        if self.bidir:
            self._count_resolved()

    # -------------------------------------------------------------- local repair
    def _blocked_wh(self, cells: frozenset[int]) -> Warehouse:
        wh = self._wh_cache.get(cells)
        if wh is None:
            rows = [list(r) for r in self.wh.rows]
            for c in cells:
                x, y = self.wh.xy(c)
                rows[y][x] = "X"
            wh = Warehouse(["".join(r) for r in rows])
            self._wh_cache[cells] = wh
        return wh

    def _dry_run(self) -> tuple[list[Path], list[int]]:
        """Roll the current TPG forward with no delays and the frozen robots stopped."""
        g = self.g
        done = list(self.done)
        stalled = [i in self.frozen for i in range(g.n)]
        traj: list[Path] = [[c] for c in self.positions()]
        budget = sum(g.n_actions(i) - done[i] for i in range(g.n)) + 1
        for _ in range(budget):
            ms = self.move_set(done, stalled)
            if not ms:
                break
            for j in ms:
                done[j] += 1
            for i in range(g.n):
                traj[i].append(g.cells[i][done[i]])
        return traj, done

    def _repair(self, t: int) -> None:
        """Replan only the robots that cannot finish because of the frozen ones."""
        self.repairs += 1
        self.retry_at = None
        g, pos = self.g, self.positions()
        dry, dry_done = self._dry_run()
        blocked = frozenset(pos[f] for f in self.frozen)
        wh_b = self._blocked_wh(blocked)
        n = g.n
        replan = [i for i in range(n) if i not in self.frozen
                  and (dry_done[i] < g.n_actions(i) or dry[i][-1] != self.goals[i])]
        new_paths: list[Path | None] = [None] * n
        table = Constraints()
        for f in self.frozen:
            new_paths[f] = [pos[f]]
        for i in range(n):
            if i not in self.frozen and i not in replan:
                p = _trim(dry[i])
                new_paths[i] = p
                reserve(table, p, None)

        def target(i: int) -> int:
            gl = self.goals[i]
            if gl in blocked or wh_b.dist[pos[i], gl] >= UNREACHABLE:
                return pos[i]  # goal unreachable while the obstacle stays: hold position
            return gl

        # prioritized replanning of the stuck robots against everyone else's fixed
        # trajectories; on failure promote the robot that failed and retry
        order = sorted(replan, key=lambda i: (-int(wh_b.dist[pos[i], target(i)]), i))
        ok = False
        for _ in range(self.local_restarts + 1):
            tab = table.copy()
            failed: int | None = None
            for i in order:
                res = space_time_astar(wh_b, pos[i], target(i), tab)
                if res is None:
                    failed = i
                    break
                new_paths[i] = res[0]
                reserve(tab, res[0], None)
            if failed is None:
                ok = True
                break
            order = [failed, *[i for i in order if i != failed]]
        self.replanned_robots += len(replan)
        final: list[Path] | None = None
        if ok and all(p is not None for p in new_paths):
            final = [p for p in new_paths if p is not None]
            if first_conflict(final) is not None:
                final = None
        if final is None:
            final = self._global_replan(wh_b, pos, target)
            self.repair_fallbacks += 1
        if final is None:
            self.repair_failures += 1
            self.retry_at = t + self.patience  # the jam may clear: try again later
            return
        try:
            graph = TemporalPlanGraph(final)
        except ValueError:
            self.repair_failures += 1
            self.retry_at = t + self.patience
            return
        self.g = graph
        self.done = [0] * n
        if self.bidir_max:
            self._set_bidir()

    def _global_replan(self, wh_b: Warehouse, pos: Sequence[int], target) -> list[Path] | None:  # type: ignore[no-untyped-def]
        live = [i for i in range(self.g.n) if i not in self.frozen]
        starts = [pos[i] for i in live]
        goals = [target(i) for i in live]
        r = cbs(wh_b, starts, goals, time_limit=self.repair_time_limit, suboptimality=1.2)
        if not r.ok:
            r = prioritized_plan(wh_b, starts, goals, time_limit=self.repair_time_limit)
        if r.paths is None:
            return None
        out: list[Path] = [[pos[i]] for i in range(self.g.n)]
        for i, p in zip(live, r.paths, strict=True):
            out[i] = p
        return out


def _trim(path: Path) -> Path:
    """Drop the trailing repeats of the final cell (a path waits at its end anyway)."""
    end = len(path)
    while end > 1 and path[end - 1] == path[end - 2]:
        end -= 1
    return path[:end]


# ---------------------------------------------------------------------------- driver
def make_policy(method: str, wh: Warehouse, paths: Sequence[Sequence[int]],
                goals: Sequence[int], patience: int = 5) -> Policy:
    if method == "naive":
        return ClockPolicy(paths, reactive=False)
    if method == "reactive":
        return ClockPolicy(paths, reactive=True)
    if method in TPG_METHODS:
        bmax = method.startswith("btpg_max")
        return TPGPolicy(wh, paths, goals, switching=method.startswith("btpg") and not bmax,
                         repair=method.endswith("_repair"), patience=patience,
                         bidir_max=bmax)
    if method == "wink":
        from .windowed import WindowedTPGPolicy

        return WindowedTPGPolicy(wh, paths, goals, patience=patience)
    raise ValueError(f"unknown method {method!r}")


def execute(method: str, wh: Warehouse, paths: Sequence[Sequence[int]],
            dist: Disturbances, max_steps: int | None = None, stall_window: int = 40,
            patience: int = 5) -> ExecResult:
    """Execute ``paths`` with the given policy and disturbances; measure what happened.

    Execution stops when every robot that is not permanently broken has reached its
    goal, or after ``stall_window`` ticks without any movement (while no temporary
    breakdown is still pending), or at ``max_steps``. Stopping with a live robot short
    of its goal is reported as a deadlock.
    """
    goals = [int(p[-1]) for p in paths]
    n = len(paths)
    if max_steps is None:
        max_steps = dist.horizon
    pol = make_policy(method, wh, paths, goals, patience)
    dead = dist.permanently_dead()
    live = [i for i in range(n) if i not in dead]
    traj = [pol.positions()]
    last_move = 0
    for t in range(max_steps):
        if pol.finished(live):
            break
        pol.step(t, dist.stalled(t), dist.fault(t))
        traj.append(pol.positions())
        if traj[-1] != traj[-2]:
            last_move = t
        elif t - last_move >= stall_window and not dist.transient_pending(t):
            break
    arr = np.asarray(traj, dtype=np.int64)
    rep = check_paths(wh.rows, arr)
    pairs = {(min(i, j), max(i, j)) for _, i, j, _ in rep.vertex}
    pairs |= {(min(i, j), max(i, j)) for _, i, j in rep.swap}
    completion = _completion(arr, goals)
    unreachable = _walled_in(wh, arr[-1], goals, dead, live)
    res = ExecResult(method, arr, goals, dead, completion,
                     deadlock=any(completion[i] is None and i not in unreachable
                                  for i in live),
                     collisions=rep.n_collisions, colliding_pairs=len(pairs))
    if isinstance(pol, TPGPolicy):
        res.switches = pol.switches
        res.repairs = pol.repairs
        res.repair_fallbacks = pol.repair_fallbacks
        res.repair_failures = pol.repair_failures
        res.replanned_robots = pol.replanned_robots
        res.frozen_log = pol.frozen_log
        res.bidir_pairs = pol.bidir_pairs
        res.reversed_pairs = pol.reversed_pairs
        res.plan_cpu_s = pol.plan_cpu_s
        res.replans = getattr(pol, "replans", 0)
    res.unreachable = unreachable
    return res


def _walled_in(wh: Warehouse, final: NDArray[np.int64], goals: Sequence[int], dead: set[int],
               live: Sequence[int]) -> set[int]:
    """Live robots whose goal cannot be reached at all once the dead robots are obstacles
    (e.g. a robot died on another robot's goal cell). No policy can deliver those."""
    if not dead:
        return set()
    blocked = {int(final[d]) for d in dead}
    out = set()
    for i in live:
        if goals[i] in blocked:
            out.add(i)
            continue
        # BFS from the robot's last position avoiding dead robots
        seen, frontier = {int(final[i])}, [int(final[i])]
        while frontier and goals[i] not in seen:
            nxt = []
            for c in frontier:
                for nb in wh.neighbors[c]:
                    if nb not in seen and nb not in blocked:
                        seen.add(nb)
                        nxt.append(nb)
            frontier = nxt
        if goals[i] not in seen:
            out.add(i)
    return out
