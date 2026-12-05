"""Lifelong warehouse loop with delay-robust execution (TPG / BTPG / BTPG-max / windowed).

The round-0 simulator (:mod:`fleetsim.sim`) assumes robots execute every planned step
perfectly. Here orders keep arriving for a long horizon while robots suffer silent
per-step delays and random reported breakdowns, and the plan is executed through a
temporal plan graph so that no delay can cause a collision.

Every policy plans with the same windowed planner (prioritized space-time A*,
conflicts resolved for ``window`` steps, RHCR-style), cuts the plan at ``window``
steps and executes the cut plan as a TPG. They differ in *how* that window is executed
and *when* the next window is planned:

``tpg``        synchronous windows: the next window is planned once every robot that
               is not broken has finished the current one (the usual "execute the
               window through the ADG, then replan" loop). Robots that finish early
               wait for the slowest, delayed robot.
``btpg``       the same, with round-1 online passing-order switching.
``btpg_max``   the same, with offline BTPG-max bidirectional groups.
``async_tpg``  ablation: asynchronous windows without the lag trigger (replan only
               when a robot finished its window or got a new goal, or a robot breaks
               down or recovers).
``wink``       asynchronous windows (WinkTPG-style): a new window is planned from the
               actual positions as soon as one robot has finished its window or got a
               new goal, a robot is ``lag`` steps behind schedule, or a robot breaks
               down or recovers.
``wink_bmax``  ``wink`` with BTPG-max groups inside each window.

Broken robots are planning obstacles (their cell is a wall for the others) from the
next replan on. The synchronous policies replan when nobody has moved for ``patience``
ticks while a working robot still has moves left (it is stuck behind a broken robot).

Simplifications vs. :mod:`fleetsim.sim`: no battery model (robots park at their own
charger when idle), greedy nearest-robot allocation.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import numpy as np
from numpy.typing import NDArray

from .allocation import greedy_nearest
from .execution.disturbances import Breakdown, Disturbances
from .execution.executors import TPGPolicy
from .execution.windowed import plan_window
from .mapf.checker import check_paths
from .mapf.common import Path
from .orders import Order, generate_orders
from .warehouse import UNREACHABLE, Warehouse, make_warehouse

POLICIES = ("tpg", "btpg", "btpg_max", "async_tpg", "wink", "wink_bmax")

IDLE, TO_PICK, PICKING, TO_DROP, DROPPING = range(5)
STATE_NAMES = ("idle", "to_pick", "picking", "to_drop", "dropping")


@dataclass
class LifelongConfig:
    n_robots: int = 20
    policy: str = "tpg"
    duration: int = 3600  # ticks (1 tick = 1 s)
    order_rate: float = 1500.0  # orders/hour (Poisson); above capacity -> robots stay busy
    seed: int = 0
    p_delay: float = 0.1
    breakdown_rate: float = 2.0  # breakdowns per robot-hour
    breakdown_min: int = 20
    breakdown_max: int = 60
    window: int = 12
    lag: int = 2
    patience: int = 5
    pick_time: int = 3
    drop_time: int = 3
    planner_time_limit: float = 0.2
    deadlock_ticks: int = 60
    # vary the prioritized planner's seed between calls and fall back to "robots that
    # cannot be planned wait in place" when it fails (False = the first version, which
    # could fail forever from a stuck state)
    planner_retry: bool = True
    record: bool = False


@dataclass
class LifelongResult:
    config: dict
    completed: int
    throughput_per_hour: float
    mean_latency_s: float
    collisions: int
    invalid_moves: int
    deadlocks: int  # episodes of >= deadlock_ticks with no movement while work remains
    longest_freeze: int
    replans: int
    plan_failures: int
    plan_ms_mean: float
    blocked_frac: float  # robot-ticks spent waiting on another robot (working, not delayed)
    n_breakdowns: int
    bidir_groups: int
    reversed_groups: int
    switches: int
    wall_s: float
    history: NDArray[np.int64] = field(repr=False, default_factory=lambda: np.zeros((0, 0),
                                                                                  np.int64))
    states: NDArray[np.int8] = field(repr=False, default_factory=lambda: np.zeros((0, 0),
                                                                                 np.int8))
    faults: NDArray[np.bool_] = field(repr=False, default_factory=lambda: np.zeros((0, 0),
                                                                                  np.bool_))
    goals: NDArray[np.int64] = field(repr=False, default_factory=lambda: np.zeros((0, 0),
                                                                                np.int64))
    done_curve: NDArray[np.int64] = field(repr=False,
                                          default_factory=lambda: np.zeros(0, np.int64))

    def summary(self) -> dict:
        d = asdict(self)
        for k in ("history", "states", "faults", "goals", "done_curve"):
            d.pop(k)
        return d


def sample_breakdowns(n: int, duration: int, rate_per_hour: float, dmin: int, dmax: int,
                      seed: int) -> list[Breakdown]:
    """Poisson breakdown starts per robot, uniform durations, no overlap per robot."""
    rng = np.random.default_rng(seed + 104729)
    out: list[Breakdown] = []
    lam = rate_per_hour / 3600.0
    for r in range(n):
        t = 0
        while True:
            t += int(rng.exponential(1.0 / lam)) + 1 if lam > 0 else duration
            if t >= duration:
                break
            d = int(rng.integers(dmin, dmax + 1))
            out.append(Breakdown(r, t, d))
            t += d
    return out


class LifelongExec:
    def __init__(self, cfg: LifelongConfig, wh: Warehouse | None = None) -> None:
        if cfg.policy not in POLICIES:
            raise ValueError(f"unknown policy {cfg.policy}")
        self.cfg = cfg
        self.wh = wh or make_warehouse(n_chargers=max(20, cfg.n_robots))
        ch = self.wh.chargers
        n = cfg.n_robots
        self.homes = [ch[round(i * (len(ch) - 1) / max(1, n - 1))] for i in range(n)]
        self.orders = generate_orders(self.wh, cfg.order_rate, cfg.duration, cfg.seed)
        rng = np.random.default_rng(cfg.seed + 7)
        delay = np.asarray(rng.random((cfg.duration + 1, n)) < cfg.p_delay, dtype=np.bool_)
        self.dist = Disturbances(delay, sample_breakdowns(
            n, cfg.duration, cfg.breakdown_rate, cfg.breakdown_min, cfg.breakdown_max,
            cfg.seed))
        self._wh_cache: dict[frozenset[int], Warehouse] = {}

    # ------------------------------------------------------------------ helpers
    def _blocked_wh(self, cells: frozenset[int]) -> Warehouse:
        if not cells:
            return self.wh
        wh = self._wh_cache.get(cells)
        if wh is None:
            rows = [list(r) for r in self.wh.rows]
            for c in cells:
                x, y = self.wh.xy(c)
                rows[y][x] = "X"
            wh = Warehouse(["".join(r) for r in rows])
            if len(self._wh_cache) > 256:
                self._wh_cache.clear()
            self._wh_cache[cells] = wh
        return wh

    def run(self) -> LifelongResult:
        cfg, wh = self.cfg, self.wh
        t_wall = time.perf_counter()
        n = cfg.n_robots
        pol_name = cfg.policy
        sync = pol_name in ("tpg", "btpg", "btpg_max")
        bmax = pol_name in ("btpg_max", "wink_bmax")
        switching = pol_name == "btpg"

        pos = list(self.homes)
        goal = list(self.homes)
        state = [IDLE] * n
        dwell = [0] * n
        order: list[Order | None] = [None] * n
        queue: list[Order] = []
        next_order = 0
        completed: list[Order] = []

        hist = np.zeros((cfg.duration + 1, n), dtype=np.int64)
        hist[0] = pos
        rec_states = np.zeros((cfg.duration + 1, n), dtype=np.int8)
        rec_faults = np.zeros((cfg.duration + 1, n), dtype=np.bool_)
        rec_goals = np.zeros((cfg.duration + 1, n), dtype=np.int64)
        rec_goals[0] = goal
        done_curve = np.zeros(cfg.duration + 1, dtype=np.int64)

        policy: TPGPolicy | None = None
        seg_t0 = 0
        seg_faulted: frozenset[int] = frozenset()
        replans = plan_failures = 0
        plan_cpu: list[float] = []
        goal_changed = True
        last_move = 0
        freeze = 0
        longest_freeze = 0
        deadlocks = 0
        in_deadlock = False
        blocked_ticks = 0
        bidir_groups = reversed_groups = switches = 0

        def plan(t: int, faulted: frozenset[int]) -> TPGPolicy | None:
            nonlocal replans, plan_failures
            c0 = time.process_time()
            blocked = frozenset(pos[f] for f in faulted)
            wh_b = self._blocked_wh(blocked)
            live = [i for i in range(n) if i not in faulted]

            def target(i: int) -> int:
                g = goal[i]
                if g in blocked or wh_b.dist[pos[i], g] >= UNREACHABLE:
                    return pos[i]
                return g

            holds = [dwell[i] if state[i] in (PICKING, DROPPING) else 0 for i in live]
            sub = plan_window(wh_b, [pos[i] for i in live], [target(i) for i in live],
                              cfg.window, cfg.planner_time_limit, holds, use_cbs=False,
                              seed=cfg.seed * 100_003 + t if cfg.planner_retry else cfg.seed,
                              fallback=False, static_fallback=cfg.planner_retry)
            replans += 1
            if sub is None:
                plan_failures += 1
                plan_cpu.append(time.process_time() - c0)
                return None
            paths: list[Path] = [[pos[i]] for i in range(n)]
            for i, p in zip(live, sub, strict=True):
                paths[i] = p
            try:
                pl = TPGPolicy(wh, paths, [p[-1] for p in paths], switching=switching,
                               bidir_max=bmax)
            except ValueError:
                plan_failures += 1
                pl = None
            plan_cpu.append(time.process_time() - c0)
            return pl

        def harvest(pl: TPGPolicy | None) -> None:
            nonlocal bidir_groups, reversed_groups, switches
            if pl is not None:
                bidir_groups += pl.bidir_pairs
                reversed_groups += pl.reversed_pairs
                switches += pl.switches

        for t in range(cfg.duration):
            # ---- orders and allocation
            while next_order < len(self.orders) and self.orders[next_order].t_arrival <= t:
                queue.append(self.orders[next_order])
                next_order += 1
            fault = self.dist.fault(t)
            faulted = frozenset(int(i) for i in np.flatnonzero(fault))
            avail = [(i, pos[i]) for i in range(n) if state[i] == IDLE and i not in faulted]
            if avail and queue:
                for rid, o in greedy_nearest(wh, avail, queue):
                    state[rid], order[rid], goal[rid] = TO_PICK, o, o.pick_cell
                    o.t_assigned, o.robot = t, rid
                    queue.remove(o)
                    goal_changed = True
            # ---- replanning
            need = policy is None
            if policy is not None:
                g = policy.g
                working = [i for i in range(n) if i not in faulted]
                seg_left = [i for i in working if policy.done[i] < g.n_actions(i)]
                if sync:
                    if not seg_left:
                        need = True
                    elif t - max(last_move, seg_t0) >= cfg.patience and faulted:
                        need = True  # stuck behind a broken robot
                else:
                    need = (goal_changed or faulted != seg_faulted
                            or any(policy.done[i] >= g.n_actions(i) and pos[i] != goal[i]
                                   for i in working))
                    if not need and pol_name != "async_tpg":
                        el = t - seg_t0
                        late = max((el - g.times[i][policy.done[i] + 1] for i in seg_left),
                                   default=0)
                        need = late >= cfg.lag
            if need:
                new = plan(t, faulted)
                if new is not None:
                    harvest(policy)
                    policy = new
                    seg_t0 = t
                    seg_faulted = faulted
                    goal_changed = False
            # ---- execute one tick
            stalled = self.dist.stalled(t)
            prev = list(pos)
            if policy is not None:
                policy.step(t, stalled, np.zeros(n, dtype=np.bool_))
                pos = policy.positions()
            moved = pos != prev
            if moved:
                last_move = t
                freeze = 0
                in_deadlock = False
            walls = {pos[f] for f in faulted}
            work_left = any(pos[i] != goal[i] and goal[i] not in walls
                            for i in range(n) if i not in faulted)
            if not moved and work_left:
                freeze += 1
                longest_freeze = max(longest_freeze, freeze)
                if freeze >= cfg.deadlock_ticks and not in_deadlock:
                    deadlocks += 1
                    in_deadlock = True
            for i in range(n):
                if (pos[i] == prev[i] and pos[i] != goal[i] and not stalled[i]
                        and i not in faulted):
                    blocked_ticks += 1
            # ---- task state machines (a broken robot's task is paused)
            for i in range(n):
                if i in faulted:
                    continue
                s = state[i]
                if s == TO_PICK and pos[i] == goal[i]:
                    state[i], dwell[i] = PICKING, cfg.pick_time
                elif s == PICKING:
                    dwell[i] -= 1
                    if dwell[i] <= 0:
                        cur = order[i]
                        assert cur is not None
                        state[i], goal[i] = TO_DROP, cur.station
                        goal_changed = True
                elif s == TO_DROP and pos[i] == goal[i]:
                    state[i], dwell[i] = DROPPING, cfg.drop_time
                elif s == DROPPING:
                    dwell[i] -= 1
                    if dwell[i] <= 0:
                        cur = order[i]
                        assert cur is not None
                        cur.t_done = t + 1
                        completed.append(cur)
                        order[i] = None
                        state[i], goal[i] = IDLE, self.homes[i]
                        goal_changed = True
            hist[t + 1] = pos
            rec_states[t + 1] = state
            rec_faults[t + 1] = fault
            rec_goals[t + 1] = goal
            done_curve[t + 1] = len(completed)
        harvest(policy)

        rep = check_paths(wh.rows, hist)
        lat = np.array([o.t_done - o.t_arrival for o in completed], dtype=float)
        return LifelongResult(
            config=asdict(cfg),
            completed=len(completed),
            throughput_per_hour=len(completed) * 3600.0 / cfg.duration,
            mean_latency_s=float(lat.mean()) if lat.size else float("nan"),
            collisions=rep.n_collisions,
            invalid_moves=len(rep.invalid_moves) + len(rep.obstacle_hits),
            deadlocks=deadlocks,
            longest_freeze=longest_freeze,
            replans=replans,
            plan_failures=plan_failures,
            plan_ms_mean=float(np.mean(plan_cpu) * 1000.0) if plan_cpu else 0.0,
            blocked_frac=blocked_ticks / (n * cfg.duration),
            n_breakdowns=len(self.dist.breakdowns),
            bidir_groups=bidir_groups,
            reversed_groups=reversed_groups,
            switches=switches,
            wall_s=time.perf_counter() - t_wall,
            history=hist,
            states=rec_states,
            faults=rec_faults,
            goals=rec_goals,
            done_curve=done_curve,
        )


def run_lifelong(cfg: LifelongConfig) -> LifelongResult:
    return LifelongExec(cfg).run()
