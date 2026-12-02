"""Lifelong warehouse simulation: orders arrive, get allocated, robots plan and move.

Path planning follows the Rolling-Horizon Collision Resolution scheme (Li et al.,
AAAI 2021): every replan, all robots are planned jointly but conflicts are only
resolved for the next ``horizon`` steps; we replan at least every ``replan_every``
(<= horizon) steps, and also as soon as any robot receives a new goal.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from enum import Enum

import numpy as np

from .allocation import ALLOCATORS
from .mapf.cbs import cbs
from .mapf.checker import check_paths
from .mapf.common import Path, PlanResult, pos_at
from .mapf.prioritized import prioritized_plan
from .orders import Order, generate_orders
from .warehouse import Warehouse, make_warehouse


class State(str, Enum):
    IDLE = "idle"
    TO_PICK = "to_pick"
    PICKING = "picking"
    TO_DROP = "to_drop"
    DROPPING = "dropping"
    TO_CHARGE = "to_charge"
    CHARGING = "charging"


BUSY = {State.TO_PICK, State.PICKING, State.TO_DROP, State.DROPPING}
PLANNERS = ("prioritized", "cbs", "bcbs")


@dataclass
class SimConfig:
    n_robots: int = 10
    planner: str = "cbs"  # prioritized | cbs (optimal, w=1) | bcbs (bounded-suboptimal)
    allocator: str = "greedy"  # greedy | hungarian
    duration: int = 3600  # steps; one step = 1 s, robot speed 1 cell/s
    order_rate: float = 900.0  # orders per hour (Poisson)
    seed: int = 0
    horizon: int = 10  # RHCR window W
    replan_every: int = 5  # h <= W
    pick_time: int = 3
    drop_time: int = 3
    battery_move: float = 0.1  # % per cell moved
    battery_idle: float = 0.02  # % per step waiting away from the charger
    charge_rate: float = 0.5  # % per step on own charger
    battery_low: float = 30.0
    battery_resume: float = 80.0
    battery_reserve: float = 10.0  # must still have this much after finishing + going home
    planner_time_limit: float = 1.0
    bcbs_w: float = 1.2
    record: bool = False


@dataclass
class Robot:
    id: int
    pos: int
    home: int
    battery: float = 100.0
    state: State = State.IDLE
    goal: int = -1
    order: Order | None = None
    dwell: int = 0
    n_charges: int = 0


@dataclass
class Frame:
    t: int
    positions: list[int]
    states: list[str]
    goals: list[int]
    batteries: list[float]
    plans: list[list[int]]
    completed: int
    queue: int
    pending_picks: list[int]


@dataclass
class SimResult:
    config: dict
    completed: int
    throughput_per_hour: float
    mean_latency_s: float
    p90_latency_s: float
    backlog_end: int
    utilization: float
    n_plans: int
    plan_ms_mean: float
    plan_ms_p95: float
    plan_ms_max: float
    fallbacks_prioritized: int
    fallbacks_wait: int
    collisions: int
    invalid_moves: int
    charges: int
    min_battery: float
    wall_s: float
    frames: list[Frame] = field(default_factory=list, repr=False)

    def summary(self) -> dict:
        d = asdict(self)
        d.pop("frames")
        return d


class Simulator:
    def __init__(self, cfg: SimConfig, wh: Warehouse | None = None) -> None:
        if cfg.planner not in PLANNERS:
            raise ValueError(f"unknown planner {cfg.planner}")
        if cfg.replan_every > cfg.horizon:
            raise ValueError("replan_every must be <= horizon")
        self.cfg = cfg
        self.wh = wh or make_warehouse(n_chargers=max(20, cfg.n_robots))
        if cfg.n_robots > len(self.wh.chargers):
            raise ValueError("need one charger (home) per robot")
        ch = self.wh.chargers
        homes = [ch[round(i * (len(ch) - 1) / max(1, cfg.n_robots - 1))] for i in
                 range(cfg.n_robots)] if cfg.n_robots > 1 else [ch[len(ch) // 2]]
        self.robots = [Robot(i, h, h, goal=h) for i, h in enumerate(homes)]
        self.orders = generate_orders(self.wh, cfg.order_rate, cfg.duration, cfg.seed)
        self.allocate = ALLOCATORS[cfg.allocator]

    # ------------------------------------------------------------------ planning
    def _plan(self) -> tuple[list[Path], PlanResult | None, str]:
        cfg, wh = self.cfg, self.wh
        starts = [r.pos for r in self.robots]
        goals = [r.goal for r in self.robots]
        holds = [r.dwell if r.state in (State.PICKING, State.DROPPING) else 0
                 for r in self.robots]
        res: PlanResult | None = None
        if cfg.planner == "prioritized":
            res = prioritized_plan(wh, starts, goals, holds, cfg.horizon,
                                   time_limit=cfg.planner_time_limit, seed=cfg.seed)
        else:
            w = 1.0 if cfg.planner == "cbs" else cfg.bcbs_w
            res = cbs(wh, starts, goals, holds, cfg.horizon,
                      time_limit=cfg.planner_time_limit, suboptimality=w)
        if res.ok:
            assert res.paths is not None
            return res.paths, res, "primary"
        if cfg.planner != "prioritized":
            res2 = prioritized_plan(wh, starts, goals, holds, cfg.horizon,
                                    time_limit=cfg.planner_time_limit, seed=cfg.seed)
            res2.runtime_s += res.runtime_s
            if res2.ok:
                assert res2.paths is not None
                return res2.paths, res2, "prioritized"
            res = res2
        # last resort: everybody waits in place (trivially collision-free)
        return [[s] for s in starts], res, "wait"

    # ------------------------------------------------------------------ main loop
    def run(self) -> SimResult:
        cfg = self.cfg
        t_wall = time.perf_counter()
        robots = self.robots
        n = len(robots)
        queue: list[Order] = []
        next_order = 0
        history = np.zeros((cfg.duration + 1, n), dtype=np.int32)
        history[0] = [r.pos for r in robots]
        plans: list[Path] = [[r.pos] for r in robots]
        plan_t0 = 0
        dirty = True
        plan_times: list[float] = []
        fb_pp = fb_wait = 0
        busy_steps = 0
        completed: list[Order] = []
        frames: list[Frame] = []
        min_batt = 100.0

        for t in range(cfg.duration):
            while next_order < len(self.orders) and self.orders[next_order].t_arrival <= t:
                queue.append(self.orders[next_order])
                next_order += 1
            # ---- allocation
            avail = [(r.id, r.pos) for r in robots
                     if r.state == State.IDLE and r.battery >= cfg.battery_low]
            if avail and queue:
                for rid, o in self.allocate(self.wh, avail, queue, self._energy_ok):
                    r = robots[rid]
                    r.state, r.order, r.goal = State.TO_PICK, o, o.pick_cell
                    o.t_assigned, o.robot = t, rid
                    queue.remove(o)
                    dirty = True
            # ---- planning
            if dirty or t - plan_t0 >= cfg.replan_every:
                plans, res, how = self._plan()
                plan_t0 = t
                dirty = False
                if res is not None:
                    plan_times.append(res.runtime_s)
                fb_pp += how == "prioritized"
                fb_wait += how == "wait"
            # ---- move one step
            k = t + 1 - plan_t0
            for i, r in enumerate(robots):
                prev = r.pos
                r.pos = pos_at(plans[i], k)
                if r.pos != prev:
                    r.battery -= cfg.battery_move
                elif r.pos == r.home:
                    r.battery = min(100.0, r.battery + cfg.charge_rate)
                else:
                    r.battery -= cfg.battery_idle
                min_batt = min(min_batt, r.battery)
            history[t + 1] = [r.pos for r in robots]
            # ---- state machine
            for r in robots:
                busy_steps += r.state in BUSY
                if self._update_robot(r, t + 1, completed):
                    dirty = True
            if cfg.record:
                frames.append(self._frame(t + 1, plans, k, len(completed), queue))

        rep = check_paths(self.wh.rows, history)
        lat = np.array([o.t_done - o.t_arrival for o in completed], dtype=float)
        pt = np.array(plan_times) * 1000.0 if plan_times else np.zeros(1)
        hours = cfg.duration / 3600.0
        return SimResult(
            config=asdict(cfg),
            completed=len(completed),
            throughput_per_hour=len(completed) / hours,
            mean_latency_s=float(lat.mean()) if lat.size else float("nan"),
            p90_latency_s=float(np.percentile(lat, 90)) if lat.size else float("nan"),
            backlog_end=len(queue) + sum(r.order is not None for r in robots),
            utilization=busy_steps / (n * cfg.duration),
            n_plans=len(plan_times),
            plan_ms_mean=float(pt.mean()),
            plan_ms_p95=float(np.percentile(pt, 95)),
            plan_ms_max=float(pt.max()),
            fallbacks_prioritized=fb_pp,
            fallbacks_wait=fb_wait,
            collisions=rep.n_collisions,
            invalid_moves=len(rep.invalid_moves) + len(rep.obstacle_hits),
            charges=sum(r.n_charges for r in robots),
            min_battery=min_batt,
            wall_s=time.perf_counter() - t_wall,
            frames=frames,
        )

    def _energy_ok(self, rid: int, o: Order) -> bool:
        r, d = self.robots[rid], self.wh.dist
        trip = int(d[r.pos, o.pick_cell] + d[o.pick_cell, o.station] + d[o.station, r.home])
        # 1.5x slack for waits/detours caused by other robots
        need = 1.5 * trip * self.cfg.battery_move
        return r.battery - need >= self.cfg.battery_reserve

    def _update_robot(self, r: Robot, t: int, completed: list[Order]) -> bool:
        """Advance one robot's task state machine. Returns True if its goal changed."""
        cfg = self.cfg
        s = r.state
        if s == State.TO_PICK and r.pos == r.goal:
            r.state, r.dwell = State.PICKING, cfg.pick_time
        elif s == State.PICKING:
            if r.pos != r.goal:  # pushed off the spot by the planner: go back
                r.state = State.TO_PICK
            else:
                r.dwell -= 1
                if r.dwell <= 0:
                    assert r.order is not None
                    r.state, r.goal = State.TO_DROP, r.order.station
                    return True
        elif s == State.TO_DROP and r.pos == r.goal:
            r.state, r.dwell = State.DROPPING, cfg.drop_time
        elif s == State.DROPPING:
            if r.pos != r.goal:
                r.state = State.TO_DROP
            else:
                r.dwell -= 1
                if r.dwell <= 0:
                    assert r.order is not None
                    r.order.t_done = t
                    completed.append(r.order)
                    r.order = None
                    r.goal = r.home
                    if r.battery < cfg.battery_low:
                        r.state = State.TO_CHARGE
                        r.n_charges += 1
                    else:
                        r.state = State.IDLE
                    return True
        elif s == State.IDLE and r.battery < cfg.battery_low:
            r.state, r.goal = State.TO_CHARGE, r.home
            r.n_charges += 1
        elif s == State.TO_CHARGE and r.pos == r.home:
            r.state = State.CHARGING
        elif s == State.CHARGING and r.battery >= cfg.battery_resume:
            r.state = State.IDLE
        return False

    def _frame(self, t: int, plans: list[Path], k: int, n_done: int,
               queue: list[Order]) -> Frame:
        rs = self.robots
        return Frame(
            t=t,
            positions=[r.pos for r in rs],
            states=[r.state.value for r in rs],
            goals=[r.goal for r in rs],
            batteries=[r.battery for r in rs],
            plans=[[pos_at(p, j) for j in range(k, min(len(p), k + self.cfg.horizon))]
                   for p in plans],
            completed=n_done,
            queue=len(queue),
            pending_picks=[o.pick_cell for o in queue],
        )


def run(cfg: SimConfig) -> SimResult:
    return Simulator(cfg).run()
