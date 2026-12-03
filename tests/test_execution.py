"""Robust plan execution: TPG / BTPG / local repair vs. naive clock-driven execution."""

import random

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from fleetsim.execution import (
    Breakdown,
    Disturbances,
    TemporalPlanGraph,
    compress,
    execute,
    sample_disturbances,
)
from fleetsim.mapf import cbs, check_paths, prioritized_plan
from fleetsim.warehouse import Warehouse, make_warehouse

WH = make_warehouse()

CROSS = Warehouse([
    "XXXXXXX",
    "XXX.XXX",
    "XXX.XXX",
    "X.....X",
    "XXX.XXX",
    "XXXXXXX",
])

LOOP = Warehouse([
    "XXXXXXXXX",
    "X.......X",
    "X.XXXXX.X",
    "X.......X",
    "XXXXXXXXX",
])


def no_disturbance(n, horizon=200, breakdowns=()):
    return Disturbances(np.zeros((horizon, n), dtype=np.bool_), list(breakdowns))


def test_compress_drops_waits():
    cells, times = compress([5, 5, 6, 6, 6, 7])
    assert cells == [5, 6, 7] and times == [0, 2, 5]


def test_tpg_without_delays_reproduces_plan():
    rng = random.Random(3)
    cells = rng.sample(WH.free_cells, 24)
    r = cbs(WH, cells[:12], cells[12:], time_limit=2.0, suboptimality=1.2)
    assert r.paths is not None
    makespan = max(len(p) for p in r.paths) - 1
    for m in ("naive", "reactive", "tpg", "btpg"):
        e = execute(m, WH, r.paths, no_disturbance(12))
        assert e.collisions == 0 and not e.deadlock
        assert e.makespan is not None and e.makespan <= makespan


def _cross_plan():
    a0, a1 = CROSS.cell(2, 3), CROSS.cell(5, 3)
    b0, b1 = CROSS.cell(3, 1), CROSS.cell(3, 4)
    r = cbs(CROSS, [a0, b0], [a1, b1])
    assert r.paths is not None
    # robot 0 crosses the centre first, robot 1 follows right behind
    assert r.paths[0][1] == CROSS.cell(3, 3) and r.paths[1][2] == CROSS.cell(3, 3)
    return r.paths


def test_naive_collides_and_tpg_waits_when_a_robot_is_late():
    paths = _cross_plan()
    delay = np.zeros((50, 2), dtype=np.bool_)
    delay[0, 0] = True  # robot 0 is one tick late
    d = Disturbances(delay)
    naive = execute("naive", CROSS, paths, d)
    assert naive.collisions >= 1
    for m in ("reactive", "tpg", "btpg"):
        e = execute(m, CROSS, paths, d)
        assert e.collisions == 0 and not e.deadlock, m


def test_btpg_switches_passing_order_around_a_stopped_robot():
    paths = _cross_plan()
    d = no_disturbance(2, breakdowns=[Breakdown(0, 0, 10)])
    tpg = execute("tpg", CROSS, paths, d)
    btpg = execute("btpg", CROSS, paths, d)
    assert tpg.collisions == 0 and btpg.collisions == 0
    assert btpg.switches >= 1
    c_tpg, c_btpg = tpg.completion[1], btpg.completion[1]
    assert c_tpg is not None and c_btpg is not None
    assert c_btpg < c_tpg  # robot 1 no longer waits for the broken robot 0


def test_switch_refused_when_it_would_close_a_cycle():
    a, b, c, dd = CROSS.cell(2, 3), CROSS.cell(3, 3), CROSS.cell(4, 3), CROSS.cell(3, 2)
    # robot 0: a -> b -> c. Robot 1 waits at d, then passes b and a after robot 0.
    g = TemporalPlanGraph([[a, b, c], [dd, dd, dd, b, a]])
    pair_b = next(p for p in g.pairs if p.cell == b)
    # letting robot 1 through b first would need robot 0 to vacate a first, but
    # robot 0 can only vacate a by entering b: a cycle, i.e. a deadlock.
    assert not g.can_switch(pair_b, [0, 0])
    # without the second shared cell the same switch is fine
    g2 = TemporalPlanGraph([[a, b, c], [dd, dd, dd, b, CROSS.cell(3, 4)]])
    assert g2.can_switch(g2.pairs[0], [0, 0])


def test_permanent_breakdown_deadlocks_tpg_and_local_repair_reroutes():
    a0, a1 = LOOP.cell(3, 1), LOOP.cell(7, 1)
    b0, b1 = LOOP.cell(1, 1), LOOP.cell(6, 1)
    r = cbs(LOOP, [a0, b0], [a1, b1])
    assert r.paths is not None
    d = no_disturbance(2, breakdowns=[Breakdown(0, 1, None)])  # robot 0 dies in the corridor
    tpg = execute("tpg", LOOP, r.paths, d)
    assert tpg.deadlock and tpg.collisions == 0
    naive = execute("naive", LOOP, r.paths, d)
    assert naive.collisions > 0  # drives straight through the dead robot
    reactive = execute("reactive", LOOP, r.paths, d)
    assert reactive.deadlock
    rep = execute("tpg_repair", LOOP, r.paths, d)
    assert not rep.deadlock and rep.collisions == 0 and rep.repairs == 1
    assert rep.completion[1] is not None
    # it went around the bottom of the loop
    assert any(LOOP.xy(int(c))[1] == 3 for c in rep.trajectory[:, 1])


@settings(max_examples=150, deadline=None)
@given(
    n=st.integers(2, 14),
    seed=st.integers(0, 10_000),
    p=st.floats(0.0, 0.6),
    breakdown=st.sampled_from(["none", "transient", "permanent"]),
    method=st.sampled_from(["tpg", "btpg", "tpg_repair", "btpg_repair"]),
)
def test_property_tpg_execution_never_collides(n, seed, p, breakdown, method):
    rng = random.Random(seed)
    cells = rng.sample(WH.free_cells, 2 * n)
    r = prioritized_plan(WH, cells[:n], cells[n:], time_limit=1.0)
    if r.paths is None:
        return
    bds = []
    if breakdown != "none":
        t0 = rng.randrange(0, 15)
        bds = [Breakdown(rng.randrange(n), t0, 20 if breakdown == "transient" else None)]
    d = sample_disturbances(n, 600, p, seed, bds)
    e = execute(method, WH, r.paths, d)
    rep = check_paths(WH.rows, e.trajectory)
    assert rep.ok, (rep.vertex[:3], rep.swap[:3], rep.invalid_moves[:3])
    if breakdown != "permanent":
        assert not e.deadlock  # delays and temporary stops only slow a TPG down
