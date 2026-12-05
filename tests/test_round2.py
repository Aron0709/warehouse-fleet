"""Round 2: offline BTPG-max, windowed (WinkTPG-style) execution, lifelong execution loop."""

import random

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from fleetsim.execution import (
    Breakdown,
    Disturbances,
    TemporalPlanGraph,
    execute,
    sample_disturbances,
)
from fleetsim.execution.btpg_max import (
    find_bidirectional,
    group_open,
    group_pairs,
    orientation_is_acyclic,
)
from fleetsim.execution.executors import TPGPolicy
from fleetsim.execution.windowed import plan_window, plan_with_static
from fleetsim.lifelong_exec import POLICIES, LifelongConfig, run_lifelong
from fleetsim.mapf import cbs, check_paths, prioritized_plan
from fleetsim.mapf.common import first_conflict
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


def _plan(n, seed):
    rng = random.Random(seed)
    cells = rng.sample(WH.free_cells, 2 * n)
    r = prioritized_plan(WH, cells[:n], cells[n:], time_limit=1.0)
    return r.paths


def test_groups_partition_pairs():
    paths = _plan(12, 4)
    assert paths is not None
    g = TemporalPlanGraph(paths)
    groups = group_pairs(g)
    assert sum(len(x) for x in groups) == len(g.pairs)
    for grp in groups:  # one (first robot, second robot) per group
        assert len({(p.first[0], p.second[0]) for p in grp}) == 1


def test_every_orientation_of_btpg_max_groups_is_acyclic():
    """The defining BTPG-max property, checked on random orientations of the chosen groups."""
    rng = random.Random(0)
    found = 0
    for seed in range(6):
        paths = _plan(14, 100 + seed)
        if paths is None:
            continue
        g = TemporalPlanGraph(paths)
        groups = find_bidirectional(g)
        found += len(groups)
        assert orientation_is_acyclic(g)
        for _ in range(40):
            flipped = [grp for grp in groups if rng.random() < 0.5]
            for grp in flipped:
                for p in grp:
                    g.switch(p)
            assert orientation_is_acyclic(g)
            for grp in flipped:
                for p in grp:
                    g.switch(p)
    assert found > 0


def _cross_plan():
    a0, a1 = CROSS.cell(2, 3), CROSS.cell(5, 3)
    b0, b1 = CROSS.cell(3, 1), CROSS.cell(3, 4)
    r = cbs(CROSS, [a0, b0], [a1, b1])
    assert r.paths is not None
    assert r.paths[0][1] == CROSS.cell(3, 3) and r.paths[1][2] == CROSS.cell(3, 3)
    return r.paths


def test_btpg_max_lets_the_ready_robot_go_first():
    paths = _cross_plan()
    d = Disturbances(np.zeros((60, 2), dtype=np.bool_), [Breakdown(0, 0, 10)])
    tpg = execute("tpg", CROSS, paths, d)
    bmax = execute("btpg_max", CROSS, paths, d)
    assert tpg.collisions == 0 and bmax.collisions == 0 and not bmax.deadlock
    assert bmax.bidir_pairs >= 1 and bmax.reversed_pairs == 1
    c_tpg, c_bmax = tpg.completion[1], bmax.completion[1]
    assert c_tpg is not None and c_bmax is not None and c_bmax < c_tpg


def test_btpg_max_respects_every_dependency_in_its_final_orientation():
    """Dependency consistency: replay execution, record when every event happened, and
    check that each pair's `first` robot left the cell no later than `second` arrived."""
    for seed in range(4):
        paths = _plan(16, 200 + seed)
        if paths is None:
            continue
        n = len(paths)
        d = sample_disturbances(n, 400, 0.3, seed)
        pol = TPGPolicy(WH, paths, [p[-1] for p in paths], bidir_max=True)
        at: dict[tuple[int, int], int] = {(i, 0): 0 for i in range(n)}
        for t in range(400):
            if pol.finished(range(n)):
                break
            pol.step(t, d.stalled(t), d.fault(t))
            for i in range(n):
                at.setdefault((i, pol.done[i]), t + 1)
        assert pol.finished(range(n))
        for p in pol.g.pairs:
            assert at[p.leave] <= at[p.second], (p.cell, p.first, p.second)
        assert all(not group_open(grp, pol.done) for grp in pol.bidir)


def test_plan_window_is_conflict_free_and_cut():
    rng = random.Random(5)
    cells = rng.sample(WH.free_cells, 40)
    paths = plan_window(WH, cells[:20], cells[20:], window=8)
    assert paths is not None
    assert all(len(p) <= 9 for p in paths)
    assert first_conflict(paths) is None
    TemporalPlanGraph(paths)  # acyclic and valid


def test_static_fallback_always_returns_a_valid_window():
    corridor = Warehouse(["XXXXXXX", "X.....X", "XXXXXXX"])
    a, b = corridor.cell(1, 1), corridor.cell(5, 1)
    # a head-on swap in a dead-end corridor has no solution at all
    assert plan_window(corridor, [a, b], [b, a], window=6, use_cbs=False,
                       fallback=False) is None
    paths = plan_with_static(corridor, [a, b], [b, a], window=6)
    assert first_conflict(paths) is None
    rng = random.Random(9)
    cells = rng.sample(WH.free_cells, 80)
    paths = plan_with_static(WH, cells[:40], cells[40:], window=10)
    assert first_conflict(paths) is None and all(len(p) <= 11 for p in paths)
    TemporalPlanGraph(paths)


def test_wink_replans_and_routes_around_a_dead_robot():
    loop = Warehouse([
        "XXXXXXXXX",
        "X.......X",
        "X.XXXXX.X",
        "X.......X",
        "XXXXXXXXX",
    ])
    r = cbs(loop, [loop.cell(3, 1), loop.cell(1, 1)], [loop.cell(7, 1), loop.cell(6, 1)])
    assert r.paths is not None
    d = Disturbances(np.zeros((200, 2), dtype=np.bool_), [Breakdown(0, 1, None)])
    e = execute("wink", loop, r.paths, d)
    assert e.collisions == 0 and not e.deadlock and e.replans >= 1
    assert e.completion[1] is not None


@settings(max_examples=60, deadline=None)
@given(
    n=st.integers(2, 14),
    seed=st.integers(0, 10_000),
    p=st.floats(0.0, 0.5),
    breakdown=st.sampled_from(["none", "transient", "permanent"]),
    method=st.sampled_from(["btpg_max", "btpg_max_repair", "wink"]),
)
def test_property_round2_execution_never_collides(n, seed, p, breakdown, method):
    paths = _plan(n, seed)
    if paths is None:
        return
    rng = random.Random(seed)
    bds = []
    if breakdown != "none":
        t0 = rng.randrange(0, 15)
        bds = [Breakdown(rng.randrange(n), t0, 20 if breakdown == "transient" else None)]
    d = sample_disturbances(n, 600, p, seed, bds)
    e = execute(method, WH, paths, d)
    rep = check_paths(WH.rows, e.trajectory)
    assert rep.ok, (rep.vertex[:3], rep.swap[:3], rep.invalid_moves[:3])
    if breakdown != "permanent" or method != "btpg_max":
        assert not e.deadlock


def test_lifelong_policies_are_collision_free():
    for pol in POLICIES:
        r = run_lifelong(LifelongConfig(n_robots=8, policy=pol, duration=300, p_delay=0.2,
                                        breakdown_rate=6.0, seed=3))
        assert r.collisions == 0 and r.invalid_moves == 0, pol
        assert r.deadlocks == 0, pol
        assert r.completed > 0, pol
        assert r.n_breakdowns > 0
