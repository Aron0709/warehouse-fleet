import random

import pytest

from fleetsim.mapf import Constraints, cbs, check_paths, prioritized_plan, space_time_astar
from fleetsim.mapf.common import first_conflict
from fleetsim.warehouse import Warehouse, make_warehouse

WH = make_warehouse()

CORRIDOR = Warehouse([
    "XXXXXXX",
    "X.....X",
    "XXX.XXX",
    "XXXXXXX",
])


def random_instance(n, seed, wh=WH):
    rng = random.Random(seed)
    cells = rng.sample(wh.free_cells, 2 * n)
    return cells[:n], cells[n:]


def test_astar_optimal_without_constraints():
    s, g = WH.cell(1, 0), WH.cell(30, 13)
    path, cost = space_time_astar(WH, s, g, Constraints())
    assert cost == WH.dist[s, g] == len(path) - 1
    assert path[0] == s and path[-1] == g


def test_astar_respects_vertex_and_edge_constraints():
    s, g = WH.cell(1, 0), WH.cell(5, 0)
    cons = Constraints(vertex={(WH.cell(3, 0), 2)})
    path, cost = space_time_astar(WH, s, g, cons)
    assert path[2] != WH.cell(3, 0)
    assert cost == 5  # one wait (or a detour of equal length)
    cons = Constraints(edge={(s, WH.cell(2, 0), 1)})
    path, _ = space_time_astar(WH, s, g, cons)
    assert path[1] != WH.cell(2, 0)


def test_astar_hold_and_goal_reservation():
    s, g = WH.cell(1, 0), WH.cell(4, 0)
    path, cost = space_time_astar(WH, s, g, Constraints(), hold=3)
    assert path[:4] == [s] * 4 and cost == 6
    # goal is occupied at t=9 -> must not "finish" before then
    path, cost = space_time_astar(WH, s, g, Constraints(vertex={(g, 9)}))
    assert cost == 10 and path[9] != g


def test_astar_horizon_cost_is_window_plus_distance():
    s, g = WH.cell(1, 0), WH.cell(30, 0)
    path, cost = space_time_astar(WH, s, g, Constraints(), horizon=5)
    assert len(path) == 6 and cost == WH.dist[s, g]


def test_swap_conflict_detected_and_resolved():
    # two robots that want to swap places in a corridor with a side pocket
    a, b = CORRIDOR.cell(1, 1), CORRIDOR.cell(5, 1)
    naive = [space_time_astar(CORRIDOR, a, b, Constraints())[0],
             space_time_astar(CORRIDOR, b, a, Constraints())[0]]
    assert first_conflict(naive) is not None
    assert not check_paths(CORRIDOR.rows, naive).ok
    res = cbs(CORRIDOR, [a, b], [b, a])
    assert res.ok
    assert check_paths(CORRIDOR.rows, res.paths).ok
    # optimal: B ducks into the pocket (4 + 2 = 6 steps), A waits once (4 + 1 = 5)
    assert res.cost == 11
    # prioritized planning is incomplete: whichever robot goes first drives straight
    # through and the second has no time to reach the pocket.
    assert not prioritized_plan(CORRIDOR, [a, b], [b, a]).ok


def test_checker_catches_edge_swap_and_vertex():
    w = CORRIDOR
    p1 = [w.cell(1, 1), w.cell(2, 1)]
    p2 = [w.cell(2, 1), w.cell(1, 1)]
    rep = check_paths(w.rows, [p1, p2])
    assert len(rep.swap) == 1 and not rep.vertex
    rep = check_paths(w.rows, [[w.cell(1, 1), w.cell(2, 1)], [w.cell(3, 1), w.cell(2, 1)]])
    assert len(rep.vertex) == 1
    rep = check_paths(w.rows, [[w.cell(1, 1), w.cell(3, 1)]])
    assert rep.invalid_moves
    rep = check_paths(w.rows, [[w.cell(0, 0)]])
    assert rep.obstacle_hits


@pytest.mark.parametrize("n", [4, 6])
@pytest.mark.parametrize("seed", range(4))
def test_cbs_optimal_and_collision_free(n, seed):
    s, g = random_instance(n, seed)
    res = cbs(WH, s, g, time_limit=10)
    assert res.ok
    assert check_paths(WH.rows, res.paths).ok
    lb = sum(int(WH.dist[a, b]) for a, b in zip(s, g, strict=True))
    assert res.cost >= lb
    pp = prioritized_plan(WH, s, g)
    if pp.ok:
        assert res.cost <= pp.cost  # CBS is optimal, prioritized is not


@pytest.mark.parametrize("seed", range(3))
def test_bounded_suboptimal_cbs_within_bound(seed):
    s, g = random_instance(6, 100 + seed)
    opt = cbs(WH, s, g, time_limit=10)
    sub = cbs(WH, s, g, time_limit=10, suboptimality=1.2)
    assert opt.ok and sub.ok
    assert check_paths(WH.rows, sub.paths).ok
    assert opt.cost <= sub.cost <= 1.2 * opt.cost + 1e-9


@pytest.mark.parametrize("seed", range(3))
def test_windowed_plans_conflict_free_inside_window(seed):
    s, g = random_instance(15, 200 + seed)
    W = 10
    for res in (cbs(WH, s, g, horizon=W, suboptimality=1.2, time_limit=5),
                prioritized_plan(WH, s, g, horizon=W)):
        assert res.ok
        clipped = [[p[min(t, len(p) - 1)] for t in range(W + 1)] for p in res.paths]
        assert check_paths(WH.rows, clipped).ok


def test_cbs_matches_brute_force_lower_bound_on_independent_agents():
    # agents in different aisles never interact -> CBS cost == sum of distances
    s = [WH.cell(1, 0), WH.cell(1, 6)]
    g = [WH.cell(20, 0), WH.cell(20, 6)]
    res = cbs(WH, s, g)
    assert res.cost == sum(WH.dist[a, b] for a, b in zip(s, g, strict=True))
    assert res.expanded == 0
