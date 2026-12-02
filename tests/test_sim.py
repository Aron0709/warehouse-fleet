import numpy as np
import pytest

from fleetsim.allocation import greedy_nearest, hungarian
from fleetsim.orders import Order, generate_orders
from fleetsim.sim import SimConfig, run
from fleetsim.warehouse import make_warehouse

WH = make_warehouse()


def test_orders_are_seeded_and_poisson_rate():
    a = generate_orders(WH, 900, 3600, seed=1)
    b = generate_orders(WH, 900, 3600, seed=1)
    assert [(o.t_arrival, o.pick_cell) for o in a] == [(o.t_arrival, o.pick_cell) for o in b]
    assert 800 < len(a) < 1000
    assert all(o.pick_cell in WH.pick_cells and o.station in WH.stations for o in a)


def test_hungarian_never_worse_than_greedy_in_total_distance():
    rng = np.random.default_rng(0)
    for _ in range(20):
        robots = [(i, int(c)) for i, c in enumerate(rng.choice(WH.free_cells, 6, replace=False))]
        orders = [Order(k, 0, int(c), WH.stations[0]) for k, c in
                  enumerate(rng.choice(WH.pick_cells, 6, replace=False))]

        def total(pairs, robots=robots):
            pos = dict(robots)
            return sum(WH.dist[pos[r], o.pick_cell] for r, o in pairs)

        g, h = greedy_nearest(WH, robots, orders), hungarian(WH, robots, orders)
        assert len(g) == len(h) == 6
        assert total(h) <= total(g)


@pytest.mark.parametrize("planner", ["prioritized", "cbs", "bcbs"])
@pytest.mark.parametrize("allocator", ["greedy", "hungarian"])
def test_short_simulation_is_collision_free(planner, allocator):
    res = run(SimConfig(n_robots=6, planner=planner, allocator=allocator, duration=300,
                        order_rate=600, seed=3, planner_time_limit=0.3))
    assert res.collisions == 0
    assert res.invalid_moves == 0
    assert res.completed > 10
    assert 0 < res.utilization <= 1


def test_battery_forces_charging():
    res = run(SimConfig(n_robots=4, planner="prioritized", duration=600, order_rate=2000,
                        battery_move=0.5, seed=0))
    assert res.charges > 0
    assert res.min_battery > 0
    assert res.collisions == 0
