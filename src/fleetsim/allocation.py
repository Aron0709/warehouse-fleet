"""Task allocation: which idle robot takes which pending order.

Both allocators minimise robot travel to the pick location; they differ in how they
search. Costs are true shortest-path distances on the warehouse graph.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from .orders import Order
from .warehouse import Warehouse

Feasible = Callable[[int, Order], bool]
"""feasible(robot_id, order) -> can the robot finish the order and get home on its battery?"""


def _always(_: int, __: Order) -> bool:
    return True


def greedy_nearest(wh: Warehouse, robots: Sequence[tuple[int, int]],
                   orders: Sequence[Order], feasible: Feasible = _always,
                   ) -> list[tuple[int, Order]]:
    """FIFO greedy: oldest order first, each grabs the nearest free (feasible) robot."""
    free = list(robots)
    out: list[tuple[int, Order]] = []
    for o in orders:  # orders are already FIFO
        if not free:
            break
        ok = [j for j in range(len(free)) if feasible(free[j][0], o)]
        if not ok:
            continue
        k = min(ok, key=lambda j: (wh.dist[free[j][1], o.pick_cell], free[j][0]))
        rid, _ = free.pop(k)
        out.append((rid, o))
    return out


def hungarian(wh: Warehouse, robots: Sequence[tuple[int, int]], orders: Sequence[Order],
              feasible: Feasible = _always, window: int = 2) -> list[tuple[int, Order]]:
    """Optimal batch assignment (min total travel) with scipy's linear_sum_assignment.

    Only the oldest ``window * n_free_robots`` orders are candidates, which bounds the
    queue position an order can be skipped by and so prevents starvation.
    """
    if not robots or not orders:
        return []
    cand = list(orders[: max(len(robots), window * len(robots))])
    big = 1e6
    cost = np.array([[wh.dist[pos, o.pick_cell] if feasible(rid, o) else big for o in cand]
                     for rid, pos in robots], dtype=float)
    r_idx, o_idx = linear_sum_assignment(cost)
    return [(robots[r][0], cand[c]) for r, c in zip(r_idx, o_idx, strict=True)
            if cost[r, c] < big]


ALLOCATORS = {"greedy": greedy_nearest, "hungarian": hungarian}
