"""Seeded Poisson order stream."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .warehouse import Warehouse


@dataclass
class Order:
    id: int
    t_arrival: int
    pick_cell: int  # aisle cell in front of the shelf holding the item
    station: int  # pick/pack station the tote must be delivered to
    t_assigned: int = -1
    t_done: int = -1
    robot: int = -1


def generate_orders(wh: Warehouse, rate_per_hour: float, duration_s: int, seed: int,
                    seconds_per_step: float = 1.0) -> list[Order]:
    """Poisson arrivals (one draw per time step), uniform shelf location and station."""
    rng = np.random.default_rng(seed)
    lam = rate_per_hour / 3600.0 * seconds_per_step
    counts = rng.poisson(lam, size=duration_s)
    orders: list[Order] = []
    for t, k in enumerate(counts):
        for _ in range(int(k)):
            pick = int(rng.choice(wh.pick_cells))
            station = int(rng.choice(wh.stations))
            orders.append(Order(len(orders), t, pick, station))
    return orders
