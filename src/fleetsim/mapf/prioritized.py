"""Prioritized planning: agents plan one at a time with space-time A* against a
reservation table filled by higher-priority agents (Silver 2005, "Cooperative A*")."""

from __future__ import annotations

import random
import time
from collections.abc import Sequence

from ..warehouse import Warehouse
from .astar import space_time_astar
from .common import Constraints, Path, PlanResult


def reserve(table: Constraints, path: Path, horizon: int | None) -> None:
    """Add ``path`` to a reservation table (vertex, swap edges, and parking at the end)."""
    for t, c in enumerate(path):
        table.vertex.add((c, t))
        if t > 0 and path[t - 1] != c:
            # forbid the opposite traversal at the same time step (swap conflict)
            table.edge.add((c, path[t - 1], t))
    end = len(path) - 1
    if horizon is None:
        prev = table.permanent.get(path[-1])
        table.permanent[path[-1]] = end if prev is None else min(prev, end)
    else:
        for t in range(end + 1, horizon + 1):
            table.vertex.add((path[-1], t))


def default_order(wh: Warehouse, starts: Sequence[int], goals: Sequence[int],
                  holds: Sequence[int]) -> list[int]:
    """Agents pinned by a service dwell first, then longest remaining distance first."""
    return sorted(range(len(starts)),
                  key=lambda i: (-(holds[i] > 0), -int(wh.dist[starts[i], goals[i]]), i))


def prioritized_plan(
    wh: Warehouse,
    starts: Sequence[int],
    goals: Sequence[int],
    holds: Sequence[int] | None = None,
    horizon: int | None = None,
    order: Sequence[int] | None = None,
    max_restarts: int = 10,
    seed: int = 0,
    time_limit: float = 1.0,
) -> PlanResult:
    t0 = time.process_time()
    n = len(starts)
    holds = list(holds) if holds is not None else [0] * n
    order = list(order) if order is not None else default_order(wh, starts, goals, holds)
    rng = random.Random(seed)
    for attempt in range(max_restarts + 1):
        table = Constraints()
        paths: list[Path | None] = [None] * n
        cost = 0.0
        failed: int | None = None
        for i in order:
            res = space_time_astar(wh, starts[i], goals[i], table, horizon, holds[i])
            if res is None:
                failed = i
                break
            paths[i], c = res
            cost += c
            reserve(table, res[0], horizon)
        if failed is None:
            return PlanResult([p for p in paths if p is not None], cost, attempt,
                              time.process_time() - t0, "prioritized")
        if time.process_time() - t0 > time_limit:
            break
        # restart: promote the failed agent; shuffle the rest after a few tries
        rest = [i for i in order if i != failed]
        if attempt >= 2:
            rng.shuffle(rest)
        order = [failed, *rest]
    return PlanResult(None, 0.0, max_restarts, time.process_time() - t0, "prioritized")
