"""Space-time A* — the single-agent low-level planner used by both MAPF methods."""

from __future__ import annotations

import heapq
from collections.abc import Mapping

from ..warehouse import UNREACHABLE, Warehouse
from .common import Constraints, Path


def space_time_astar(
    wh: Warehouse,
    start: int,
    goal: int,
    constraints: Constraints,
    horizon: int | None = None,
    hold: int = 0,
    cat: Mapping[tuple[int, int], int] | None = None,
    max_t: int | None = None,
) -> tuple[Path, float] | None:
    """Plan a time-indexed path from ``start`` to ``goal`` respecting ``constraints``.

    Args:
        horizon: rolling-horizon window W. Constraints matter only for t <= W; a
            node reaching t == W is terminal with cost W + dist(cell, goal). ``None``
            plans the full path to the goal.
        hold: the agent must wait at ``start`` until time ``hold`` (service dwell).
        cat: conflict-avoidance table {(cell, t): n_other_agents}, used only to
            break ties between equal-cost paths (fewer conflicts first).
        max_t: safety bound on path length for full-horizon search.

    Returns:
        (path, cost) or None if no path exists.
    """
    dist = wh.dist[:, goal]
    h0 = int(dist[start])
    if h0 >= UNREACHABLE:
        return None
    if constraints.blocked(start, start, 0):
        return None
    goal_last = constraints.last_vertex_block(goal)
    if max_t is None:
        max_t = constraints.max_time() + hold + h0 + wh.n_cells
    if horizon is not None:
        max_t = min(max_t, horizon)
        hold = min(hold, horizon)

    neighbors = wh.neighbors
    # node key: (cell, t). Priority: (f, conflicts, -t, tiebreak)
    open_heap: list[tuple[int, int, int, int, int, int]] = []
    parent: dict[tuple[int, int], tuple[int, int] | None] = {(start, 0): None}
    g_conf: dict[tuple[int, int], int] = {(start, 0): 0}
    counter = 0
    heapq.heappush(open_heap, (hold + h0, 0, 0, counter, start, 0))
    closed: set[tuple[int, int]] = set()

    while open_heap:
        _, nconf, _, _, cell, t = heapq.heappop(open_heap)
        key = (cell, t)
        if key in closed:
            continue
        closed.add(key)

        # terminal tests
        if t >= hold:
            if cell == goal and t > goal_last:
                return _reconstruct(parent, key), float(t)
            if horizon is not None and t >= horizon:
                return _reconstruct(parent, key), float(t + int(dist[cell]))
        if t >= max_t:
            continue

        nt = t + 1
        succ = (cell,) if t < hold else (cell, *neighbors[cell])
        for nc in succ:
            if constraints.blocked(cell, nc, nt):
                continue
            nkey = (nc, nt)
            if nkey in closed:
                continue
            c = nconf + (cat.get(nkey, 0) if cat else 0)
            prev = g_conf.get(nkey)
            if prev is not None and prev <= c:
                continue
            g_conf[nkey] = c
            parent[nkey] = key
            # admissible: an agent still pinned at start cannot leave before `hold`
            nf = (hold if nt < hold else nt) + int(dist[nc])
            counter += 1
            heapq.heappush(open_heap, (nf, c, -nt, counter, nc, nt))
    return None


def _reconstruct(
    parent: Mapping[tuple[int, int], tuple[int, int] | None], key: tuple[int, int]
) -> Path:
    out: list[int] = []
    k: tuple[int, int] | None = key
    while k is not None:
        out.append(k[0])
        k = parent[k]
    out.reverse()
    return out
