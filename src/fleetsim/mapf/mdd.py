"""Multi-value decision diagrams (MDDs) used to classify CBS conflicts as cardinal.

An agent's MDD level t is the set of cells it can occupy at time t on *some*
cost-optimal path under its current constraints. A conflict at a level of width 1 is
unavoidable without increasing that agent's cost (Felner et al. 2018, "ICBS").
"""

from __future__ import annotations

from ..warehouse import Warehouse
from .common import Constraints


def build_mdd(
    wh: Warehouse,
    start: int,
    goal: int,
    cons: Constraints,
    cost: float,
    horizon: int | None,
    hold: int = 0,
) -> list[set[int]]:
    """Return MDD levels 0..T, where T = min(cost, horizon)."""
    c = int(round(cost))
    T = c if horizon is None else min(c, horizon)
    hold = min(hold, T)
    dist = wh.dist[:, goal]
    # terminal set at level T
    if c <= T:
        terminal = {goal}
    else:  # truncated at the horizon: cost = W + dist(cell)
        terminal = None
    fwd: list[set[int]] = [{start}]
    for t in range(T):
        nxt: set[int] = set()
        for u in fwd[t]:
            succ = (u,) if t < hold else (u, *wh.neighbors[u])
            for v in succ:
                if (t + 1) + dist[v] <= c and not cons.blocked(u, v, t + 1):
                    nxt.add(v)
        fwd.append(nxt)
    last = fwd[T] if terminal is None else fwd[T] & terminal
    if terminal is None:
        last = {v for v in last if T + dist[v] == c}
    levels: list[set[int]] = [set() for _ in range(T + 1)]
    levels[T] = last
    for t in range(T - 1, -1, -1):
        keep: set[int] = set()
        for u in fwd[t]:
            succ = (u,) if t < hold else (u, *wh.neighbors[u])
            for v in succ:
                if v in levels[t + 1] and not cons.blocked(u, v, t + 1):
                    keep.add(u)
                    break
        levels[t] = keep
    return levels
