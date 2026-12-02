"""Conflict-Based Search (Sharon et al., 2015) with vertex and edge (swap) conflicts.

High level: best-first search over a constraint tree ordered by sum-of-costs, ties
broken by number of conflicts. Low level: space-time A* with a conflict-avoidance
table. Supports a rolling horizon (conflicts only resolved for t <= W), which is how
it is used inside the lifelong warehouse simulation (RHCR, Li et al. 2021).
"""

from __future__ import annotations

import bisect
import heapq
import time
from collections.abc import Sequence
from dataclasses import dataclass

from ..warehouse import Warehouse
from .astar import space_time_astar
from .common import (
    Conflict,
    Constraints,
    Path,
    PlanResult,
    count_conflicts,
    first_conflict,
    iter_conflicts,
)
from .mdd import build_mdd


@dataclass
class _Node:
    constraints: list[Constraints]
    paths: list[Path]
    costs: list[float]
    n_conflicts: int

    @property
    def cost(self) -> float:
        return sum(self.costs)


def _cat(paths: Sequence[Path], skip: int, horizon: int | None) -> dict[tuple[int, int], int]:
    t_end = max(len(p) for p in paths) - 1
    if horizon is not None:
        t_end = min(t_end, horizon)
    cat: dict[tuple[int, int], int] = {}
    for j, p in enumerate(paths):
        if j == skip:
            continue
        for t in range(t_end + 1):
            k = (p[t] if t < len(p) else p[-1], t)
            cat[k] = cat.get(k, 0) + 1
    return cat


def _split(c: Conflict) -> list[tuple[int, str, tuple[int, ...]]]:
    if c.kind == "vertex":
        return [(c.a1, "v", (c.u, c.t)), (c.a2, "v", (c.u, c.t))]
    # a1 moved u->v and a2 moved v->u, both arriving at t
    return [(c.a1, "e", (c.u, c.v, c.t)), (c.a2, "e", (c.v, c.u, c.t))]


def _is_cardinal_for(levels: list[set[int]], c: Conflict, first: bool) -> bool:
    T = len(levels) - 1
    if c.kind == "vertex":
        if c.t > T:  # agent already parked at its goal: any constraint delays it
            return True
        return levels[c.t] == {c.u}
    u, v = (c.u, c.v) if first else (c.v, c.u)
    if c.t > T:
        return False
    return levels[c.t - 1] == {u} and levels[c.t] == {v}


def cbs(
    wh: Warehouse,
    starts: Sequence[int],
    goals: Sequence[int],
    holds: Sequence[int] | None = None,
    horizon: int | None = None,
    time_limit: float = 1.0,
    max_nodes: int = 100_000,
    suboptimality: float = 1.0,
    bypass: bool = True,
    prioritize_conflicts: bool = True,
    max_classified: int = 40,
) -> PlanResult:
    """Solve MAPF with CBS.

    ``time_limit`` and the reported runtime are process CPU seconds, so results do not
    depend on how busy the machine is.

    Args:
        suboptimality: w >= 1. With w == 1 this is optimal CBS (sum of costs). With
            w > 1 the high level expands, among nodes whose cost is within w x the
            lower bound, the one with the fewest conflicts (focal search). The
            returned solution cost is then at most w x optimal.
        bypass: adopt a child's path in the parent when it has equal cost and fewer
            conflicts instead of splitting (Boyarski et al. 2015).
        prioritize_conflicts: split cardinal conflicts first, then semi-cardinal,
            classified with MDDs (ICBS, Boyarski et al. 2015).
    """
    t0 = time.process_time()
    n = len(starts)
    holds = list(holds) if holds is not None else [0] * n
    root_cons = [Constraints() for _ in range(n)]
    paths: list[Path] = []
    costs: list[float] = []
    for i in range(n):
        cat = _cat(paths, -1, horizon) if paths else None
        res = space_time_astar(wh, starts[i], goals[i], root_cons[i], horizon, holds[i], cat)
        if res is None:
            return PlanResult(None, 0.0, 0, time.process_time() - t0, "cbs")
        paths.append(res[0])
        costs.append(res[1])
    root = _Node(root_cons, paths, costs, count_conflicts(paths, horizon))
    mdd_cache: dict[tuple[int, int], list[set[int]]] = {}

    def mdd(node: _Node, a: int) -> list[set[int]]:
        key = (a, id(node.constraints[a]))
        lv = mdd_cache.get(key)
        if lv is None:
            lv = build_mdd(wh, starts[a], goals[a], node.constraints[a], node.costs[a],
                           horizon, holds[a])
            mdd_cache[key] = lv
        return lv

    def choose(node: _Node) -> Conflict | None:
        if not prioritize_conflicts:
            return first_conflict(node.paths, horizon)
        best: Conflict | None = None
        best_rank = 3
        for k, c in enumerate(iter_conflicts(node.paths, horizon)):
            if k >= max_classified:
                break
            r = 2 - _is_cardinal_for(mdd(node, c.a1), c, True) - _is_cardinal_for(
                mdd(node, c.a2), c, False)
            if r < best_rank:
                best, best_rank = c, r
                if r == 0:
                    break
        return best

    # OPEN ordered by cost (sorted list for focal bookkeeping); FOCAL heap by conflicts.
    tie = 0
    open_sorted: list[tuple[float, int]] = []  # (cost, id)
    nodes: dict[int, _Node] = {}
    focal: list[tuple[int, float, int]] = []  # (n_conflicts, cost, id)
    closed: set[int] = set()
    focal_bound = -1.0

    def push(node: _Node) -> None:
        nonlocal tie
        tie += 1
        nodes[tie] = node
        bisect.insort(open_sorted, (node.cost, tie))
        if node.cost <= focal_bound + 1e-9:
            heapq.heappush(focal, (node.n_conflicts, node.cost, tie))

    push(root)
    expanded = 0
    lo = 0  # index of first non-closed entry in open_sorted
    while True:
        if time.process_time() - t0 > time_limit or expanded >= max_nodes:
            break
        while lo < len(open_sorted) and open_sorted[lo][1] in closed:
            lo += 1
        if lo >= len(open_sorted):
            break
        lb = open_sorted[lo][0]
        new_bound = lb * suboptimality
        if new_bound > focal_bound + 1e-9:
            # add nodes now within the bound to FOCAL
            j = bisect.bisect_right(open_sorted, (focal_bound + 1e-9, 1 << 62), lo)
            k = bisect.bisect_right(open_sorted, (new_bound + 1e-9, 1 << 62), lo)
            for cost_j, id_j in open_sorted[j:k]:
                if id_j not in closed:
                    heapq.heappush(focal, (nodes[id_j].n_conflicts, cost_j, id_j))
            focal_bound = new_bound
        while focal and focal[0][2] in closed:
            heapq.heappop(focal)
        if not focal:
            break
        _, _, nid = heapq.heappop(focal)
        node = nodes[nid]
        closed.add(nid)
        conflict = choose(node)
        if conflict is None:
            return PlanResult(node.paths, node.cost, expanded, time.process_time() - t0, "cbs")
        expanded += 1
        children: list[_Node] = []
        adopted = False
        for agent, kind, data in _split(conflict):
            cons = node.constraints[agent].copy()
            if kind == "v":
                cons.vertex.add((data[0], data[1]))
            else:
                cons.edge.add((data[0], data[1], data[2]))
            cat = _cat(node.paths, agent, horizon)
            res = space_time_astar(wh, starts[agent], goals[agent], cons, horizon,
                                   holds[agent], cat)
            if res is None:
                continue
            new_paths = list(node.paths)
            new_paths[agent] = res[0]
            new_costs = list(node.costs)
            new_costs[agent] = res[1]
            n_conf = count_conflicts(new_paths, horizon)
            if bypass and res[1] <= node.costs[agent] and n_conf < node.n_conflicts:
                # bypass: same cost, fewer conflicts, still satisfies the parent's
                # constraints -> replace the parent instead of branching
                bypassed = _Node(node.constraints, new_paths, new_costs, n_conf)
                push(bypassed)
                adopted = True
                break
            new_cons = list(node.constraints)
            new_cons[agent] = cons
            children.append(_Node(new_cons, new_paths, new_costs, n_conf))
        if not adopted:
            for child in children:
                push(child)
    return PlanResult(None, 0.0, expanded, time.process_time() - t0, "cbs")
