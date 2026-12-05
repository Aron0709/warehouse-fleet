"""Offline BTPG-max: mark as many passing orders as possible *bidirectional*.

Round 1 switched passing orders online, one at a time, with a cycle test against the
current graph (``btpg``). That is greedy and myopic: a switch can only be made at the
moment a robot is blocked, and a pair that would be fine to switch later may already
have been "spent". The BTPG idea (Su, Veerapaneni & Li, AAAI 2024) and its maximal
variant BTPG-max is to decide *offline* which type-2 pairs may be executed in either
order, so that at run time the robot that arrives first simply goes first.

Condition for a set ``B`` of bidirectional pairs to be safe: **every** orientation of
the pairs in ``B`` gives an acyclic graph. Then whatever first-come-first-served
choices are made at run time, the graph stays acyclic and execution cannot deadlock;
safety (no shared cell, no swap) holds for any orientation because every pair of
visits of a cell stays ordered one way or the other.

The unit of reversal is a *group* of pairs (see :func:`group_pairs`): two robots
that share a run of aisle cells can only swap their order for the whole run.

We build ``B`` greedily. A candidate group is added if none of its reversed edges
``(j, l+1) -> (i, k)`` can close a cycle, i.e. if ``(i, k)`` is not reachable from
``(j, l+1)`` in the graph ``H`` that holds the fixed edges, *both* directions of every
group already in ``B``, and the reversed (not the planned) edges of the candidate.
Only cycles through the candidate's reversed edges are new (every cycle avoiding them
was already excluded when the earlier groups were added), so the test is sound.

It is conservative in one way: a path in ``H`` may use both directions of the same
bidirectional group, which no single orientation can. When the plain reachability
test finds a path we therefore run an exact search that uses at most one direction
per group; it has a node budget and rejects the candidate if the budget runs out, so
soundness never depends on the budget. Adding groups only adds edges to ``H``, so a
candidate rejected by the plain test stays rejected; up to the exact search's budget,
one pass yields a *maximal* set. Candidates are tried in order of plan-time gap
between the two visits: robots scheduled close together are the ones whose order
delays flip in practice.
"""

from __future__ import annotations

from collections.abc import Sequence

from .tpg import Node, Pair, TemporalPlanGraph


def group_pairs(g: TemporalPlanGraph) -> list[list[Pair]]:
    """Group the pairs that can only be reversed together.

    Two robots that follow each other along a 1-wide aisle (or traverse it in opposite
    directions one after the other) share a *run* of cells. Reversing the order at a
    single cell of the run always closes a cycle through the neighbouring cells, so
    the pairs of a run are reversed as one unit: the second robot traverses the whole
    shared run before the first one enters it. A group is a maximal set of pairs with
    the same (first robot, second robot) whose visit indices are adjacent (+-1) on both
    robots.
    """
    by_key: dict[tuple[Node, Node], Pair] = {(p.first, p.second): p for p in g.pairs}
    parent = {id(p): id(p) for p in g.pairs}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for p in g.pairs:
        (i, k), (j, ell) = p.first, p.second
        for dk, dl in ((1, 1), (1, -1)):
            q = by_key.get(((i, k + dk), (j, ell + dl)))
            if q is not None:
                parent[find(id(p))] = find(id(q))
    groups: dict[int, list[Pair]] = {}
    for p in g.pairs:
        groups.setdefault(find(id(p)), []).append(p)
    return list(groups.values())


def _eligible(g: TemporalPlanGraph, grp: Sequence[Pair]) -> bool:
    # the first robot must not start inside the run (it is already there) and the
    # second robot must leave every cell of the run again (none is its parking spot)
    return all(p.first[1] >= 1 and p.second[1] < g.n_actions(p.second[0])
               and p.first[1] < g.n_actions(p.first[0]) for p in grp)


class _Index:
    """Integer node ids and adjacency lists for fast reachability."""

    def __init__(self, g: TemporalPlanGraph) -> None:
        self.off: list[int] = []
        tot = 0
        for i in range(g.n):
            self.off.append(tot)
            tot += g.n_actions(i) + 1
        self.size = tot
        # adjacency: (target, group_id, direction); group_id = -1 for type-1 edges
        self.adj: list[list[tuple[int, int, int]]] = [[] for _ in range(tot)]
        for i in range(g.n):
            for k in range(g.n_actions(i)):
                self.adj[self.id((i, k))].append((self.id((i, k + 1)), -1, 0))

    def id(self, node: Node) -> int:
        return self.off[node[0]] + node[1]


def _rev_edge(idx: _Index, p: Pair) -> tuple[int, int]:
    """Reversed edge of a pair: second robot leaves the cell -> first robot arrives."""
    return idx.id((p.second[0], p.second[1] + 1)), idx.id(p.first)


def find_bidirectional(g: TemporalPlanGraph, budget: int = 4000,
                       max_groups: int | None = None,
                       grouped: bool = True) -> list[list[Pair]]:
    """Greedy maximal set of pair groups of ``g`` that can be made bidirectional.

    ``grouped=False`` treats every pair as its own group (the first version; kept for
    the comparison in ``scripts/round2_diagnostics.py``).
    ``g`` must be freshly built (no event done). Returns the chosen groups; the graph
    itself is not modified (pairs keep their planned orientation).
    """
    idx = _Index(g)
    groups = group_pairs(g) if grouped else [[p] for p in g.pairs]
    gid: dict[int, int] = {}
    for n, grp in enumerate(groups):
        for p in grp:
            gid[id(p)] = n
    for p in g.pairs:  # planned (forward) edges: leave(first) -> second, direction 0
        idx.adj[idx.id(p.leave)].append((idx.id(p.second), gid[id(p)], 0))

    def gap(grp: list[Pair]) -> int:
        return min(abs(g.times[p.second[0]][p.second[1]] - g.times[p.first[0]][p.first[1]])
                   for p in grp)

    cands = [(gap(grp), n) for n, grp in enumerate(groups) if _eligible(g, grp)]
    cands.sort()
    chosen: list[list[Pair]] = []
    for _, n in cands:
        if max_groups is not None and len(chosen) >= max_groups:
            break
        grp = groups[n]
        rev = [_rev_edge(idx, p) for p in grp]
        # tentatively add the reversed edges, then look for a cycle through any of them
        for a, b in rev:
            idx.adj[a].append((b, n, 1))
        bad = False
        for a, b in rev:
            if _reachable(idx, b, a, n) and _exact_path(idx, b, a, n, budget):
                bad = True
                break
        if bad:
            for a, _ in rev:
                idx.adj[a].pop()
            continue
        chosen.append(grp)
    return chosen


def _reachable(idx: _Index, src: int, dst: int, grp: int) -> bool:
    """Path src -> dst that does not use the forward edges of group ``grp``."""
    seen = bytearray(idx.size)
    seen[src] = 1
    stack = [src]
    while stack:
        u = stack.pop()
        if u == dst:
            return True
        for v, q, d in idx.adj[u]:
            if (q == grp and d == 0) or seen[v]:
                continue
            seen[v] = 1
            stack.append(v)
    return False


def _exact_path(idx: _Index, src: int, dst: int, grp: int, budget: int) -> bool:
    """Is there a simple path src -> dst using each group in one direction only (group
    ``grp`` reversed)? Returns True (= "a cycle may exist", reject) if the node budget
    runs out, so the budget never makes the test unsound.
    """
    used: dict[int, int] = {grp: 1}
    on_path = bytearray(idx.size)
    expanded = 0
    # iterative DFS: stack of (node, edge iterator position, group fixed on entry)
    stack: list[tuple[int, int, int]] = [(src, 0, -1)]
    on_path[src] = 1
    while stack:
        u, pos, fixed = stack[-1]
        if u == dst:
            return True
        edges = idx.adj[u]
        if pos == 0:
            expanded += 1
            if expanded > budget:
                return True
        advanced = False
        while pos < len(edges):
            v, q, d = edges[pos]
            pos += 1
            if on_path[v]:
                continue
            new_fix = -1
            if q >= 0:
                prev = used.get(q)
                if prev is not None and prev != d:
                    continue
                if prev is None:
                    used[q] = d
                    new_fix = q
            stack[-1] = (u, pos, fixed)
            stack.append((v, 0, new_fix))
            on_path[v] = 1
            advanced = True
            break
        if not advanced:
            stack.pop()
            on_path[u] = 0
            if fixed >= 0:
                del used[fixed]
    return False


def orientation_is_acyclic(g: TemporalPlanGraph) -> bool:
    """Debug/test helper: is the graph in its *current* orientation acyclic?"""
    indeg: dict[Node, int] = {}
    nodes = [(i, k) for i in range(g.n) for k in range(g.n_actions(i) + 1)]
    for u in nodes:
        indeg.setdefault(u, 0)
        for v in g.successors(u):
            indeg[v] = indeg.get(v, 0) + 1
    queue = [u for u in nodes if indeg[u] == 0]
    seen = 0
    while queue:
        u = queue.pop()
        seen += 1
        for v in g.successors(u):
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)
    return seen == len(nodes)


def group_open(grp: Sequence[Pair], done: Sequence[int]) -> bool:
    """Unresolved: neither robot has arrived at any of its visits of the run yet."""
    return all(done[p.first[0]] < p.first[1] and done[p.second[0]] < p.second[1]
               for p in grp)


def resolve_ready(g: TemporalPlanGraph, groups: Sequence[Sequence[Pair]],
                  done: Sequence[int], ready: Sequence[bool]) -> int:
    """First come, first served: orient every unresolved bidirectional group towards the
    robot that is ready to enter the shared run now, if the other robot is not.
    Returns the number of groups whose orientation changed.

    ``ready[r]``: robot r tries to make its next move this tick and its fixed
    dependencies are met.
    """
    flips = 0
    for grp in groups:
        if not group_open(grp, done):
            continue
        f, s = grp[0].first[0], grp[0].second[0]
        s_entry = min(p.second[1] for p in grp)
        f_entry = min(p.first[1] for p in grp)
        s_ready = ready[s] and done[s] + 1 == s_entry
        f_ready = ready[f] and done[f] + 1 == f_entry
        if s_ready and not f_ready:
            for p in grp:
                g.switch(p)
            flips += 1
    return flips
