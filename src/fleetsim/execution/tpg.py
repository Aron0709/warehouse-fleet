"""Temporal Plan Graph / Action Dependency Graph (Hönig et al. 2016, 2019).

A MAPF plan is a set of time-indexed paths. Executing it "by the clock" assumes every
robot is exactly on schedule. The TPG drops the clock and keeps only the *ordering*
information that makes the plan collision-free:

* each robot's path is compressed to the sequence of distinct cells it visits
  (waits disappear); node ``(i, k)`` is the event "robot ``i`` has arrived at its
  k-th cell", node ``(i, 0)`` is done at the start;
* **type-1 edges** ``(i, k) -> (i, k+1)``: a robot does its moves in order;
* **type-2 edges**: if robot ``i`` visits cell ``v`` before robot ``j`` does in the
  plan, then ``j`` may only arrive at ``v`` after ``i`` has *left* it, i.e. the edge
  ``(i, k+1) -> (j, l)`` where ``(i, k)`` and ``(j, l)`` are the two visits of ``v``.

A robot executes its next move only once every incoming edge is satisfied. Because
every pair of visits to a cell is ordered and the graph is acyclic, no two robots
are ever in the same cell, whatever the delays.

We store type-2 edges *pairwise* (one per pair of visits of the same cell by
different robots, not just between consecutive visits). That costs a little memory
but makes every pair individually switchable, which the bidirectional variant needs:
reversing the pair keeps the visits of each cell totally ordered.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

Node = tuple[int, int]  # (robot, k): robot has arrived at its k-th compressed cell


def compress(path: Sequence[int]) -> tuple[list[int], list[int]]:
    """Distinct consecutive cells of a timed path and the plan time of arrival at each."""
    cells = [int(path[0])]
    times = [0]
    for t in range(1, len(path)):
        if path[t] != path[t - 1]:
            cells.append(int(path[t]))
            times.append(t)
    return cells, times


@dataclass
class Pair:
    """Ordering between two visits of the same cell: ``first`` leaves before ``second`` arrives."""

    cell: int
    first: Node
    second: Node
    switched: bool = False

    @property
    def leave(self) -> Node:
        """The event that must happen first: ``first``'s robot reaching its next cell."""
        return self.first[0], self.first[1] + 1


class TemporalPlanGraph:
    """TPG of a joint plan; supports dependency queries and safe pair switching."""

    def __init__(self, paths: Sequence[Sequence[int]]) -> None:
        self.n = len(paths)
        self.cells: list[list[int]] = []
        self.times: list[list[int]] = []
        for path in paths:
            cs, ts = compress(path)
            self.cells.append(cs)
            self.times.append(ts)
        # gate[node]: pairs whose `second` is node (must be satisfied before node happens)
        # out[node]:  pairs whose `leave` is node (node enables their `second`)
        self.gate: dict[Node, list[Pair]] = {}
        self.out: dict[Node, list[Pair]] = {}
        self.pairs: list[Pair] = []
        visits: dict[int, list[tuple[int, int, int]]] = {}  # cell -> (t_arrive, robot, k)
        for i in range(self.n):
            for k, (c, t) in enumerate(zip(self.cells[i], self.times[i], strict=True)):
                visits.setdefault(c, []).append((t, i, k))
        for cell, vs in visits.items():
            vs.sort()
            for a in range(len(vs)):
                _, i, k = vs[a]
                for b in range(a + 1, len(vs)):
                    _, j, ell = vs[b]
                    if i == j:
                        continue  # same robot: ordered by type-1 edges already
                    if k == len(self.cells[i]) - 1:
                        raise ValueError(
                            f"robot {j} visits cell {cell} after robot {i} parked there")
                    self._add(Pair(cell, (i, k), (j, ell)))

    # ------------------------------------------------------------------ structure
    def _add(self, p: Pair) -> None:
        self.pairs.append(p)
        self.gate.setdefault(p.second, []).append(p)
        self.out.setdefault(p.leave, []).append(p)

    def n_actions(self, i: int) -> int:
        """Number of moves of robot i (its final node index)."""
        return len(self.cells[i]) - 1

    def successors(self, node: Node) -> list[Node]:
        i, k = node
        nxt = [(i, k + 1)] if k < self.n_actions(i) else []
        nxt.extend(p.second for p in self.out.get(node, ()))
        return nxt

    def reaches(self, src: Node, dst: Node, done: Sequence[int]) -> bool:
        """Is there a path src -> ... -> dst through not-yet-done events?"""
        stack = [src]
        seen = {src}
        while stack:
            u = stack.pop()
            if u == dst:
                return True
            for v in self.successors(u):
                if v not in seen and v[1] > done[v[0]]:
                    seen.add(v)
                    stack.append(v)
        return False

    # ------------------------------------------------------------------ switching
    def can_switch(self, p: Pair, done: Sequence[int]) -> bool:
        """Can ``p.second`` go through ``p.cell`` before ``p.first`` instead of after?

        Requires that ``first``'s robot has not arrived there yet, that ``second``'s
        robot will leave the cell again (it is not its parking spot), and that the
        reversed edge does not close a cycle (a cycle would be a deadlock).
        """
        (i, k), (j, ell) = p.first, p.second
        if done[i] >= k or ell >= self.n_actions(j):
            return False
        new_leave = (j, ell + 1)
        # temporarily remove the old edge so it is not used by the reachability test
        self.out[p.leave].remove(p)
        try:
            cyc = self.reaches(p.first, new_leave, done)
        finally:
            self.out[p.leave].append(p)
        return not cyc

    def switch(self, p: Pair) -> None:
        self.gate[p.second].remove(p)
        self.out[p.leave].remove(p)
        p.first, p.second = p.second, p.first
        p.switched = not p.switched
        self.gate.setdefault(p.second, []).append(p)
        self.out.setdefault(p.leave, []).append(p)
