"""Shared MAPF data structures: paths, constraints, conflicts."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

Path = list[int]
"""A path is the robot's cell at t = 0, 1, 2, ...; after the end it waits at path[-1]."""


def pos_at(path: Sequence[int], t: int) -> int:
    return path[t] if t < len(path) else path[-1]


@dataclass
class Constraints:
    """Space-time constraints for one agent (CBS) or a reservation table (prioritized).

    vertex: (cell, t) the agent may not occupy.
    edge:   (u, v, t) the agent may not traverse u -> v arriving at time t.
    permanent: cell -> t0, the cell is blocked for every t >= t0 (an agent parked
               at its goal forever; used for full-horizon prioritized planning).
    """

    vertex: set[tuple[int, int]] = field(default_factory=set)
    edge: set[tuple[int, int, int]] = field(default_factory=set)
    permanent: dict[int, int] = field(default_factory=dict)

    def copy(self) -> Constraints:
        return Constraints(set(self.vertex), set(self.edge), dict(self.permanent))

    def max_time(self) -> int:
        m = 0
        for _, t in self.vertex:
            m = max(m, t)
        for _, _, t in self.edge:
            m = max(m, t)
        for t in self.permanent.values():
            m = max(m, t)
        return m

    def last_vertex_block(self, cell: int) -> float:
        """Latest time ``cell`` is blocked (inf if permanently), -1 if never."""
        if cell in self.permanent:
            return float("inf")
        last = -1
        for c, t in self.vertex:
            if c == cell and t > last:
                last = t
        return last

    def blocked(self, u: int, v: int, t: int) -> bool:
        """Is moving u -> v (or waiting if u == v) arriving at time t forbidden?"""
        if (v, t) in self.vertex:
            return True
        p = self.permanent.get(v)
        if p is not None and t >= p:
            return True
        return u != v and (u, v, t) in self.edge


@dataclass(frozen=True)
class Conflict:
    a1: int
    a2: int
    t: int
    kind: str  # "vertex" | "edge"
    u: int  # vertex: the cell; edge: a1's from-cell
    v: int  # vertex: same as u; edge: a1's to-cell


def iter_conflicts(paths: Sequence[Sequence[int]], horizon: int | None = None):  # type: ignore[no-untyped-def]
    """Yield all vertex and edge (swap) conflicts in time order up to ``horizon``."""
    if not paths:
        return
    t_end = max(len(p) for p in paths) - 1
    if horizon is not None:
        t_end = min(t_end, horizon)
    n = len(paths)
    for t in range(t_end + 1):
        occ: dict[int, int] = {}
        for i in range(n):
            c = pos_at(paths[i], t)
            j = occ.get(c)
            if j is not None:
                yield Conflict(j, i, t, "vertex", c, c)
            else:
                occ[c] = i
        if t == 0:
            continue
        moves: dict[tuple[int, int], int] = {}
        for i in range(n):
            u, v = pos_at(paths[i], t - 1), pos_at(paths[i], t)
            if u != v:
                j = moves.get((v, u))
                if j is not None:
                    yield Conflict(j, i, t, "edge", v, u)
                moves[(u, v)] = i


def first_conflict(paths: Sequence[Sequence[int]], horizon: int | None = None) -> Conflict | None:
    return next(iter_conflicts(paths, horizon), None)


def count_conflicts(paths: Sequence[Sequence[int]], horizon: int | None = None) -> int:
    return sum(1 for _ in iter_conflicts(paths, horizon))


@dataclass
class PlanResult:
    paths: list[Path] | None
    cost: float = 0.0
    expanded: int = 0  # high-level nodes (CBS) or restarts (prioritized)
    runtime_s: float = 0.0
    method: str = ""

    @property
    def ok(self) -> bool:
        return self.paths is not None
