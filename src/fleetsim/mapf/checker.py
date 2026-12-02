"""Independent collision checker.

Deliberately shares no code with the planners: it works on raw (x, y) coordinates
reconstructed from the warehouse rows, so a bug in the planners' conflict detection
cannot hide itself here.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np


@dataclass
class CollisionReport:
    vertex: list[tuple[int, int, int, int]] = field(default_factory=list)  # (t, i, j, cell)
    swap: list[tuple[int, int, int]] = field(default_factory=list)  # (t, i, j)
    invalid_moves: list[tuple[int, int]] = field(default_factory=list)  # (t, i)
    obstacle_hits: list[tuple[int, int]] = field(default_factory=list)  # (t, i)

    @property
    def n_collisions(self) -> int:
        return len(self.vertex) + len(self.swap)

    @property
    def ok(self) -> bool:
        return self.n_collisions == 0 and not self.invalid_moves and not self.obstacle_hits


def check_paths(rows: Sequence[str], trajectories: Sequence[Sequence[int]] | np.ndarray,
                ) -> CollisionReport:
    """Check trajectories for collisions.

    Args:
        rows: the warehouse map as strings ('#' shelf and 'X' wall are obstacles).
        trajectories: either a list of per-robot paths (cell ids, padded by waiting at
            the last cell) or an array of shape (T, n_robots).
    """
    width = len(rows[0])
    blocked = np.array([[ch in "#X" for ch in r] for r in rows], dtype=bool)
    if isinstance(trajectories, np.ndarray):
        traj = trajectories.astype(np.int64)
    else:
        T = max(len(p) for p in trajectories)
        traj = np.array([[p[min(t, len(p) - 1)] for p in trajectories] for t in range(T)],
                        dtype=np.int64)
    rep = CollisionReport()
    if traj.size == 0:
        return rep
    xs, ys = traj % width, traj // width
    T, n = traj.shape
    for t in range(T):
        for i in range(n):
            if blocked[ys[t, i], xs[t, i]]:
                rep.obstacle_hits.append((t, i))
        # vertex: any two robots on the same cell
        order = np.argsort(traj[t], kind="stable")
        s = traj[t][order]
        for k in np.flatnonzero(s[1:] == s[:-1]):
            rep.vertex.append((t, int(order[k]), int(order[k + 1]), int(s[k])))
        if t == 0:
            continue
        step = np.abs(xs[t] - xs[t - 1]) + np.abs(ys[t] - ys[t - 1])
        rep.invalid_moves.extend((t, int(k)) for k in np.flatnonzero(step > 1))
        # swap: i goes a->b while j goes b->a
        for i in range(n):
            a, b = traj[t - 1, i], traj[t, i]
            if a == b:
                continue
            for j in range(i + 1, n):
                if traj[t - 1, j] == b and traj[t, j] == a:
                    rep.swap.append((t, i, j))
    return rep
