"""Grid warehouse model: shelves, aisles, pick stations and charging spots.

Cells are addressed by an integer id ``y * width + x``. Robots move on the
4-connected grid of free cells (aisles, stations, chargers); shelf and wall
cells are static obstacles. Robots pick from the aisle cell next to a shelf
(person-to-goods / Locus-style rather than Kiva-style lifting).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

FREE = "."
SHELF = "#"
WALL = "X"
STATION = "S"
CHARGER = "C"

UNREACHABLE = 10_000


@dataclass
class Warehouse:
    """Static warehouse map with precomputed all-pairs shortest-path distances."""

    rows: list[str]
    width: int = field(init=False)
    height: int = field(init=False)
    passable: np.ndarray = field(init=False, repr=False)
    neighbors: list[tuple[int, ...]] = field(init=False, repr=False)
    stations: list[int] = field(init=False)
    chargers: list[int] = field(init=False)
    shelves: list[int] = field(init=False)
    pick_cells: list[int] = field(init=False)
    dist: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.height = len(self.rows)
        self.width = len(self.rows[0])
        if any(len(r) != self.width for r in self.rows):
            raise ValueError("all rows must have equal width")
        n = self.width * self.height
        self.passable = np.zeros(n, dtype=bool)
        self.stations, self.chargers, self.shelves = [], [], []
        for y, row in enumerate(self.rows):
            for x, ch in enumerate(row):
                c = self.cell(x, y)
                if ch in (FREE, STATION, CHARGER):
                    self.passable[c] = True
                if ch == STATION:
                    self.stations.append(c)
                elif ch == CHARGER:
                    self.chargers.append(c)
                elif ch == SHELF:
                    self.shelves.append(c)
        self.neighbors = [self._neighbors(c) for c in range(n)]
        # pick cells: free aisle cells (not stations/chargers) touching a shelf
        special = set(self.stations) | set(self.chargers)
        picks: set[int] = set()
        for s in self.shelves:
            x, y = self.xy(s)
            for nx, ny in ((x, y - 1), (x, y + 1)):
                if 0 <= ny < self.height:
                    nc = self.cell(nx, ny)
                    if self.passable[nc] and nc not in special:
                        picks.add(nc)
        self.pick_cells = sorted(picks)
        self.dist = self._all_pairs()

    # ------------------------------------------------------------------ geometry
    def cell(self, x: int, y: int) -> int:
        return y * self.width + x

    def xy(self, c: int) -> tuple[int, int]:
        return c % self.width, c // self.width

    @property
    def n_cells(self) -> int:
        return self.width * self.height

    @property
    def free_cells(self) -> list[int]:
        return [int(c) for c in np.flatnonzero(self.passable)]

    def _neighbors(self, c: int) -> tuple[int, ...]:
        if not self.passable[c]:
            return ()
        x, y = self.xy(c)
        out = []
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if 0 <= nx < self.width and 0 <= ny < self.height:
                nc = self.cell(nx, ny)
                if self.passable[nc]:
                    out.append(nc)
        return tuple(out)

    def _all_pairs(self) -> np.ndarray:
        n = self.n_cells
        rows, cols = [], []
        for c in range(n):
            for nc in self.neighbors[c]:
                rows.append(c)
                cols.append(nc)
        graph = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
        d = shortest_path(graph, method="D", unweighted=True, directed=False)
        d[np.isinf(d)] = UNREACHABLE
        return d.astype(np.int32)

    def render_ascii(self, robots: dict[int, str] | None = None) -> str:
        grid = [list(r) for r in self.rows]
        for c, ch in (robots or {}).items():
            x, y = self.xy(c)
            grid[y][x] = ch
        return "\n".join("".join(r) for r in grid)


def make_warehouse(
    block_cols: int = 4,
    block_width: int = 6,
    shelf_rows: int = 4,
    n_chargers: int = 20,
) -> Warehouse:
    """Procedurally build a classic aisle warehouse.

    Layout (left to right): a column of pick stations (dead-end bays), a two-lane
    highway, then ``block_cols`` x ``shelf_rows`` blocks of 2-deep shelves separated
    by one-cell aisles. Charging bays line the bottom wall.
    """
    width = 3 + block_cols * (block_width + 1)
    height = 1 + 3 * shelf_rows + 2
    grid = [[FREE] * width for _ in range(height)]
    aisle_rows = {0} | {3 * (r + 1) for r in range(shelf_rows)} | {height - 2}
    for y in range(height):
        # column 0: stations on horizontal aisle rows, walls elsewhere
        grid[y][0] = STATION if (y in aisle_rows and y != height - 2) else WALL
    for r in range(shelf_rows):
        for dy in (1, 2):
            y = 3 * r + dy
            for b in range(block_cols):
                x0 = 3 + b * (block_width + 1)
                for x in range(x0, x0 + block_width):
                    grid[y][x] = SHELF
    # bottom wall row with charger bays centred
    y = height - 1
    start = max(1, (width - n_chargers) // 2)
    for x in range(width):
        grid[y][x] = CHARGER if start <= x < start + n_chargers else WALL
    if sum(row.count(CHARGER) for row in grid) < n_chargers:
        raise ValueError("warehouse too narrow for requested number of chargers")
    return Warehouse(["".join(r) for r in grid])
