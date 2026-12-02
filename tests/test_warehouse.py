from fleetsim.warehouse import UNREACHABLE, make_warehouse


def test_layout_counts_and_connectivity():
    wh = make_warehouse()
    assert len(wh.chargers) == 20
    assert len(wh.stations) == 5
    assert wh.pick_cells and all(wh.passable[c] for c in wh.pick_cells)
    free = wh.free_cells
    # every free cell reaches every other free cell
    sub = wh.dist[free][:, free]
    assert (sub < UNREACHABLE).all()
    # distances are symmetric and equal Manhattan for an open row
    a, b = wh.cell(1, 0), wh.cell(10, 0)
    assert wh.dist[a, b] == 9 == wh.dist[b, a]


def test_neighbors_exclude_obstacles():
    wh = make_warehouse()
    for c in wh.free_cells:
        for nb in wh.neighbors[c]:
            assert wh.passable[nb]
            (x1, y1), (x2, y2) = wh.xy(c), wh.xy(nb)
            assert abs(x1 - x2) + abs(y1 - y2) == 1
