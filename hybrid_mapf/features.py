"""Per-robot features of a conflict group: what the ML ranker sees when it decides who keeps priority."""
from heapq import heappop, heappush

import numpy as np

BASE = ["path_len", "shortest", "delay", "first_t", "after", "n_conf", "n_vertex", "n_edge", "detour",
        "cell_degree", "congestion", "nearby", "carrying", "group_size"]
RELATIVE = ["path_len", "after", "detour", "first_t", "n_conf", "congestion"]  # also given as value - group mean
FEATURES = BASE + [f + "_rel" for f in RELATIVE] + ["path_len_rank"]

DETOUR_CAP = 60


def group_features(scn, paths, group, conflicts):
    """Feature matrix for one conflict group: a row per robot in sorted(group), columns in FEATURES order.
    `conflicts` are the group's conflicts; a robot's conflict cell and t0 come from its earliest one."""
    robots = sorted(group)
    rows = []
    for i in robots:
        mine = [c for c in conflicts if i in (c.a, c.b)]
        first = min(mine, key=lambda c: c.t)
        cell, t0 = first.cell, first.t
        p, start, goal = paths[i], scn.starts[i], scn.goals[i]
        path_len = len(p) - 1
        shortest = scn.dist(goal).item(start)
        n_vertex = sum(c.kind == "vertex" for c in mine)
        detour = 0 if cell in (start, goal) else _detour(scn, start, goal, cell)
        others = [q for j, q in paths.items() if j != i]
        congestion = sum(any(manhattan(q[t], cell) <= 2 for t in range(max(0, t0 - 2), min(t0 + 3, len(q))))
                         for q in others)
        nearby = sum(t0 < len(q) and manhattan(q[t0], p[t0]) <= 3 for q in others)
        rows.append([path_len, shortest, path_len - shortest, t0, path_len - t0, len(mine), n_vertex,
                     len(mine) - n_vertex, detour, _free_neighbours(scn.grid, cell), congestion, nearby,
                     float(scn.carrying[i]), len(robots)])
    X = np.array(rows, dtype=float)
    rel = X[:, [BASE.index(f) for f in RELATIVE]]
    pl = X[:, [0]]  # path_len as a column
    rank = ((pl > pl.T).sum(1) + 0.5 * ((pl == pl.T).sum(1) - 1)) / max(len(robots) - 1, 1)
    return np.hstack([X, rel - rel.mean(0), rank[:, None]])


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _free_neighbours(grid, cell):
    H, W = grid.shape
    r, c = cell
    return sum(0 <= nr < H and 0 <= nc < W and not grid[nr, nc]
               for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)))


def _detour(scn, start, goal, blocked):
    """Extra steps start -> goal if `blocked` were a shelf, capped at DETOUR_CAP. A* guided by the true
    distance map, so it only explores around the blocked cell."""
    h = scn.dist(goal)
    H, W = h.shape
    shortest = h.item(start)
    best = {start: 0}
    open_ = [(shortest, 0, start)]  # (f, -g, cell)
    while open_:
        f, neg_g, cell = heappop(open_)
        g = -neg_g
        if f > shortest + DETOUR_CAP:
            break
        if cell == goal:
            return g - shortest
        if g > best[cell]:
            continue
        r, c = cell
        for n in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if n != blocked and 0 <= n[0] < H and 0 <= n[1] < W and h.item(n) >= 0 and g + 1 < best.get(n, g + 2):
                best[n] = g + 1
                heappush(open_, (g + 1 + h.item(n), -(g + 1), n))
    return DETOUR_CAP
