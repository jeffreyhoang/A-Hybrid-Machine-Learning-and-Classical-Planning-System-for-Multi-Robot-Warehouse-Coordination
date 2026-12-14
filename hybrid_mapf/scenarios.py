"""Warehouse maps, delivery tasks, and the Scenario object every planner works on."""
import random
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

MOVINGAI_MAP = Path(__file__).resolve().parent.parent / "maps" / "warehouse-10-20-10-2-1.map"

# Layout name -> make_warehouse(n_rows, n_cols, shelf_len, cross). "movingai" loads MOVINGAI_MAP.
LAYOUTS = {
    "train-15x28": (4, 3, 6),
    "train-18x44": (5, 4, 8),
    "train-21x34": (6, 3, 8),
    "unseen-21x35": (6, 5, 5, 1),  # narrow cross-aisles
}
TRAIN_LAYOUTS = ["train-15x28", "train-18x44", "train-21x34"]


def make_warehouse(n_rows, n_cols, shelf_len, cross=2):
    """Grid with 1 = shelf: stations + corridor on the left, 1-wide aisles, `cross`-wide cross-aisles."""
    grid = np.zeros((3 * n_rows + 3, 6 + n_cols * shelf_len + (n_cols - 1) * cross), dtype=np.int8)
    for r in range(n_rows):
        for c in range(n_cols):
            left = 3 + c * (shelf_len + cross)
            grid[2 + 3 * r: 4 + 3 * r, left: left + shelf_len] = 1
    return grid


def load_movingai(path=MOVINGAI_MAP):
    """Moving AI .map file -> grid. '.' and 'G' are free; everything else is an obstacle."""
    rows = Path(path).read_text().splitlines()[4:]
    return np.array([[0 if ch in ".G" else 1 for ch in row] for row in rows], dtype=np.int8)


def get_grid(name):
    return load_movingai() if name == "movingai" else make_warehouse(*LAYOUTS[name])


def bfs(grid, src):
    """Steps from `src` to every cell; -1 for obstacles and unreachable cells."""
    H, W = grid.shape
    blocked = grid.tolist()
    dist = [[-1] * W for _ in range(H)]
    dist[src[0]][src[1]] = 0
    queue = deque([src])
    while queue:
        r, c = queue.popleft()
        d = dist[r][c] + 1
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if 0 <= nr < H and 0 <= nc < W and not blocked[nr][nc] and dist[nr][nc] < 0:
                dist[nr][nc] = d
                queue.append((nr, nc))
    return np.array(dist, dtype=np.int32)


def zones(grid):
    """(stations, dock, pickups) as lists of (row, col). Generic, so it also works on Moving AI maps."""
    H, W = grid.shape
    free = [(r, c) for r in range(H) for c in range(W) if grid[r, c] == 0]
    c0 = min(c for _, c in free)

    def beside_shelf(r, c):  # touches an obstacle that isn't part of the outer frame
        return any(0 < r + dr < H - 1 and 0 < c + dc < W - 1 and grid[r + dr, c + dc]
                   for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)))

    stations = [(r, c) for r, c in free if c <= c0 + 1]
    dock = [(r, c) for r, c in free if c0 + 2 <= c <= c0 + 5]
    pickups = [(r, c) for r, c in free if c > c0 + 5 and beside_shelf(r, c)]
    return stations, dock, pickups


@dataclass(eq=False)
class Scenario:
    grid: np.ndarray
    starts: list    # robot i starts at starts[i] = (row, col)
    goals: list
    carrying: list  # True = outbound (carrying a package to a station)
    family: str     # layout name
    seed: int
    n: int
    _dist: dict = field(default_factory=dict, repr=False)

    def dist(self, goal):
        """BFS distance from every cell to `goal`, cached on this scenario."""
        if goal not in self._dist:
            self._dist[goal] = bfs(self.grid, goal)
        return self._dist[goal]


def make_scenario(grid, n, seed, family):
    """n robots in head-on traffic: half outbound (pickup -> station), half inbound (dock -> pickup)."""
    assert n >= 2
    rng = random.Random(seed)
    stations, dock, pickups = zones(grid)
    scn = Scenario(grid, [], [], [], family, seed, n)
    n_out = n // 2
    n_in = n - n_out

    out_starts = rng.sample(pickups, n_out)
    taken = set(out_starts)
    flows = [(out_starts, rng.sample(stations, n_out), True),
             (rng.sample(dock, n_in), rng.sample([p for p in pickups if p not in taken], n_in), False)]

    robots = []
    for starts, tasks, carrying in flows:
        cost = np.array([[scn.dist(g)[s] for g in tasks] for s in starts], dtype=np.int64)
        cost[cost < 0] = 10**6  # unreachable; caught by the assert below
        rows, cols = linear_sum_assignment(cost)
        robots += [(starts[i], tasks[j], carrying) for i, j in zip(rows, cols)]
    rng.shuffle(robots)  # robot ids shouldn't encode the flow (ties and Fixed-PP use id order)

    scn.starts, scn.goals, scn.carrying = (list(x) for x in zip(*robots))
    assert len(set(scn.starts)) == n and len(set(scn.goals)) == n, "starts and goals must be distinct"
    assert all(s != g for s, g in zip(scn.starts, scn.goals)), "start == goal breaks POGEMA execution"
    assert all(scn.dist(g)[s] > 0 for s, g in zip(scn.starts, scn.goals)), "unreachable goal"
    return scn
