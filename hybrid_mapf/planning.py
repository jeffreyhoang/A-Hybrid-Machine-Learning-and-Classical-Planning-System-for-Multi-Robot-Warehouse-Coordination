"""Reservations (cells other robots hold over time) and time-aware A*, the single-robot planner every method uses."""
from dataclasses import dataclass, field
from heapq import heappop, heappush
from itertools import count


@dataclass
class Reservations:
    vertex: set = field(default_factory=set)  # (cell, t): someone is in `cell` at time t
    edge: set = field(default_factory=set)    # (from, to, t): someone moves from -> to during t -> t+1
    horizon: int = 0                          # nothing is reserved at t >= horizon

    def add_path(self, p):
        """Reserve a robot's path. Nothing is reserved after its last cell: it has left the grid."""
        self.vertex.update((cell, t) for t, cell in enumerate(p))
        self.edge.update((p[t], p[t + 1], t) for t in range(len(p) - 1) if p[t] != p[t + 1])
        self.horizon = max(self.horizon, len(p))

    def copy(self):
        return Reservations(set(self.vertex), set(self.edge), self.horizon)

    def forbid_vertex(self, cell, t):
        """CBS constraint: the planned robot may not be in `cell` at time t."""
        self.vertex.add((cell, t))
        self.horizon = max(self.horizon, t + 1)

    def forbid_move(self, a, b, t):
        """CBS constraint: the planned robot may not move a -> b during t -> t+1.
        Stored reversed, so st_astar's swap check catches it."""
        self.edge.add((b, a, t))
        self.horizon = max(self.horizon, t + 1)


def st_astar(scn, start, goal, res=None):
    """Shortest path start -> goal that avoids `res`, as a list of cells (path[t] = cell at time t).
    With res=None this is plain independent A*. Returns None if no path exists."""
    if res is None:
        res = Reservations()
    h = scn.dist(goal)  # -1 = obstacle or cut off from the goal
    H, W = h.shape
    T = res.horizon + 1  # from T on the map is static, so (cell, t) and (cell, T) are equivalent
    vertex, edge = res.vertex, res.edge
    # Heap entry (f, -t, -k, cell): ties go to larger t, then to the newest entry (LIFO).
    # LIFO keeps robots in their own aisle and reproduces the calibration conflict numbers.
    tie = count()
    open_ = [(h.item(start), 0, 0, start)]
    parent = {}  # (cell, t) -> cell at t-1
    closed = set()
    while open_:
        _, neg_t, _, cell = heappop(open_)
        t = -neg_t
        key = (cell, min(t, T))
        if key in closed:
            continue
        closed.add(key)
        if cell == goal:
            path = [cell]
            while t > 0:
                cell = parent[(cell, t)]
                t -= 1
                path.append(cell)
            return path[::-1]
        r, c = cell
        for n in (cell, (r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if n == cell and t >= T:  # waiting can't help once the map is static
                continue
            nr, nc = n
            if not (0 <= nr < H and 0 <= nc < W):
                continue
            hn = h.item(nr, nc)
            if hn < 0 or (n, t + 1) in vertex or (n, cell, t) in edge:
                continue
            if (n, min(t + 1, T)) in closed:
                continue
            parent.setdefault((n, t + 1), cell)  # every way into (n, t+1) costs t+1, so any parent works
            heappush(open_, (t + 1 + hn, -(t + 1), -next(tie), n))
    return None


def soc(paths):
    """Sum of costs: total timesteps until every robot has arrived (robot cost = len(path) - 1)."""
    return sum(len(p) - 1 for p in paths.values())


def delay(scn, paths):
    """Waiting + detour steps: sum of costs minus the sum of shortest-path lengths."""
    return soc(paths) - sum(int(scn.dist(g)[s]) for s, g in zip(scn.starts, scn.goals))
