"""Conflict detection, conflict groups, and the safety validator every plan must pass."""
from typing import NamedTuple


class Conflict(NamedTuple):
    kind: str   # "vertex": a and b are both in `cell` at t
                # "edge": a moves cell -> paths[a][t+1] while b moves the other way, during t -> t+1
    a: int      # lower robot id
    b: int
    t: int
    cell: tuple


def find_conflicts(paths):
    """All vertex and edge conflicts in {robot: path}, in time order. A robot exists only for t < len(path)."""
    conflicts = []
    for t in range(max(len(p) for p in paths.values())):
        at, moves = {}, {}
        for i, p in paths.items():
            if t < len(p):
                at.setdefault(p[t], []).append(i)
                if t + 1 < len(p) and p[t] != p[t + 1]:
                    moves[(p[t], p[t + 1])] = i
        for cell, robots in at.items():
            robots.sort()
            conflicts += [Conflict("vertex", a, b, t, cell)
                          for k, a in enumerate(robots) for b in robots[k + 1:]]
        for (u, v), i in moves.items():
            j = moves.get((v, u))
            if j is not None and i < j:
                conflicts.append(Conflict("edge", i, j, t, u))
    return conflicts


def group_conflicts(conflicts):
    """Robots linked by conflicts (union-find), as sets, ordered by each group's earliest conflict."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for c in conflicts:
        parent[find(c.a)] = find(c.b)
    groups = {}  # root -> robots, inserted in order of first conflict
    for c in sorted(conflicts, key=lambda c: c.t):
        groups.setdefault(find(c.a), set()).update((c.a, c.b))
    return list(groups.values())


def validate(scn, paths):
    """(ok, reasons): every robot has a legal path from start to goal and no two robots collide."""
    H, W = scn.grid.shape
    reasons = []
    for i in range(scn.n):
        p = paths.get(i)
        if not p:
            reasons.append(f"robot {i}: no path")
            continue
        if p[0] != scn.starts[i]:
            reasons.append(f"robot {i}: starts at {p[0]}, not {scn.starts[i]}")
        if p[-1] != scn.goals[i]:
            reasons.append(f"robot {i}: ends at {p[-1]}, not {scn.goals[i]}")
        if scn.goals[i] in p[:-1]:  # it would leave the grid there (on_target="finish")
            reasons.append(f"robot {i}: reaches its goal before the end of its path")
        if len(p) < 2:
            reasons.append(f"robot {i}: path has fewer than 2 cells")
        for t, (r, c) in enumerate(p):
            if not (0 <= r < H and 0 <= c < W) or scn.grid[r, c]:
                reasons.append(f"robot {i}: blocked or off-grid cell {(r, c)} at t={t}")
                break
        for t in range(len(p) - 1):
            if abs(p[t + 1][0] - p[t][0]) + abs(p[t + 1][1] - p[t][1]) > 1:
                reasons.append(f"robot {i}: illegal step {p[t]} -> {p[t + 1]} at t={t}")
                break
    present = {i: p for i, p in paths.items() if p}
    reasons += [f"{c.kind} conflict: robots {c.a} and {c.b} at t={c.t}, cell {c.cell}"
                for c in (find_conflicts(present) if present else [])]
    return not reasons, reasons
