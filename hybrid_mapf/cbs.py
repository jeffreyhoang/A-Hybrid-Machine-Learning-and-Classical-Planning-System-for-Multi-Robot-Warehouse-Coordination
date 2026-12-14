"""Conflict-Based Search: the optimal reference (all robots) and the one-group fallback (agents=G, others fixed)."""
import time
from heapq import heappop, heappush
from itertools import count

from .conflicts import find_conflicts
from .planning import Reservations, soc, st_astar


def cbs(scn, agents=None, fixed=None, limit=20.0):
    """Minimum sum-of-costs paths for `agents` (default: all robots) that avoid each other and the `fixed`
    paths {robot: path}. Returns {robot: path} for the agents, or None if none is found within `limit` s."""
    deadline = time.perf_counter() + limit
    agents = sorted(agents) if agents is not None else list(range(scn.n))
    base = Reservations()
    for p in (fixed or {}).values():
        base.add_path(p)

    def plan(i, constraints):  # replan robot i around the fixed robots and its own constraints
        res = base.copy()
        for kind, *args in constraints:
            if kind == "vertex":
                res.forbid_vertex(*args)
            else:
                res.forbid_move(*args)
        return st_astar(scn, scn.starts[i], scn.goals[i], res)

    paths = {i: plan(i, ()) for i in agents}
    if any(p is None for p in paths.values()):
        return None
    tie = count()
    cf = find_conflicts(paths)
    open_ = [(soc(paths), len(cf), next(tie), {}, paths, cf)]  # node: SoC, #conflicts, counter, constraints, paths
    while open_ and time.perf_counter() < deadline:
        _, _, _, cons, paths, cf = heappop(open_)
        if not cf:
            return paths
        c = cf[0]  # earliest conflict
        if c.kind == "vertex":
            branches = [(c.a, ("vertex", c.cell, c.t)), (c.b, ("vertex", c.cell, c.t))]
        else:  # a moves u -> v while b moves v -> u
            u, v = c.cell, paths[c.a][c.t + 1]
            branches = [(c.a, ("move", u, v, c.t)), (c.b, ("move", v, u, c.t))]
        for i, con in branches:
            child_cons = {**cons, i: cons.get(i, ()) + (con,)}
            p = plan(i, child_cons[i])
            if p is not None:
                child = {**paths, i: p}
                child_cf = find_conflicts(child)
                heappush(open_, (soc(child), len(child_cf), next(tie), child_cons, child, child_cf))
    return None
