"""Conflict resolution: a ranker decides who keeps priority in each conflict group; time-aware A* carries it out.
Every priority method (baselines, expert, ML) runs through the same `resolve`; only the ranker changes."""
import math
import random
import time

from .cbs import cbs
from .conflicts import find_conflicts, group_conflicts
from .planning import Reservations, soc, st_astar

# --- Rankers: rank(scn, paths, group, conflicts) -> robots of the group, highest priority first ---


def shortest_first(scn, paths, group, conflicts):
    """The proposal's baseline: the robot with the shorter current path keeps priority (ties: lower id)."""
    return sorted(group, key=lambda i: (len(paths[i]), i))


def longest_first(scn, paths, group, conflicts):
    return sorted(group, key=lambda i: (-len(paths[i]), i))


def random_rank(seed):
    rng = random.Random(seed)

    def rank(scn, paths, group, conflicts):
        order = sorted(group)
        rng.shuffle(order)
        return order
    return rank


def expert_outcomes(scn, paths, group):
    """The counterfactual expert. For each candidate winner w (at most 8, in shortest-first order): let w win,
    finish the whole instance with shortest-first, and record the final sum of costs (inf if that fails)."""
    sf = shortest_first(scn, paths, group, None)
    outcome = {}
    for w in sf[:8]:
        p1 = resolve_group(scn, paths, [w] + [r for r in sf if r != w])  # force the decision on this group
        if p1 is None:
            outcome[w] = math.inf
            continue
        final, stats = resolve(scn, shortest_first, init_paths=p1, group_cbs_s=0)
        outcome[w] = soc(final) if stats["success"] else math.inf
    return outcome


def expert_rank(scn, paths, group, conflicts):
    """Ranker: the candidate with the best outcome wins; the rest follow in shortest-first order."""
    outcome = expert_outcomes(scn, paths, group)
    w = min(outcome, key=outcome.get)  # ties go to the shortest-first choice
    return [w] + [r for r in shortest_first(scn, paths, group, conflicts) if r != w]


# --- Resolution ---


def resolve_group(scn, paths, order):
    """order[0] keeps its path; each next robot replans around everyone except itself and the robots ranked
    below it. Returns the updated {robot: path}, or None if some robot finds no path."""
    group = set(order)
    res = Reservations()
    for i, p in paths.items():
        if i not in group or i == order[0]:
            res.add_path(p)
    new = dict(paths)
    for r in order[1:]:
        p = st_astar(scn, scn.starts[r], scn.goals[r], res)
        if p is None:
            return None
        new[r] = p
        res.add_path(p)
    return new


def resolve(scn, rank, init_paths=None, max_iters=10, log=None, group_cbs_s=5, deadline=None):
    """Independent A*, then settle conflict groups (earliest first) with `rank` until no conflicts remain.
    Per group, if the ranking is infeasible: 1) the next robot in the ranking wins, 2) CBS on the group alone.
    `log` (a list) receives (paths snapshot, group, group conflicts) per decision; `deadline` is a time.time().
    Returns (paths, stats)."""
    start = time.perf_counter()
    stats = dict(success=False, timeout=False, group_cbs_used=0, n_groups=0, n_replans=0, rejected=0,
                 rank_time=0.0)
    paths = dict(init_paths) if init_paths else {
        i: st_astar(scn, s, g) for i, (s, g) in enumerate(zip(scn.starts, scn.goals))}
    conflicts = find_conflicts(paths)
    for _ in range(max_iters):
        if not conflicts:
            break
        for G in group_conflicts(conflicts):
            if deadline and time.time() > deadline:
                stats["timeout"] = True
                return _finish(paths, stats, start)
            cf_G = [c for c in conflicts if c.a in G]
            if log is not None:
                log.append((dict(paths), G, cf_G))
            t = time.perf_counter()
            order = rank(scn, paths, G, cf_G)
            stats["rank_time"] += time.perf_counter() - t
            stats["n_groups"] += 1
            new = None
            for k in range(len(order)):  # k = 0 is the ranking itself; k > 0 is fallback 1
                new = resolve_group(scn, paths, [order[k]] + order[:k] + order[k + 1:])
                if new is not None:
                    break
                stats["rejected"] += 1
            if new is None and group_cbs_s:  # fallback 2
                sol = cbs(scn, agents=G, fixed={i: p for i, p in paths.items() if i not in G}, limit=group_cbs_s)
                if sol is not None:
                    new = {**paths, **sol}
                    stats["group_cbs_used"] += 1
            if new is None:  # deadlock: still unsolved after both fallbacks
                return _finish(paths, stats, start)
            stats["n_replans"] += sum(new[i] != paths[i] for i in G)
            paths = new
        conflicts = find_conflicts(paths)
    stats["success"] = not conflicts
    return _finish(paths, stats, start)


def _finish(paths, stats, start):
    stats["plan_time"] = time.perf_counter() - start
    return paths, stats


def fixed_priority(scn):
    """Classic prioritized planning: robots plan in id order, each around all earlier robots' paths.
    It doesn't use the resolver, so there's no fallback: if a robot finds no path, the instance is unsolved."""
    start = time.perf_counter()
    res, paths = Reservations(), {}
    for i in range(scn.n):
        p = st_astar(scn, scn.starts[i], scn.goals[i], res)
        if p is None:
            break
        paths[i] = p
        res.add_path(p)
    return paths, {"success": len(paths) == scn.n, "plan_time": time.perf_counter() - start}
