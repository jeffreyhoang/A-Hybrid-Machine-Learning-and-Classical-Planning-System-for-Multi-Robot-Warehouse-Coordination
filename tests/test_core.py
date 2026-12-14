import time

import numpy as np
import pytest

from hybrid_mapf.cbs import cbs
from hybrid_mapf.conflicts import find_conflicts, group_conflicts, validate
from hybrid_mapf.features import FEATURES, group_features
from hybrid_mapf.models import MLRanker
from hybrid_mapf.planning import Reservations, soc, st_astar
from hybrid_mapf.resolver import (expert_outcomes, expert_rank, fixed_priority, longest_first, random_rank,
                                  resolve, shortest_first)
from hybrid_mapf.scenarios import LAYOUTS, Scenario, get_grid, make_scenario
from hybrid_mapf.sim import execute_in_pogema


def grid_scn(rows, starts=(), goals=()):
    """Scenario on a hand-drawn grid ('#' = obstacle)."""
    grid = np.array([[ch == "#" for ch in row] for row in rows], dtype=np.int8)
    return Scenario(grid, list(starts), list(goals), [False] * len(starts), "test", 0, len(starts))

# Largest robot count each layout is used with (dataset rho 0.13, or experiment sets A-C).
MAX_ROBOTS = {"train-15x28": 36, "train-18x44": 61, "train-21x34": 55, "unseen-21x35": 57, "movingai": 150}


def test_layout_sizes():
    assert {name: get_grid(name).shape for name in LAYOUTS} == {
        "train-15x28": (15, 28), "train-18x44": (18, 44), "train-21x34": (21, 34), "unseen-21x35": (21, 35)}
    grid = get_grid("movingai")
    assert grid.shape == (63, 161) and (grid == 0).sum() == 5699


@pytest.mark.parametrize("name", MAX_ROBOTS)
def test_scenario_deterministic_at_max_robots(name):
    grid, n = get_grid(name), MAX_ROBOTS[name]
    a, b, c = (make_scenario(grid, n, seed, name) for seed in (7, 7, 8))
    assert (a.starts, a.goals, a.carrying) == (b.starts, b.goals, b.carrying)
    assert a.starts != c.starts
    assert sum(a.carrying) == n // 2
    assert all(type(v) is int for cell in a.starts + a.goals for v in cell)


def test_pogema_passes_through_finished_goal():
    # A steps onto its goal and leaves; B follows right behind A, then drives through A's goal.
    scn = Scenario(np.zeros((1, 5), dtype=np.int8), [(0, 1), (0, 0)], [(0, 2), (0, 4)], [True, False], "test", 0, 2)
    paths = {0: [(0, 1), (0, 2)], 1: [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4)]}
    assert execute_in_pogema(scn, paths) == {"mismatches": 0, "finished": 2}


# --- T2: planning core ---

def test_independent_astar_matches_bfs():
    scn = make_scenario(get_grid("train-18x44"), 30, 0, "train-18x44")
    for s, g in zip(scn.starts, scn.goals):
        p = st_astar(scn, s, g)
        assert p[0] == s and p[-1] == g and len(p) - 1 == scn.dist(g)[s]


def test_time_aware_astar_avoids_reserved_vertex_and_edge():
    scn = grid_scn(["...", "...", "..."])
    for other in ([(0, 1), (1, 1), (2, 1)],   # crosses (1, 1) at t=1: wait or detour
                  [(1, 1), (1, 0), (0, 0)]):  # comes straight at us: the direct move is a swap
        res = Reservations()
        res.add_path(other)
        p = st_astar(scn, (1, 0), (1, 2), res)
        assert p[-1] == (1, 2) and len(p) > 3 and find_conflicts({0: p, 1: other}) == []


def test_late_cbs_constraint_can_be_waited_out():
    scn = grid_scn(["....."])
    res = Reservations()
    res.forbid_vertex((0, 3), 3)
    res.forbid_vertex((0, 3), 4)
    p = st_astar(scn, (0, 0), (0, 4), res)
    assert len(p) == 7 and p.index((0, 3)) == 5


def test_find_conflicts_kinds():
    kinds = lambda a, b: [c.kind for c in find_conflicts({0: a, 1: b})]
    row = lambda *cols: [(0, c) for c in cols]
    assert kinds(row(0, 1, 2, 3), row(3, 2, 1, 0)) == ["edge"]    # odd gap: head-on swap
    assert kinds(row(0, 1, 2), row(2, 1, 0)) == ["vertex"]         # even gap: meet in a cell
    assert kinds(row(1, 2, 3), row(0, 1, 2)) == []                 # following
    assert kinds(row(1, 2), row(0, 1, 2, 3)) == []                 # through a finished robot's goal


def test_validate_rejects_bad_paths():
    scn = grid_scn(["...", "...", ".#."], starts=[(0, 0)], goals=[(0, 2)])
    assert validate(scn, {0: [(0, 0), (0, 1), (0, 2)]}) == (True, [])
    for bad in ([(1, 0), (1, 1), (1, 2), (0, 2)],                          # wrong start
                [(0, 0), (1, 1), (0, 2)],                                  # diagonal move
                [(0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (1, 2), (0, 2)]):  # through the obstacle
        assert not validate(scn, {0: bad})[0]


def test_sealed_corridor_fails_fast():
    # Another robot holds the corridor for 300 steps, then drives to our dead end: we can't get out.
    scn = grid_scn(["....."])
    res = Reservations()
    res.add_path([(0, 3)] * 300 + [(0, 2), (0, 1), (0, 0)])
    start = time.perf_counter()
    assert st_astar(scn, (0, 0), (0, 4), res) is None
    assert time.perf_counter() - start < 0.5


# --- T3: resolver, baselines, expert, CBS ---

def test_successful_plans_are_valid():
    grid, solved = get_grid("train-18x44"), 0
    for seed in range(20):
        scn = make_scenario(grid, 20, seed, "train-18x44")
        runs = [resolve(scn, rank) for rank in (shortest_first, longest_first, random_rank(seed))]
        for paths, stats in runs + [fixed_priority(scn)]:
            if stats["success"]:
                solved += 1
                assert validate(scn, paths) == (True, [])
    assert solved >= 70  # of 80 runs


def test_cbs_is_never_beaten():
    grid = get_grid("train-18x44")
    for seed in range(5):
        scn = make_scenario(grid, 8, seed, "train-18x44")
        best = cbs(scn, limit=20)
        assert best is not None and validate(scn, best)[0]
        runs = [resolve(scn, rank) for rank in (shortest_first, longest_first, random_rank(0), expert_rank)]
        for paths, stats in runs + [fixed_priority(scn)]:
            assert not stats["success"] or soc(best) <= soc(paths)


def test_expert_choice_is_no_worse_than_shortest_first():
    log, strictly_better = [], 0
    for seed in range(3):
        scn = make_scenario(get_grid("train-18x44"), 30, seed, "train-18x44")
        log.clear()
        resolve(scn, shortest_first, log=log)
        for snap, G, cf in log[:5]:
            outcome = expert_outcomes(scn, snap, G)
            sf_pick = shortest_first(scn, snap, G, cf)[0]
            # shortest-first's own pick can be infeasible (inf); the expert must still find a workable winner
            assert outcome[expert_rank(scn, snap, G, cf)[0]] == min(outcome.values()) <= outcome[sf_pick]
            assert min(outcome.values()) < float("inf")
            strictly_better += min(outcome.values()) < outcome[sf_pick]
    assert strictly_better > 0  # the expert actually finds better decisions


# --- T4: features ---

def test_group_features_on_head_on_meeting():
    # Two robots meet head-on at (0, 2) on the top row; going around the shelf costs 4 extra steps.
    scn = grid_scn([".....", ".###.", "....."], starts=[(0, 0), (0, 4)], goals=[(0, 4), (0, 0)])
    paths = {0: [(0, c) for c in range(5)], 1: [(0, c) for c in range(4, -1, -1)]}
    X = group_features(scn, paths, {0, 1}, find_conflicts(paths))
    f = dict(zip(FEATURES, X[0]))
    assert X.shape == (2, len(FEATURES)) and (f["first_t"], f["n_vertex"], f["n_edge"]) == (2, 1, 0)
    assert (f["detour"], f["cell_degree"], f["congestion"], f["nearby"]) == (4, 2, 1, 1)
    assert f["path_len_rel"] == 0 and f["path_len_rank"] == 0.5


# --- T5: learned ranker ---

def test_ml_ranker_puts_model_pick_first_then_shortest_first():
    scn = make_scenario(get_grid("train-18x44"), 30, 0, "train-18x44")
    paths = {i: st_astar(scn, s, g) for i, (s, g) in enumerate(zip(scn.starts, scn.goals))}
    cf = find_conflicts(paths)
    G = max(group_conflicts(cf), key=len)
    cf_G = [c for c in cf if c.a in G]
    order = MLRanker(lambda X: X[:, FEATURES.index("path_len")])(scn, paths, G, cf_G)  # stub: longest path wins
    sf = shortest_first(scn, paths, G, cf_G)
    assert order[0] == longest_first(scn, paths, G, cf_G)[0] and order[1:] == [r for r in sf if r != order[0]]
