"""End-to-end experiments: every method solves every instance of sets A-C -> results/runs.csv.
Run as: python -m scripts.run_experiments [--smoke]   (needs models/ from python -m scripts.train)

Each run is planned, validated, executed in POGEMA if valid, and appended to the CSV as soon as it finishes.
Runs already in the CSV are skipped, so a crash loses nothing; delete the file to start over.
--smoke: 2 seeds per configuration, written to data/runs_smoke.csv."""
import csv
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import torch

from hybrid_mapf.cbs import cbs
from hybrid_mapf.conflicts import find_conflicts, validate
from hybrid_mapf.planning import delay, soc, st_astar
from hybrid_mapf.resolver import (expert_rank, fixed_priority, longest_first, random_rank, resolve,
                                  shortest_first)
from hybrid_mapf.scenarios import get_grid, make_scenario
from hybrid_mapf.sim import execute_in_pogema

SETS = {  # set -> (layout, robot counts, seeds). All seeds >= 10000: never used in training.
    "A": ("train-18x44", [8, 12, 16, 20, 30, 40, 50], 20),   # seen layout
    "B": ("unseen-21x35", [8, 12, 16, 20, 30, 40, 50], 30),  # unseen layout (headline)
    "C": ("movingai", [25, 50, 100, 150], 10),               # unseen map (headline)
}
METHODS = ["CBS", "Expert", "Shortest-first", "Longest-first", "Random", "Fixed-PP", "Hybrid-RF", "Hybrid-MLP"]
BUDGET_S = 30  # Expert and CBS: same per-instance budget; a timeout counts as unsolved
COLUMNS = ["set", "layout", "n", "seed", "method", "success", "timeout", "valid", "group_cbs_used", "soc", "delay",
           "makespan", "avg_delivery", "avg_wait", "path_length", "throughput", "init_vertex", "init_edge",
           "n_groups", "n_replans", "rejected", "plan_time_s", "decision_ms", "pogema_mismatches", "finished"]
LEARNED = {}  # filled once per worker


def init_worker():
    torch.set_num_threads(1)
    from hybrid_mapf.models import load_rankers  # also sets the RF to n_jobs=1
    LEARNED.update(load_rankers())


def plan(method, scn):
    """Run one method -> (paths or None, stats). Every method except CBS and Fixed-PP goes through `resolve`."""
    if method == "CBS":
        start = time.perf_counter()
        paths = cbs(scn, limit=BUDGET_S)
        return paths, {"success": paths is not None, "timeout": paths is None,
                       "plan_time": time.perf_counter() - start}
    if method == "Fixed-PP":
        return fixed_priority(scn)
    rank = {"Shortest-first": shortest_first, "Longest-first": longest_first, "Random": random_rank(scn.seed),
            "Expert": expert_rank, **LEARNED}[method]
    paths, stats = resolve(scn, rank, deadline=time.time() + BUDGET_S if method == "Expert" else None)
    if method == "Expert" and stats["plan_time"] > BUDGET_S:  # the last decision ran past the budget
        stats["timeout"] = True
    return paths, stats


def run(task):
    set_name, layout, n, seed, method = task
    scn = make_scenario(get_grid(layout), n, seed, layout)
    init = find_conflicts({i: st_astar(scn, s, g) for i, (s, g) in enumerate(zip(scn.starts, scn.goals))})
    paths, stats = plan(method, scn)
    valid = bool(paths) and validate(scn, paths)[0]
    timeout = stats.get("timeout", False)
    n_groups = stats.get("n_groups")
    row = {"set": set_name, "layout": layout, "n": n, "seed": seed, "method": method,
           "success": bool(stats["success"]) and valid and not timeout, "timeout": timeout, "valid": valid,
           "group_cbs_used": stats.get("group_cbs_used"), "init_vertex": sum(c.kind == "vertex" for c in init),
           "init_edge": sum(c.kind == "edge" for c in init), "n_groups": n_groups,
           "n_replans": stats.get("n_replans"), "rejected": stats.get("rejected"),
           "plan_time_s": stats["plan_time"],
           "decision_ms": stats["rank_time"] / n_groups * 1000 if n_groups else None}
    if valid:  # only valid plans are executed
        cost, makespan = soc(paths), max(len(p) - 1 for p in paths.values())
        waits = sum(p[t] == p[t + 1] for p in paths.values() for t in range(len(p) - 1))
        executed = execute_in_pogema(scn, paths)
        row.update(soc=cost, delay=delay(scn, paths), makespan=makespan, avg_delivery=cost / n,
                   avg_wait=waits / n, path_length=(cost - waits) / n, throughput=n / makespan,
                   pogema_mismatches=executed["mismatches"], finished=executed["finished"])
    return row


if __name__ == "__main__":
    smoke = "--smoke" in sys.argv
    out = Path("data/runs_smoke.csv" if smoke else "results/runs.csv")
    done = set()
    if out.exists():
        with out.open() as f:
            done = {(r["set"], int(r["n"]), int(r["seed"]), r["method"]) for r in csv.DictReader(f)}
    tasks = [(s, layout, n, 10000 + k, m)
             for m in METHODS  # CBS and the expert first: the long runs start early
             for s, (layout, counts, seeds) in SETS.items()
             for n in sorted(counts, reverse=True)
             for k in range(2 if smoke else seeds)
             if (s, n, 10000 + k, m) not in done]
    print(f"{len(tasks)} runs to do ({len(done)} already in {out})", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with out.open("a", newline="") as f, Pool(7, initializer=init_worker) as pool:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if not done:
            writer.writeheader()
        for i, row in enumerate(pool.imap_unordered(run, tasks), 1):
            writer.writerow(row)
            f.flush()
            if i % 100 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)} runs, {time.perf_counter() - start:.0f}s", flush=True)
