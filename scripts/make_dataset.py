"""Expert-labelled dataset -> data/{train,val,test}.csv. Run as: python -m scripts.make_dataset

For each scenario: run shortest-first and log its conflict groups; for every group of 2-8 robots, ask the
expert how every possible winner would end, and write one row per robot: features + outcome + label."""
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from hybrid_mapf.features import FEATURES, group_features
from hybrid_mapf.resolver import expert_outcomes, resolve, shortest_first
from hybrid_mapf.scenarios import TRAIN_LAYOUTS, get_grid, make_scenario

RHOS = [0.03, 0.05, 0.07, 0.09, 0.11, 0.13]  # robots per free cell
SPLITS = {  # split -> (seeds, layouts). A scenario's seed decides its split, so no group is ever split.
    "train": (range(0, 1600), TRAIN_LAYOUTS),
    "val": (range(1600, 2000), TRAIN_LAYOUTS),
    "test-seen": (range(5000, 5300), TRAIN_LAYOUTS),
    "test-unseen": (range(6000, 6300), ["unseen-21x35"]),
}
MAX_SIZE = 8  # larger groups aren't labelled: the expert tries at most 8 winners


def build_scenario(split, seed):
    """The scenario a (split, seed) pair stands for. Layouts and densities cycle evenly over seeds."""
    layouts = SPLITS[split][1]
    layout = layouts[seed % len(layouts)]
    rho = RHOS[seed // len(layouts) % len(RHOS)]
    grid = get_grid(layout)
    return make_scenario(grid, round(rho * int((grid == 0).sum())), seed, layout)


def label_scenario(task):
    """One scenario -> (feature rows of its informative groups, number of groups the expert looked at)."""
    split, seed = task
    scn = build_scenario(split, seed)
    layout, n = scn.family, scn.n
    log = []
    resolve(scn, shortest_first, log=log)
    rows, asked = [], 0
    for k, (snap, G, cf) in enumerate(log):  # k < 1000: at most n/2 groups per pass, 10 passes
        if not 2 <= len(G) <= MAX_SIZE:
            continue
        asked += 1
        start = time.perf_counter()
        outcome = expert_outcomes(scn, snap, G)
        expert_ms = (time.perf_counter() - start) * 1000
        if len(set(outcome.values())) == 1:  # uninformative: every winner leads to the same final cost
            continue
        best = min(outcome.values())
        for robot, x in zip(sorted(G), group_features(scn, snap, G, cf)):
            rows.append({"split": split, "seed": seed, "layout": layout, "n": n, "group_id": seed * 1000 + k,
                         "robot": robot, **dict(zip(FEATURES, x)), "outcome": outcome[robot],
                         "label": int(outcome[robot] == best), "expert_ms": expert_ms})
    return rows, asked


def report(df, asked, seconds):
    groups = df.groupby("group_id")
    sizes = groups.size()
    print(f"done in {seconds:.0f}s")
    print(f"groups {len(sizes)}, rows {len(df)}, positive rate {df.label.mean():.2f}")
    print(f"groups per split: {df.groupby('split').group_id.nunique().to_dict()}")
    print(f"group-size histogram: {sizes.value_counts().sort_index().to_dict()}")
    print(f"informative share: {len(sizes) / asked:.0%} of {asked} groups the expert looked at")
    print(f"expert ms per decision: {groups.expert_ms.first().mean():.1f}")
    val = df[df.split == "val"]
    sf = val.sort_values(["group_id", "path_len", "robot"]).groupby("group_id").head(1)
    lf = val.assign(neg=-val.path_len).sort_values(["group_id", "neg", "robot"]).groupby("group_id").head(1)
    rand = val.groupby("group_id").label.mean().mean()  # expected agreement of a uniformly random pick
    print(f"bar to beat (agreement with the expert on val): shortest-first {sf.label.mean():.2f} · "
          f"longest-first {lf.label.mean():.2f} · random {rand:.2f}")


if __name__ == "__main__":
    tasks = [(split, seed) for split, (seeds, _) in SPLITS.items() for seed in seeds]
    start = time.perf_counter()
    rows, asked = [], 0
    with Pool(7) as pool:
        for r, a in pool.imap_unordered(label_scenario, tasks, chunksize=8):
            rows += r
            asked += a
    df = pd.DataFrame(rows).sort_values(["group_id", "robot"])
    Path("data").mkdir(exist_ok=True)
    df[df.split == "train"].to_csv("data/train.csv", index=False)
    df[df.split == "val"].to_csv("data/val.csv", index=False)
    df[df.split.str.startswith("test")].to_csv("data/test.csv", index=False)
    report(df, asked, time.perf_counter() - start)
