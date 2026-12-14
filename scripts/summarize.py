"""results/runs.csv -> results/summary.md. Run as: python -m scripts.summarize [runs.csv] [summary.md]

Delay is only compared on instances that all compared methods solved. Gap closed is computed on mean delays
per (set, robot count): (shortest-first - method) / (shortest-first - reference)."""
import sys

import numpy as np
import pandas as pd
from scipy import stats

from scripts.run_experiments import METHODS

SF, CBS, EXPERT = "Shortest-first", "CBS", "Expert"
ORDER = [SF, "Longest-first", "Random", "Fixed-PP", "Hybrid-RF", "Hybrid-MLP", EXPERT, CBS]
assert sorted(ORDER) == sorted(METHODS)


def solved(g, method):
    return set(g[(g.method == method) & g.success].seed)


def common(g):
    """Seeds every method except CBS solved (CBS times out at higher counts, which would empty the set)."""
    return set.intersection(*(solved(g, m) for m in ORDER if m != CBS))


def mean_of(g, method, seeds, col="delay"):
    return g[(g.method == method) & g.seed.isin(seeds)][col].mean() if seeds else np.nan


def gap(g, method, ref):
    """Share of the shortest-first -> reference delay gap the method closes, on instances all three solved."""
    seeds = solved(g, method) & solved(g, ref) & solved(g, SF)
    sf, m, r = (mean_of(g, x, seeds) for x in (SF, method, ref))
    return (sf - m) / (sf - r) if seeds and sf > r else np.nan


def ci95(x):
    return stats.t.ppf(0.975, len(x) - 1) * x.std() / np.sqrt(len(x)) if len(x) > 1 else np.nan


def per_config(df):
    main, full = [], []
    for (s, n), g in df.groupby(["set", "n"]):
        seeds = common(g)
        t = g.groupby("method").plan_time_s.median()
        for m in ORDER:
            r = g[g.method == m]
            d = r[r.seed.isin(seeds)]
            key = {"set": s, "n": n, "method": m}
            main.append({**key, "success": r.success.mean(), "delay": d.delay.mean() if seeds else np.nan,
                         "gap vs CBS": gap(g, m, CBS), "gap vs expert": gap(g, m, EXPERT),
                         "median time (s)": t[m], "speed-up vs CBS": t[CBS] / t[m],
                         "speed-up vs expert": t[EXPERT] / t[m], "common": len(seeds)})
            full.append({**key, "success": r.success.mean(), "deadlock": (~r.success & ~r.timeout).mean(),
                         "group-CBS": (r.group_cbs_used > 0).mean() if r.group_cbs_used.notna().any() else np.nan,
                         "delay": d.delay.mean() if seeds else np.nan, "delay ±95%": ci95(d.delay),
                         "makespan": d.makespan.mean(), "avg delivery": d.avg_delivery.mean(),
                         "avg wait": d.avg_wait.mean(), "throughput": d.throughput.mean(),
                         "replans": r.n_replans.mean(), "rejected": r.rejected.mean(),
                         "median time (s)": t[m], "mismatches": int(r.pogema_mismatches.fillna(0).sum())})
    return pd.DataFrame(main), pd.DataFrame(full)


def wilcoxon_table(df):
    rows = []
    for s, g in df.groupby("set"):
        ok = g[g.success]
        sf = ok[ok.method == SF][["n", "seed", "delay"]]
        for m in ("Hybrid-RF", "Hybrid-MLP"):
            pair = ok[ok.method == m][["n", "seed", "delay"]].merge(sf, on=["n", "seed"], suffixes=("", "_sf"))
            diff = pair.delay - pair.delay_sf
            p = stats.wilcoxon(pair.delay, pair.delay_sf).pvalue if (diff != 0).any() else 1.0
            rows.append({"set": s, "method": m, "pairs": len(pair), "mean delay": pair.delay.mean(),
                         "mean delay SF": pair.delay_sf.mean(), "better / tied / worse":
                         f"{(diff < 0).sum()} / {(diff == 0).sum()} / {(diff > 0).sum()}", "p-value": p})
    return pd.DataFrame(rows)


def fmt(df):
    """Numbers -> short strings for markdown ('—' for missing)."""
    out = df.copy()
    for col in out.columns:
        if col in ("success", "deadlock", "group-CBS"):
            out[col] = out[col].map(lambda v: "—" if pd.isna(v) else f"{v:.2f}")
        elif col.startswith("gap"):
            out[col] = out[col].map(lambda v: "—" if pd.isna(v) else f"{v:.0%}")
        elif col.startswith("speed-up"):
            out[col] = out[col].map(lambda v: "—" if pd.isna(v) else f"{v:.1f}×")
        elif col in ("median time (s)", "p-value", "throughput"):
            out[col] = out[col].map(lambda v: "—" if pd.isna(v) else f"{v:.3g}")
        elif out[col].dtype.kind == "f":
            out[col] = out[col].map(lambda v: "—" if pd.isna(v) else f"{v:.1f}")
    return out.to_markdown(index=False, disable_numparse=True)


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else "results/runs.csv"
    dst = sys.argv[2] if len(sys.argv) > 2 else "results/summary.md"
    df = pd.read_csv(src)
    main, full = per_config(df)
    executed = df[df.valid]
    lines = [
        "# Experiment summary", "",
        f"{len(df)} runs ({', '.join(f'set {s}: {k}' for s, k in df.groupby('set').size().items())}). "
        f"POGEMA mismatches: **{int(df.pogema_mismatches.fillna(0).sum())}** (must be 0). "
        f"Plans reported solved but invalid: **{int((df.success & ~df.valid).sum())}** (must be 0). "
        f"Executed plans: {len(executed)}, all validated first.", "",
        "Delay = waiting + detour steps (sum of costs − Σ shortest paths), compared on the instances every method "
        "except CBS solved (`common`). Gap closed = share of the shortest-first → reference delay gap a method "
        "closes, on instances it, shortest-first and the reference all solved. Times are medians over all runs; "
        "CBS and expert timeouts count as 30 s, so speed-ups against them are lower bounds.", "",
        "## Main results: unseen layout (B) and unseen map (C)", ""]
    for s in ("B", "C"):
        lines += [f"### Set {s}", "", fmt(main[main.set == s].drop(columns="set")), ""]
    lines += ["## Learned vs shortest-first: paired Wilcoxon test on delay", "", fmt(wilcoxon_table(df)), "",
              "## Full metrics (all sets)", "",
              "Deadlock = unsolved after both fallbacks (timeouts excluded). Delay, makespan, delivery, wait and "
              "throughput are on the common instances.", ""]
    for s in ("A", "B", "C"):
        lines += [f"### Set {s}", "", fmt(full[full.set == s].drop(columns="set")), ""]
    open(dst, "w").write("\n".join(lines))
    print(f"wrote {dst}")
