"""Every number the paper reports, computed from the logs -> results/paper_stats.md and paper/tables/*.tex.
Run as: python -m scripts.paper_stats
Needs results/runs.csv, results/ml_metrics.csv, results/feature_ablation.csv and data/*.csv. The paper's tables are
\\input from paper/tables/, so they are never typed by hand. Conflict-group sizes of the experiment instances are
computed once (independent A* + conflict grouping) and cached in results/group_sizes.csv."""
from pathlib import Path

import numpy as np
import pandas as pd

from hybrid_mapf.conflicts import find_conflicts, group_conflicts
from hybrid_mapf.planning import st_astar
from hybrid_mapf.scenarios import get_grid, make_scenario
from scripts.run_experiments import SETS
from scripts.summarize import CBS, EXPERT, ORDER, SF, common, per_config, solved, wilcoxon_table

TABLES = Path("paper/tables")
NAME = {"Shortest-first": "Shortest-first", "Longest-first": "Longest-first", "Random": "Random",
        "Fixed-PP": "Fixed-PP", "Hybrid-RF": "Hybrid-RF (ours)", "Hybrid-MLP": "Hybrid-MLP (ours)",
        "Expert": "Expert (teacher)", "CBS": "CBS (optimal)"}
CHEAP = ["Shortest-first", "Longest-first", "Random", "Fixed-PP", "Hybrid-RF", "Hybrid-MLP"]
MAX_LABELLED = 8  # the dataset only labels conflict groups of 2-8 robots


def group_sizes():
    """Sizes of the conflict groups of every experiment instance. Every ranker resolves exactly these groups:
    the resolver clears all conflicts in one pass (checked in runs.csv: n_groups never differs by method)."""
    path = Path("results/group_sizes.csv")
    if path.exists():
        return pd.read_csv(path)
    rows = []
    for s, (layout, counts, seeds) in SETS.items():
        grid = get_grid(layout)
        for n in counts:
            for seed in range(10000, 10000 + seeds):
                scn = make_scenario(grid, n, seed, layout)
                paths = {i: st_astar(scn, a, b) for i, (a, b) in enumerate(zip(scn.starts, scn.goals))}
                rows += [{"set": s, "n": n, "seed": seed, "size": len(G)}
                         for G in group_conflicts(find_conflicts(paths))]
    out = pd.DataFrame(rows)
    out.to_csv(path, index=False)
    return out


def tex_num(v, fmt="{:.1f}", missing="--"):
    return missing if pd.isna(v) else fmt.format(v)


def write(name, text):
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / name).write_text(text)
    print("wrote", TABLES / name)


def table_sets():
    lines = []
    for s, (layout, counts, seeds) in SETS.items():
        grid = get_grid(layout)
        name = {"A": "Training layout", "B": "Held-out layout", "C": "Held-out Moving AI map"}[s]
        lines.append(f"{s} & {name} & ${grid.shape[0]}\\times{grid.shape[1]}$ & {int((grid == 0).sum()):,} & "
                     f"{min(counts)}--{max(counts)} ({len(counts)}) & {seeds} \\\\")
    write("sets.tex", "\n".join(lines) + "\n")


def table_imitation(ml):
    order = [("shortest_first", "Shortest-first"), ("longest_first", "Longest-first"), ("random", "Random"),
             ("RF", "RF (ours)"), ("MLP", "MLP (ours)")]
    lines = []
    for key, label in order:
        r = {s: ml[(ml.split == s) & (ml.ranker == key)].iloc[0] for s in ("test-seen", "test-unseen")}
        cells = []
        for s in ("test-seen", "test-unseen"):
            cells += [f"{100 * r[s].agreement:.1f}", f"{r[s].regret:.2f}", f"{100 * r[s].infeasible:.1f}"]
        ms = r["test-unseen"].ms_per_decision
        cells.append(f"{ms:.3f}" if ms < 0.01 else f"{ms:.2f}")
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    exp_ms = ml[ml.split == "test-unseen"].expert_ms_per_decision.iloc[0]
    lines.append("\\midrule")
    lines.append(f"Expert (teacher) & \\multicolumn{{6}}{{c}}{{provides the labels}} & {exp_ms:.1f} \\\\")
    write("imitation.tex", "\n".join(lines) + "\n")


def table_main(runs, main):
    """Success (all methods) and mean delay on the common instances (all methods except CBS)."""
    cols = [("B", n) for n in SETS["B"][1]] + [("C", n) for n in SETS["C"][1]]
    lines = [r"\multicolumn{12}{l}{\emph{(a) Success rate (\%): solved, validated and executed in POGEMA}} \\"]
    for m in ORDER:
        cells = [f"{100 * runs[(runs.set == s) & (runs.n == n) & (runs.method == m)].success.mean():.0f}"
                 for s, n in cols]
        lines.append(f"{NAME[m]} & " + " & ".join(cells) + " \\\\")
    lines += [r"\midrule", r"\multicolumn{12}{l}{\emph{(b) Mean delay (steps) on the instances every method except "
              r"CBS solved; lower is better}} \\"]
    best = {}
    for s, n in cols:
        g = main[(main.set == s) & (main.n == n)].set_index("method")
        best[(s, n)] = g.loc[[m for m in CHEAP], "delay"].min()
    for m in ORDER:
        if m == CBS:
            continue
        cells = []
        for s, n in cols:
            v = main[(main.set == s) & (main.n == n) & (main.method == m)].delay.iloc[0]
            t = tex_num(v)
            cells.append(f"\\textbf{{{t}}}" if m in CHEAP and t == tex_num(best[(s, n)]) else t)  # ties as printed
        lines.append(f"{NAME[m]} & " + " & ".join(cells) + " \\\\")
    k = [str(int(main[(main.set == s) & (main.n == n)].common.iloc[0])) for s, n in cols]
    lines.append(r"\emph{Common instances} & " + " & ".join(k) + " \\\\")
    write("main.tex", "\n".join(lines) + "\n")


def cbs_reference(runs):
    """Delay of each method on exactly the instances CBS solved (where CBS solves >= 5 of them)."""
    rows = []
    for (s, n), g in runs.groupby(["set", "n"]):
        seeds = solved(g, CBS)
        for m in (SF, "Hybrid-RF", "Hybrid-MLP", EXPERT):
            seeds &= solved(g, m)
        if len(seeds) < 5:
            continue
        d = g[g.seed.isin(seeds)].groupby("method").delay.mean()
        rows.append({"set": s, "n": n, "instances": len(seeds), **{m: d[m] for m in (SF, "Hybrid-RF", "Hybrid-MLP",
                                                                                    EXPERT, CBS)}})
    return pd.DataFrame(rows)


def table_cbs(ref):
    lines = []
    for _, r in ref.iterrows():
        cells = " & ".join(f"{r[m]:.1f}" for m in (SF, "Hybrid-RF", "Hybrid-MLP", EXPERT, CBS))
        lines.append(f"{r['set']} & {r['n']} & {r['instances']} & {cells} \\\\")
    write("cbs_reference.tex", "\n".join(lines) + "\n")


def table_wilcoxon(w):
    lines = []
    for _, r in w.iterrows():
        p, m, sf = r["p-value"], r["mean delay"], r["mean delay SF"]
        ptxt = f"{p:.1e}".replace("e-0", r"\times10^{-").replace("e-", r"\times10^{-") + "}" if p < 1e-3 else f"{p:.3f}"
        lines.append(f"{r['set']} & {r['method'].replace('Hybrid-', '')} & {r['pairs']} & {m:.1f} & {sf:.1f} & "
                     f"${100 * (m / sf - 1):+.1f}$\\% & {r['better / tied / worse'].replace(' / ', '/')} & ${ptxt}$ \\\\")
    write("wilcoxon.tex", "\n".join(lines) + "\n")


def table_ablation(ab):
    label = {"all": "All features (shipped)", "no_group_relative": "-- group-relative features",
             "no_local_geometry": "-- local-geometry features", "path_length_only": "Path-length features only"}
    lines = []
    for v in label:
        r = ab[ab.variant == v]
        get = lambda split, model, col: r[(r.split == split) & (r.ranker == model)][col].iloc[0]  # noqa: E731
        cells = [f"{100 * get(s, m, 'agreement'):.1f}" for m in ("RF", "MLP") for s in ("test-seen", "test-unseen")]
        cells += [f"{get('test-unseen', m, 'regret'):.2f}" for m in ("RF", "MLP")]
        lines.append(f"{label[v]} & {r.n_features.iloc[0]} & " + " & ".join(cells) + " \\\\")
    write("ablation.tex", "\n".join(lines) + "\n")


def md(df):
    return df.to_markdown(index=False, floatfmt=".4g")


def agreement_breakdown(test):
    """Held-out test groups: is shortest-first also right where a model is right, and how costly are the misses?
    Needs models/ (python -m scripts.train)."""
    from hybrid_mapf.features import FEATURES
    from hybrid_mapf.models import load_rankers
    rankers = load_rankers()
    df = test[test.split == "test-unseen"].sort_values(["group_id", "robot"])
    df = df.assign(regret=df.outcome - df.groupby("group_id").outcome.transform("min"))
    sf = df.sort_values(["group_id", "path_len", "robot"]).groupby("group_id").head(1).set_index("group_id")
    sf_regret = sf.regret.replace(np.inf, np.nan)
    lines = ["## Agreement breakdown (held-out test groups, regret over feasible picks)", ""]
    for name in ("Hybrid-RF", "Hybrid-MLP"):
        scorer = rankers[name].scorer
        score = np.concatenate([scorer(g[FEATURES].to_numpy()) for _, g in df.groupby("group_id")])
        top = (df.assign(k=-score).sort_values(["group_id", "k", "path_len", "robot"]).groupby("group_id").head(1)
               .set_index("group_id"))
        right = top.label == 1
        lines.append(f"- {name}: agreement {right.mean():.3f}; where it is right, shortest-first is also right in "
                     f"{(sf.label[right] == 1).mean():.2f} of groups; where it is wrong, its regret is "
                     f"{top.regret[~right].replace(np.inf, np.nan).mean():.2f} vs shortest-first's "
                     f"{sf_regret[~right].mean():.2f} on the same groups")
    return lines + [""]


def claims(runs, main, ref, gs):
    """The comparative statements in the results text, each computed from the logs."""
    held = main[main.set.isin(["B", "C"])]
    d = held.pivot_table(index=["set", "n"], columns="method", values="delay")
    t = runs[runs.set.isin(["B", "C"])].groupby(["set", "n", "method"]).plan_time_s.median().unstack()
    worse = {m: int((d[m] > d[SF]).sum()) for m in ("Longest-first", "Random")}
    dense = d[(d.index.get_level_values("set") == "C") | (d.index.get_level_values("n") >= 16)]
    exp_cut = 100 * (1 - dense[EXPERT] / dense[SF])
    c = t.loc["C"]
    shares = gs.groupby(["set", "n"])["size"].apply(lambda x: 100 * (x > MAX_LABELLED).mean())
    cbs_cut = 100 * (1 - ref[CBS] / ref[SF])
    gap = {m: 100 * (ref[SF] - ref[m]) / (ref[SF] - ref[CBS]) for m in ("Hybrid-RF", "Hybrid-MLP", EXPERT)}
    return [
        "## In-text claims (sets B and C unless noted; delay on common instances)", "",
        f"- configurations (set, n): {len(d)}",
        f"- configurations where the ranker's delay > shortest-first's: {worse} (of {len(d)} each)",
        f"- configurations where Hybrid-RF's delay < shortest-first's: {int((d['Hybrid-RF'] < d[SF]).sum())}; "
        f"Hybrid-MLP's: {int((d['Hybrid-MLP'] < d[SF]).sum())}",
        f"- expert delay reduction vs SF, set B n>=16 and all of set C: {exp_cut.min():.1f}%--{exp_cut.max():.1f}% "
        f"({exp_cut.round(1).to_dict()})",
        f"- Longest-first delay increase vs SF: {(100 * (d['Longest-first'] / d[SF] - 1)).round(1).to_dict()}",
        f"- set C median time / SF: MLP {(c['Hybrid-MLP'] / c[SF]).round(2).to_dict()}, "
        f"RF {(c['Hybrid-RF'] / c[SF]).round(2).to_dict()}",
        f"- set C expert / RF {(c[EXPERT] / c['Hybrid-RF']).round(1).to_dict()}, expert / MLP "
        f"{(c[EXPERT] / c['Hybrid-MLP']).round(1).to_dict()}",
        f"- set B median time, RF vs expert: {t.loc['B'][['Hybrid-RF', EXPERT]].round(4).to_dict('index')}",
        f"- all sets, MLP median time / SF: max {(runs.groupby(['set', 'n', 'method']).plan_time_s.median().unstack().pipe(lambda x: x['Hybrid-MLP'] / x[SF])).max():.2f}",
        f"- CBS-solved instances (Table V rows): CBS delay below SF by {cbs_cut.min():.1f}%--{cbs_cut.max():.1f}%; "
        f"gap closed vs CBS: " + "; ".join(f"{m} {v.min():.0f}% to {v.max():.0f}% {v.round(0).tolist()}"
                                           for m, v in gap.items()),
        f"- decisions on groups > {MAX_LABELLED} robots (%): {shares.round(1).to_dict()}",
        f"- largest conflict group: {gs.groupby('set')['size'].max().to_dict()}", ""]


if __name__ == "__main__":
    runs = pd.read_csv("results/runs.csv")
    ml = pd.read_csv("results/ml_metrics.csv")
    ab = pd.read_csv("results/feature_ablation.csv")
    data = pd.concat([pd.read_csv(f"data/{s}.csv") for s in ("train", "val", "test")])
    main, full = per_config(runs)
    w = wilcoxon_table(runs)
    gs = group_sizes()
    ref = cbs_reference(runs)
    out = ["# Numbers reported in the paper", "", "Generated by `python -m scripts.paper_stats` from results/ and data/.",
           ""]

    # --- dataset ---
    g = data.groupby("group_id")
    out += ["## Expert-labelled dataset", "",
            f"- groups {g.ngroups}, rows {len(data)}, positive rate {data.label.mean():.3f}",
            f"- groups per split {data.groupby('split').group_id.nunique().to_dict()}",
            f"- group-size histogram {g.size().value_counts().sort_index().to_dict()}",
            f"- groups with a single best winner {(g.label.sum() == 1).mean():.3f}; mean number of best winners "
            f"{g.label.sum().mean():.2f}",
            f"- rows whose forced winner cannot be carried out (infinite outcome) {np.isinf(data.outcome).mean():.3f}",
            f"- distinct values of the 'delay' feature: {sorted(data.delay.unique())}",
            f"- robot counts per layout {data.groupby('layout').n.unique().apply(sorted).to_dict()}", ""]

    # --- safety ---
    ex = runs[runs.valid]
    out += ["## Safety", "", f"- runs {len(runs)}, executed (valid) plans {len(ex)}, POGEMA mismatches "
            f"{int(ex.pogema_mismatches.sum())}, robots not finished {int((ex.finished != ex.n).sum())}, solved but "
            f"invalid {int((runs.success & ~runs.valid).sum())}",
            f"- failures: timeouts {runs.timeout.sum()} ({runs[runs.timeout].groupby('method').size().to_dict()}), "
            f"deadlocks {(~runs.success & ~runs.timeout).sum()} "
            f"({runs[~runs.success & ~runs.timeout].groupby('method').size().to_dict()})",
            f"- runs that used the group-CBS fallback {int((runs.group_cbs_used > 0).sum())}", ""]
    cbs = runs[(runs.method == CBS) & runs.success][["set", "n", "seed", "soc"]]
    pair = runs[runs.success & (runs.method != CBS)].merge(cbs, on=["set", "n", "seed"], suffixes=("", "_cbs"))
    out += [f"- CBS optimality check: {len(pair)} (instance, method) pairs on CBS-solved instances, "
            f"{int((pair.soc < pair.soc_cbs).sum())} with a lower sum of costs than CBS", ""]

    # --- success counts ---
    sc = runs.groupby(["set", "n", "method"]).success.agg(["sum", "count"]).reset_index()
    sc["k/N"] = sc["sum"].astype(int).astype(str) + "/" + sc["count"].astype(str)
    out += ["## Success (solved / instances)", "",
            md(sc.pivot_table(index=["set", "n"], columns="method", values="k/N", aggfunc="first")
               [ORDER].reset_index()), ""]

    # --- gap closed and speed ---
    cols = ["set", "n", "method", "delay", "gap vs expert", "gap vs CBS", "median time (s)", "speed-up vs expert",
            "common"]
    out += ["## Delay, gap closed, median planning time", "",
            md(main[main.method.isin([SF, "Fixed-PP", "Hybrid-RF", "Hybrid-MLP", EXPERT, CBS])][cols]), ""]
    t = runs.groupby(["set", "n", "method"]).plan_time_s.median().unstack()
    ratio = pd.DataFrame({"RF / SF": t["Hybrid-RF"] / t[SF], "MLP / SF": t["Hybrid-MLP"] / t[SF],
                          "Expert / RF": t[EXPERT] / t["Hybrid-RF"], "Expert / MLP": t[EXPERT] / t["Hybrid-MLP"],
                          "Expert / SF": t[EXPERT] / t[SF]}).reset_index()
    out += ["## Median planning-time ratios", "", md(ratio), ""]

    # --- references ---
    out += ["## Delay on the instances CBS solved (and SF, RF, MLP, expert too)", "", md(ref), ""]
    ref_gap = ref.assign(**{f"gap {m}": 100 * (ref[SF] - ref[m]) / (ref[SF] - ref[CBS])
                            for m in ("Hybrid-RF", "Hybrid-MLP", EXPERT)})
    out += [md(ref_gap[["set", "n", "instances", "gap Hybrid-RF", "gap Hybrid-MLP", "gap Expert"]]), ""]

    # --- paired tests and pooled changes ---
    out += ["## Paired Wilcoxon on delay vs shortest-first (instances both solved)", "", md(w), ""]
    pooled = []
    for (s, m), gg in runs[runs.success].groupby(["set", "method"]):
        if m == SF:
            continue
        sf = runs[(runs.set == s) & (runs.method == SF) & runs.success][["n", "seed", "delay"]]
        p = gg[["n", "seed", "delay"]].merge(sf, on=["n", "seed"], suffixes=("", "_sf"))
        pooled.append({"set": s, "method": m, "pairs": len(p), "delay / SF delay": p.delay.sum() / p.delay_sf.sum()})
    out += ["## Pooled delay relative to shortest-first (sum over instances both solved)", "",
            md(pd.DataFrame(pooled)), ""]

    # --- conflict-group sizes ---
    gs_stats = gs.groupby(["set", "n"]).agg(groups=("size", "size"), mean_size=("size", "mean"),
                                            max_size=("size", "max"),
                                            share_over_8=("size", lambda x: (x > MAX_LABELLED).mean()),
                                            share_size_1=("size", lambda x: (x < 2).mean())).reset_index()
    rob = gs.assign(big=gs["size"] * (gs["size"] > MAX_LABELLED)).groupby(["set", "n"])
    gs_stats["robots_in_groups_over_8"] = (rob.big.sum() / rob["size"].sum()).to_numpy()
    out += ["## Conflict groups of the experiment instances (identical for every ranker)", "",
            "share_over_8 = share of decisions made on groups larger than any labelled in training.", "",
            md(gs_stats), ""]

    out += claims(runs, main, ref, gs)
    out += agreement_breakdown(data[data.split.str.startswith("test")])

    # --- imitation and ablation ---
    out += ["## Imitation quality (results/ml_metrics.csv)", "",
            md(ml.drop(columns=["precision"])), "",
            "## Feature ablation (results/feature_ablation.csv)", "",
            md(ab[["variant", "n_features", "split", "ranker", "agreement", "regret", "infeasible"]]), ""]

    Path("results/paper_stats.md").write_text("\n".join(out))
    print("wrote results/paper_stats.md")
    table_sets()
    table_imitation(ml)
    table_main(runs, main)
    table_cbs(ref)
    table_wilcoxon(w)
    table_ablation(ab)
