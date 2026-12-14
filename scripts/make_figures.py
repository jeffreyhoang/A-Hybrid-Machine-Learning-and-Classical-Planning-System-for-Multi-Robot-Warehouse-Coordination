"""README figures -> results/figures/, plus the demo animation results/demo.svg.
Run as: python -m scripts.make_figures
Needs results/runs.csv (scripts.run_experiments), and results/ml_metrics.csv, results/feature_importance.csv
and models/ (scripts.train)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

from hybrid_mapf.conflicts import find_conflicts, validate
from hybrid_mapf.models import load_rankers
from hybrid_mapf.planning import st_astar
from hybrid_mapf.resolver import resolve
from hybrid_mapf.scenarios import get_grid, make_scenario
from hybrid_mapf.sim import execute_in_pogema
from scripts.run_experiments import BUDGET_S
from scripts.summarize import ORDER, SF, per_config, solved

FIG_DIR = Path("results/figures")
INK, MUTED, GRID, SHELF = "#191919", "#666666", "#e6e6e6", "#8c8c8c"
COLOR = {  # one colour per method, the same in every figure; the simple baselines are grays
    "Hybrid-MLP": "#257de0", "Hybrid-RF": "#f47230", "Expert": "#00b894", "CBS": "#f2a600", "Fixed-PP": "#ee7fac",
    "Shortest-first": "#4d4d4d", "Longest-first": "#a6a6a6", "Random": "#cccccc"}
FLOW = {True: ("Outbound (pickup → station)", "#008a17"), False: ("Inbound (dock → pickup)", "#6a4ce2")}
CONFLICT = "#ec4647"
SET_NAME = {"A": "Seen layout 18×44 (set A)", "B": "Unseen layout 21×35 (set B)", "C": "Unseen Moving AI map (set C)"}
FEATURE_NAME = {
    "n_conf_rel": "Conflicts vs group", "detour_rel": "Detour vs group", "after_rel": "Steps left vs group",
    "path_len_rel": "Path length vs group", "first_t_rel": "Conflict time vs group",
    "congestion_rel": "Congestion vs group", "path_len_rank": "Path-length rank in group",
    "detour": "Detour if conflict cell blocked", "after": "Steps left after conflict", "congestion": "Local congestion",
    "nearby": "Nearby robots", "first_t": "Time of first conflict", "path_len": "Path length",
    "shortest": "Shortest distance", "delay": "Delay so far", "n_conf": "Conflicts", "n_vertex": "Same-cell conflicts",
    "n_edge": "Swap conflicts", "cell_degree": "Openness of conflict cell", "carrying": "Carrying a package",
    "group_size": "Group size"}

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#bfbfbf",
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False, "lines.linewidth": 1.8,
    "lines.markersize": 6})


def save(fig, name):
    fig.savefig(FIG_DIR / name, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", FIG_DIR / name)


def titles(ax, title, subtitle):
    ax.set_title(title, pad=20)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9, color=MUTED)


def plot_layout(scn, ax):
    """Warehouse grid with each robot's start (dot) and goal (square), coloured by flow."""
    ax.imshow(scn.grid, cmap=ListedColormap(["#ffffff", SHELF]), interpolation="nearest")
    for carrying, (label, color) in FLOW.items():
        robots = [i for i in range(scn.n) if scn.carrying[i] == carrying]
        ax.scatter([scn.starts[i][1] for i in robots], [scn.starts[i][0] for i in robots],
                   s=60, color=color, edgecolors="white", linewidths=1, label=f"{label}: start", zorder=3)
        ax.scatter([scn.goals[i][1] for i in robots], [scn.goals[i][0] for i in robots], s=60, marker="s",
                   facecolors="none", edgecolors=color, linewidths=2, label=f"{label}: goal", zorder=3)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)


def fig_layout():
    scn = make_scenario(get_grid("train-18x44"), 30, seed=0, family="train-18x44")
    fig, ax = plt.subplots(figsize=(11, 5.5))
    plot_layout(scn, ax)
    ax.set_title(f"{scn.family}, {scn.n} robots, seed {scn.seed}")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2)
    save(fig, "layout.png")


def fig_quality_vs_cost(runs):
    """1. Headline (set B): planning time vs delay relative to shortest-first, per method and robot count."""
    b = runs[runs.set == "B"]
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.axhline(100, color=MUTED, lw=1, ls=":")
    for m in [SF, "Hybrid-MLP", "Hybrid-RF", "Expert", "CBS"]:
        pts = []
        for n, g in b.groupby("n"):
            seeds = solved(g, m) & solved(g, SF)
            if len(seeds) >= 5:  # CBS solves too few problems above 20 robots to compare
                d = g[g.seed.isin(seeds)].groupby("method").delay.mean()
                pts.append((g[g.method == m].plan_time_s.median(), 100 * d[m] / d[SF], n))
        x, y, ns = zip(*pts)
        ax.plot(x, y, "-o", color=COLOR[m], label=m, zorder=3)
        if m in (SF, "Expert"):
            for xi, yi, n in pts:
                ax.annotate(str(n), (xi, yi), textcoords="offset points", xytext=(0, -13 if m == SF else 7),
                            ha="center", fontsize=8, color=MUTED)
    ax.set_xscale("log")
    ax.set(xlabel="Median planning time per problem (s, log scale)",
           ylabel="Delay, % of shortest-first's on the same problems")
    titles(ax, "Quality vs cost on the unseen 21×35 layout",
           "Lower = less waiting and detours; left = faster. Numbers: robots. CBS shown where it solves ≥ 5 problems.")
    ax.legend(loc="lower left")
    save(fig, "quality_vs_cost.png")


def fig_gap_closed(main):
    """2. Share of the shortest-first -> reference gap the learned rankers close (sets B and C)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, s in zip(axes, "BC"):
        m = main[main.set == s]
        ax.axhline(0, color=MUTED, lw=1)
        ax.axhline(100, color=MUTED, lw=1, ls=":")
        for meth in ("Hybrid-RF", "Hybrid-MLP"):
            r = m[m.method == meth]
            ax.plot(r.n, 100 * r["gap vs expert"], "-o", color=COLOR[meth])
            ax.plot(r.n, 100 * r["gap vs CBS"], "--s", color=COLOR[meth], markerfacecolor="white")
        ax.set_xticks(sorted(m.n.unique()))
        ax.set_xlabel("Robots")
        ax.set_title(SET_NAME[s])
    axes[0].set_ylabel("Gap closed (%)\n0 = shortest-first, 100 = reference")
    handles = [Line2D([], [], color=COLOR["Hybrid-RF"], marker="o", label="Hybrid-RF"),
               Line2D([], [], color=COLOR["Hybrid-MLP"], marker="o", label="Hybrid-MLP"),
               Line2D([], [], color=MUTED, label="vs expert"),
               Line2D([], [], color=MUTED, ls="--", marker="s", markerfacecolor="white",
                      label="vs CBS (where CBS solves)")]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06))
    save(fig, "gap_closed.png")


def fig_planning_time(runs):
    """3. Median planning time vs robots, all methods; hollow markers = most runs hit the 30 s budget."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True)
    for ax, s in zip(axes, "ABC"):
        g = runs[runs.set == s]
        for m in ORDER:
            r = g[g.method == m].groupby("n")
            t, timed_out = r.plan_time_s.median(), r.timeout.mean()
            ax.plot(t.index, t.values, color=COLOR[m], label=m, zorder=2)
            ax.scatter(t.index, t.values, s=30, zorder=3, edgecolors=COLOR[m], linewidths=1.5,
                       color=[COLOR[m] if f <= 0.5 else "white" for f in timed_out])
        ax.axhline(BUDGET_S, color=MUTED, lw=1, ls="--")
        ax.text(g.n.min(), BUDGET_S * 1.25, "30 s budget (CBS, expert)", fontsize=8, color=MUTED)
        ax.set_yscale("log")
        ax.set_xticks(sorted(g.n.unique()))
        ax.set_xlabel("Robots")
        ax.set_title(SET_NAME[s])
    axes[0].set_ylabel("Median planning time (s, log scale)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=8, bbox_to_anchor=(0.5, -0.08))
    fig.text(0.01, -0.12, "Hollow markers: most runs at that size ran out of the 30 s budget.", fontsize=9,
             color=MUTED)
    save(fig, "planning_time.png")


def fig_success(runs):
    """4. Share of problems solved vs robots on set B, all methods including CBS."""
    b = runs[runs.set == "B"]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for m, dodge in zip(ORDER, np.linspace(-0.9, 0.9, len(ORDER))):  # side by side, so equal rates stay visible
        rate = 100 * b[b.method == m].groupby("n").success.mean()
        ax.plot(rate.index + dodge, rate.values, "-o", color=COLOR[m], label=m)
    ax.set_xticks(sorted(b.n.unique()))
    ax.set(xlabel="Robots", ylabel="Problems solved (%)", ylim=(-3, 105))
    titles(ax, "Success rate on the unseen 21×35 layout",
           "Unsolved = deadlock after both fallbacks, or out of budget (CBS, expert). "
           "Methods are offset sideways so equal rates stay visible.")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    save(fig, "success_rate.png")


def fig_imitation():
    """5. Decision quality: agreement with the expert and regret, seen vs unseen layouts."""
    ml = pd.read_csv("results/ml_metrics.csv")
    names = {"MLP": "MLP", "RF": "RF", "shortest_first": "Shortest-\nfirst", "longest_first": "Longest-\nfirst",
             "random": "Random"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    x, w = np.arange(len(names)), 0.38
    panels = (("agreement", 100, "Picks the expert's winner (%)", "Agreement with the expert (higher is better)"),
              ("regret", 1, "Extra steps vs the expert's choice", "Regret per decision (lower is better)"))
    for ax, (col, scale, ylabel, title) in zip(axes, panels):
        for k, (split, shade, label) in enumerate((("test-seen", "#a6a6a6", "Seen layouts"),
                                                   ("test-unseen", "#404040", "Unseen layout"))):
            r = ml[ml.split == split].set_index("ranker").loc[list(names)]
            ax.bar(x + (k - 0.5) * w, scale * r[col], w * 0.92, color=shade, label=label, zorder=2)
        ax.set_xticks(x, names.values())
        ax.grid(axis="x", visible=False)
        ax.set(ylabel=ylabel, title=title)
    axes[0].legend(loc="upper right")
    save(fig, "imitation.png")


def fig_feature_importance():
    """6. The RF's ten most important features."""
    top = pd.read_csv("results/feature_importance.csv").head(10)[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.barh([f"{FEATURE_NAME[f]}  ({f})" for f in top.feature], top.importance, height=0.7,
            color=COLOR["Hybrid-RF"], zorder=2)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Importance (mean decrease in impurity)")
    titles(ax, "What the Random Forest relies on", "Top 10 of 21 features; 'vs group' = value minus the group mean")
    save(fig, "feature_importance.png")


def demo_plan():
    """The 30-robot problem shown in the instance figure and the animation, solved by Hybrid-RF."""
    scn = make_scenario(get_grid("train-18x44"), 30, seed=0, family="train-18x44")
    paths, stats = resolve(scn, load_rankers()["Hybrid-RF"])
    assert stats["success"] and validate(scn, paths)[0]
    return scn, paths


def fig_instance(scn, paths):
    """7. One problem: layout, initial (independent A*) conflicts in red, final paths."""
    initial = {i: st_astar(scn, s, g) for i, (s, g) in enumerate(zip(scn.starts, scn.goals))}
    conflicts = find_conflicts(initial)
    fig, ax = plt.subplots(figsize=(11, 5.8))
    plot_layout(scn, ax)
    for i, p in paths.items():
        rows, cols = zip(*p)
        ax.plot(cols, rows, color=FLOW[scn.carrying[i]][1], lw=1.3, alpha=0.6, zorder=2)
    vertex = [c.cell for c in conflicts if c.kind == "vertex"]
    swap = [c.cell for c in conflicts if c.kind == "edge"]
    ax.scatter([c[1] for c in vertex], [c[0] for c in vertex], marker="o", s=120, facecolors="none",
               edgecolors=CONFLICT, linewidths=2, zorder=4)
    ax.scatter([c[1] for c in swap], [c[0] for c in swap], marker="x", s=80, color=CONFLICT, linewidths=2, zorder=4)
    handles = [Line2D([], [], color=FLOW[True][1], label=FLOW[True][0] + ": final path"),
               Line2D([], [], color=FLOW[False][1], label=FLOW[False][0] + ": final path"),
               Line2D([], [], color=MUTED, marker="o", ls="", label="Start"),
               Line2D([], [], color=MUTED, marker="s", ls="", markerfacecolor="none", label="Goal"),
               Line2D([], [], color=CONFLICT, marker="o", ls="", markerfacecolor="none", label="Initial same-cell conflict"),
               Line2D([], [], color=CONFLICT, marker="x", ls="", label="Initial swap conflict")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3)
    titles(ax, f"One problem: {scn.family}, {scn.n} robots, {len(conflicts)} initial conflicts, all resolved by Hybrid-RF",
           "Red: where independently planned routes would collide. Lines: the final collision-free paths. "
           "Animation: results/demo.svg")
    save(fig, "instance.png")


def demo_svg(scn, paths):
    """The same plan executed in POGEMA, saved as an animation -> results/demo.svg."""
    result = execute_in_pogema(scn, paths, svg_path="results/demo.svg")
    assert result == {"mismatches": 0, "finished": scn.n}, result
    print("wrote results/demo.svg:", result)


if __name__ == "__main__":
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    runs = pd.read_csv("results/runs.csv")
    main, _ = per_config(runs)
    fig_layout()
    fig_quality_vs_cost(runs)
    fig_gap_closed(main)
    fig_planning_time(runs)
    fig_success(runs)
    fig_imitation()
    fig_feature_importance()
    scn, paths = demo_plan()
    fig_instance(scn, paths)
    demo_svg(scn, paths)
