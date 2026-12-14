"""Vector (PDF) figures for the paper -> paper/figures/. Run as: python -m scripts.paper_figures
Needs results/runs.csv and results/group_sizes.csv (python -m scripts.paper_stats). Every point is computed from
those logs; nothing is typed in by hand."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from hybrid_mapf.conflicts import find_conflicts
from hybrid_mapf.planning import st_astar
from hybrid_mapf.scenarios import get_grid, make_scenario
from scripts.summarize import SF, per_config, solved

OUT = Path("paper/figures")
COLOR = {"Hybrid-MLP": "#1f6fd1", "Hybrid-RF": "#e0651d", "Expert": "#119a74", "CBS": "#c99700",
         "Fixed-PP": "#c2407a", "Shortest-first": "#3d3d3d"}
MARK = {"Hybrid-MLP": "o", "Hybrid-RF": "s", "Expert": "^", "CBS": "D", "Fixed-PP": "v", "Shortest-first": "X"}
OUTBOUND, INBOUND, CONFLICT, SHELF = "#008a17", "#6a4ce2", "#d62728", "#9a9a9a"
plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "serif", "font.serif": ["DejaVu Serif"],
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "legend.fontsize": 6.8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e3e3e3", "grid.linewidth": 0.6, "lines.linewidth": 1.3, "lines.markersize": 4,
    "legend.frameon": False, "axes.edgecolor": "#9a9a9a"})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", OUT / name)


def fig_instance():
    """One held-out-layout problem: shelves, starts/goals by flow, and where independent A* routes collide."""
    layout, n, seed = "unseen-21x35", 30, 10000
    scn = make_scenario(get_grid(layout), n, seed, layout)
    paths = {i: st_astar(scn, s, g) for i, (s, g) in enumerate(zip(scn.starts, scn.goals))}
    conflicts = find_conflicts(paths)
    H, W = scn.grid.shape
    fig, ax = plt.subplots(figsize=(3.45, 2.35))
    ax.add_patch(Rectangle((-0.5, -0.5), W, H, facecolor="white", edgecolor="#9a9a9a", lw=0.6))
    for r, c in zip(*np.nonzero(scn.grid)):
        ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, facecolor=SHELF, edgecolor="none"))
    ax.axvspan(-0.5, 1.5, color="#fff2cc", zorder=0)  # station columns
    for i in range(n):
        col = OUTBOUND if scn.carrying[i] else INBOUND
        ys, xs = zip(*paths[i])
        ax.plot(xs, ys, color=col, lw=0.6, alpha=0.35, zorder=1)
        ax.plot(scn.starts[i][1], scn.starts[i][0], "o", ms=3.2, color=col, mec="white", mew=0.4, zorder=3)
        ax.plot(scn.goals[i][1], scn.goals[i][0], "s", ms=3.4, mfc="none", mec=col, mew=0.8, zorder=3)
    v = [c.cell for c in conflicts if c.kind == "vertex"]
    e = [c.cell for c in conflicts if c.kind == "edge"]
    ax.scatter([c[1] for c in v], [c[0] for c in v], s=26, facecolors="none", edgecolors=CONFLICT, lw=0.9, zorder=4)
    ax.scatter([c[1] for c in e], [c[0] for c in e], s=18, marker="x", color=CONFLICT, lw=0.9, zorder=4)
    ax.set_xlim(-0.6, W - 0.4)
    ax.set_ylim(H - 0.4, -0.6)
    ax.set_aspect("equal")
    ax.axis("off")
    handles = [Line2D([], [], color=OUTBOUND, marker="o", ls="-", lw=0.8, label="outbound (shelf $\\to$ station)"),
               Line2D([], [], color=INBOUND, marker="o", ls="-", lw=0.8, label="inbound (dock $\\to$ shelf)"),
               Line2D([], [], color="#555555", marker="s", mfc="none", ls="", label="goal"),
               Line2D([], [], color=CONFLICT, marker="o", mfc="none", ls="", label=f"same-cell conflict ({len(v)})"),
               Line2D([], [], color=CONFLICT, marker="x", ls="", label=f"swap conflict ({len(e)})")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, handletextpad=0.4,
              columnspacing=1.0)
    save(fig, "instance.pdf")
    return {"layout": layout, "n": n, "seed": seed, "vertex": len(v), "edge": len(e)}


def fig_quality_vs_cost(runs):
    """Median planning time vs delay relative to shortest-first on the same instances, sets B and C."""
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.45))
    methods = [SF, "Fixed-PP", "Hybrid-MLP", "Hybrid-RF", "Expert", "CBS"]
    for ax, s, title in zip(axes, "BC", ("(a) Held-out layout (set B, 21$\\times$35)",
                                         "(b) Held-out Moving AI map (set C, 63$\\times$161)")):
        g_set = runs[runs.set == s]
        ax.axhline(100, color="#7a7a7a", lw=0.8, ls=":")
        for m in methods:
            pts = []
            for n, g in g_set.groupby("n"):
                seeds = solved(g, m) & solved(g, SF)
                if len(seeds) >= 5:
                    d = g[g.seed.isin(seeds)].groupby("method").delay.mean()
                    pts.append((g[g.method == m].plan_time_s.median(), 100 * d[m] / d[SF], n))
            if not pts:
                continue
            x, y, ns = zip(*pts)
            ax.plot(x, y, "-", marker=MARK[m], color=COLOR[m], label=m, zorder=3,
                    mfc="white" if m == "Fixed-PP" else COLOR[m])
            if m in (SF, "Expert"):
                for xi, yi, n in pts:
                    ax.annotate(str(n), (xi, yi), textcoords="offset points", xytext=(0, -9 if m == SF else 4),
                                ha="center", fontsize=6, color="#555555")
        ax.set_xscale("log")
        ax.set_xlabel("Median planning time per instance (s, log)")
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("Delay, % of shortest-first's\n(same instances)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "quality_vs_cost.pdf")


def fig_coverage(runs, gs):
    """Gap to the expert closed by the learned rankers vs the share of decisions on groups of > 8 robots."""
    main, _ = per_config(runs)
    share = gs.groupby(["set", "n"])["size"].apply(lambda x: 100 * (x > 8).mean())
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.45, 3.1), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]})
    for s, ls in (("B", "-"), ("C", "--")):
        for m in ("Hybrid-RF", "Hybrid-MLP"):
            r = main[(main.set == s) & (main.method == m)]
            ax1.plot(r.n, 100 * r["gap vs expert"], ls, marker=MARK[m], color=COLOR[m],
                     mfc=COLOR[m] if s == "B" else "white")
        sh = share.loc[s]
        ax2.plot(sh.index, sh.values, ls, marker="o", color="#444444", mfc="#444444" if s == "B" else "white")
    ax1.axhline(0, color="#7a7a7a", lw=0.8)
    ax1.set_ylabel("Gap to expert closed (%)\n0 = shortest-first")
    ax2.set_ylabel("Decisions on groups\nof $>$8 robots (%)")
    ax2.set_xlabel("Robots (log scale)")
    ax2.set_xscale("log")
    ticks = [8, 12, 16, 25, 50, 100, 150]  # a subset, so the labels on the log axis don't collide
    ax2.set_xticks(ticks)
    ax2.set_xticklabels([str(t) for t in ticks])
    ax2.minorticks_off()
    handles = [Line2D([], [], color=COLOR["Hybrid-RF"], marker="s", label="Hybrid-RF"),
               Line2D([], [], color=COLOR["Hybrid-MLP"], marker="o", label="Hybrid-MLP"),
               Line2D([], [], color="#444444", ls="-", marker="o", label="set B (filled)"),
               Line2D([], [], color="#444444", ls="--", marker="o", mfc="white", label="set C (hollow)")]
    ax1.legend(handles=handles, loc="upper right", ncol=2, columnspacing=0.8)
    fig.align_ylabels()
    fig.tight_layout(h_pad=0.4)
    save(fig, "coverage.pdf")


if __name__ == "__main__":
    runs = pd.read_csv("results/runs.csv")
    gs = pd.read_csv("results/group_sizes.csv")
    print("instance figure:", fig_instance())
    fig_quality_vs_cost(runs)
    fig_coverage(runs, gs)
