# A Hybrid Machine-Learning and Classical-Planning System for Multi-Robot Warehouse Coordination

**Jeffrey Hoang** · CMPE 249, Algorithm track · **Video (2 min):** [here](https://drive.google.com/file/d/1PUKOA-mS5J4m3aH1pXw4kXt2MRmGmJLP/view?usp=sharing)

---

## 1. Project structure

```
.
├── hybrid_mapf/                 # Core library
│   ├── scenarios.py             #   Warehouse maps (procedural + Moving AI) and delivery tasks
│   ├── planning.py              #   A* and time-aware A* with space-time reservations
│   ├── conflicts.py             #   Conflict detection, conflict groups, safety validator
│   ├── resolver.py              #   Repair loop + fallbacks, rule rankers, counterfactual expert, Fixed-PP
│   ├── cbs.py                   #   Conflict-Based Search (whole instance, or one group as a fallback)
│   ├── features.py              #   The 21 per-robot conflict features
│   ├── models.py                #   RF and MLP scorers; MLRanker plugs them into the resolver
│   └── sim.py                   #   Executes and checks a plan in POGEMA
│
├── scripts/                     # Pipeline, run in order as `python -m scripts.<name>`
│   ├── make_dataset.py          #   1. Expert-labelled dataset              -> data/
│   ├── train.py                 #   2. Train RF + MLP, imitation metrics    -> models/, results/
│   ├── ablate_features.py       #   3. Feature ablation                     -> results/
│   ├── run_experiments.py       #   4. All 3,120 end-to-end runs            -> results/runs.csv
│   ├── summarize.py             #   5. Summary tables + Wilcoxon tests      -> results/summary.md
│   ├── paper_stats.py           #   6. Report only: numbers + LaTeX tables  -> results/, paper/
│   ├── paper_figures.py         #   7. Report only: figures                 -> paper/
│   └── make_figures.py          #   8. PNG figures + animation (optional)   -> results/
│
├── tests/test_core.py           # 18 unit tests
├── maps/                        # Moving AI map warehouse-10-20-10-2-1 (held-out test set C)
│
├── results/                     # Logs behind the reported results
│   ├── runs.csv                 #   All 3,120 end-to-end runs, one row each
│   ├── ml_metrics.csv           #   Imitation quality of each ranker
│   ├── feature_importance.csv   #   RF feature importances
│   ├── feature_ablation.csv     #   Imitation quality on feature subsets
│   ├── group_sizes.csv          #   Conflict-group sizes (cached by step 6)
│   ├── summary.md               #   Per-configuration tables and significance tests
│   ├── paper_stats.md           #   Numbers quoted in the report
│   ├── figures/                 #   PNG figures
│   └── demo.svg                 #   Animated POGEMA run
│
├── Project Proposal/
│   ├── PROJECT_PROPOSAL.md      #   Proposal abstract and novelty/feasibility audit
│   └── Literature Review/       #   The five reviewed papers and their summaries
├── requirements.txt             # Pinned Python dependencies
│
├── data/                        # (git-ignored) Dataset, created by step 1
├── models/                      # (git-ignored) Trained models, created by step 2
├── paper/                       # (git-ignored) Report tables and figures, created by steps 6-7
└── renders/                     # (git-ignored) POGEMA's own copy of the animation, created by step 8
```

---

## 2. Setup

Python **3.12** is required: POGEMA fails to install on Python 3.14.

```bash
git clone https://github.com/jeffreyhoang/A-Hybrid-Machine-Learning-and-Classical-Planning-System-for-Multi-Robot-Warehouse-Coordination.git
cd A-Hybrid-Machine-Learning-and-Classical-Planning-System-for-Multi-Robot-Warehouse-Coordination

uv venv --python 3.12 .venv            # or: python3.12 -m venv .venv
source .venv/bin/activate
uv pip install -r requirements.txt     # or: pip install -r requirements.txt

pytest -q                              # 18 tests, a few seconds
```

---

## 3. How to run

All commands run from the repository root with the virtual environment active.

**Terms**
- **Test sets:** A = training layout, B = held-out layout, C = held-out Moving AI map.
- **Expert:** picks which conflicting robot keeps its route by simulating each choice; Hybrid-RF and Hybrid-MLP learn to imitate it.
- **8 methods:** six rankers sharing one repair planner (shortest-first, longest-first, random, expert, Hybrid-RF, Hybrid-MLP), plus classical Fixed-PP and optimal CBS.

### 3.1 Full pipeline

`results/` already holds every output; to reproduce it from scratch, run the steps in order:

| Step | What it does | Command | Writes |
|---|---|---|---|
| 1 | Build the dataset: the expert labels conflict groups on the 3 training layouts | `python -m scripts.make_dataset` | `data/` |
| 2 | **Training:** fit the RF and MLP, then evaluate them on the test groups | `python -m scripts.train` | `models/`, `results/ml_metrics.csv`, `results/feature_importance.csv` |
| 3 | Feature ablation (retrains both models on feature subsets) | `python -m scripts.ablate_features` | `results/feature_ablation.csv` |
| 4 | **Evaluation:** all 8 methods on test sets A, B and C (3,120 runs) | `python -m scripts.run_experiments` | `results/runs.csv` |
| 5 | Summary tables and significance tests | `python -m scripts.summarize` | `results/summary.md` |
| 6 | Report numbers and LaTeX tables (report only) | `python -m scripts.paper_stats` | `results/paper_stats.md`, `results/group_sizes.csv`, `paper/tables/` |
| 7 | Report figures (report only) | `python -m scripts.paper_figures` | `paper/figures/` |
| 8 | PNG figures and POGEMA animation (optional) | `python -m scripts.make_figures` | `results/figures/`, `results/demo.svg` |

Notes:
- Steps 6–7 are report-only: they turn the logs into the report's numbers, tables and figures.
- Step 8 is optional: its PNGs and animation are for viewing only, and nothing in the report uses them.
- `data/` and `models/` aren't committed: run steps 1–2 before steps 3, 4, 6 or 8.
- Step 4 appends to `results/runs.csv` and skips runs already in it. To re-run from scratch, move that file away first.
- Some methods stop after a fixed number of real seconds (CBS and the expert: 30 s; the group-CBS fallback: 5 s). On a slower or busy computer, a run close to that limit may time out and count as a failure, so don't run other heavy programs at the same time.

### 3.2 Quick check

After steps 1 and 2, a smaller version of step 4 runs 2 seeds per configuration:

```bash
python -m scripts.run_experiments --smoke                          # -> data/runs_smoke.csv
python -m scripts.summarize data/runs_smoke.csv data/summary_smoke.md
```

### 3.3 Inference: plan one scenario with a learned ranker

Needs `models/` from step 2.

```python
from hybrid_mapf.conflicts import validate
from hybrid_mapf.models import load_rankers
from hybrid_mapf.resolver import resolve
from hybrid_mapf.scenarios import get_grid, make_scenario
from hybrid_mapf.sim import execute_in_pogema

scn = make_scenario(get_grid("unseen-21x35"), 30, seed=10000, family="unseen-21x35")  # held-out layout, 30 robots
paths, stats = resolve(scn, load_rankers()["Hybrid-RF"])                              # or "Hybrid-MLP"
assert stats["success"] and validate(scn, paths)[0]                                   # collision-free plan
print(execute_in_pogema(scn, paths))                                                  # {'mismatches': 0, 'finished': 30}
```

---

## 4. How reported results map to logs and code

### 4.1 Report → results file

| Report item | Results file |
|---|---|
| Table 1 | None: experiment settings in `scripts/run_experiments.py` |
| Table 2 | `results/ml_metrics.csv` |
| Table 3 | `results/runs.csv` |
| Table 4 | `results/runs.csv` |
| Table 5 | `results/runs.csv` |
| Table 6 | `results/feature_ablation.csv` |
| Figure 1 | None: one scenario drawn by `scripts/paper_figures.py` (set B, 30 robots, seed 10000) |
| Figure 2 | None: pipeline diagram |
| Figure 3 | `results/runs.csv` |
| Figure 4 | `results/runs.csv`, `results/group_sizes.csv` |
| Feature importances quoted in the text | `results/feature_importance.csv` |
| Groups the expert scored (9,217) and the share kept (91%) | None: printed by step 1 (`scripts/make_dataset.py`) |
| Every other result quoted in the text | `results/paper_stats.md` |

### 4.2 Results file → code

| Results file (in `results/`) | Produced by |
|---|---|
| `ml_metrics.csv`, `feature_importance.csv` | `scripts/train.py` (step 2) |
| `feature_ablation.csv` | `scripts/ablate_features.py` (step 3) |
| `runs.csv` | `scripts/run_experiments.py` (step 4) |
| `summary.md` | `scripts/summarize.py` (step 5) |
| `paper_stats.md`, `group_sizes.csv` | `scripts/paper_stats.py` (step 6) |
| `figures/`, `demo.svg` | `scripts/make_figures.py` (step 8) |

The report's tables and figures are drawn from these files by steps 6–7. Re-running the full pipeline reproduces every logged outcome exactly, except runs that end at or near a time limit (see the notes in 3.1); only timings differ.
