"""Train the RF and the MLP to imitate the expert, then grade every ranker on the two test splits.
Run as: python -m scripts.train   (needs data/ from python -m scripts.make_dataset)
Writes models/{mlp.pt, scaler.joblib, rf.joblib}, results/ml_metrics.csv, results/feature_importance.csv."""
import copy
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

from hybrid_mapf.features import FEATURES
from hybrid_mapf.models import MAX_GROUP, MLP, MODEL_DIR, MLPScorer, MLRanker, RFScorer
from hybrid_mapf.resolver import expert_rank, longest_first, random_rank, resolve, shortest_first
from scripts.make_dataset import MAX_SIZE, SPLITS, build_scenario

TEST_SPLITS = ["test-seen", "test-unseen"]
TIMING_SCENARIOS = 30  # per test split: real decisions on which every ranker is timed


def padded(df, scaler):
    """Groups -> X [groups, 8, d] (scaled), y [groups, 8], mask [groups, 8]. df is sorted by group, robot."""
    g = pd.factorize(df.group_id)[0]
    pos = df.groupby("group_id").cumcount().to_numpy()
    X = np.zeros((g.max() + 1, MAX_GROUP, len(FEATURES)), dtype=np.float32)
    y = np.zeros((g.max() + 1, MAX_GROUP), dtype=np.float32)
    mask = np.zeros((g.max() + 1, MAX_GROUP), dtype=bool)
    X[g, pos] = scaler.transform(df[FEATURES].to_numpy())
    y[g, pos] = df.label.to_numpy()
    mask[g, pos] = True
    return torch.tensor(X), torch.tensor(y), torch.tensor(mask)


def mlp_agreement(model, X, y, mask):
    model.eval()
    with torch.no_grad():
        pick = model(X).squeeze(-1).masked_fill(~mask, -1e9).argmax(1)
    return y[torch.arange(len(y)), pick].mean().item()


def train_mlp(train, val, scaler):
    """Listwise training: per group, a softmax over its robots should put the mass on the expert's winners."""
    torch.manual_seed(0)
    Xt, yt, mt = padded(train, scaler)
    Xv, yv, mv = padded(val, scaler)
    model = MLP()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best, best_state, waited = -1.0, None, 0
    for epoch in range(100):
        model.train()
        for idx in torch.randperm(len(Xt)).split(128):
            logits = model(Xt[idx]).squeeze(-1).masked_fill(~mt[idx], -1e9)
            target = yt[idx] / yt[idx].sum(1, keepdim=True)  # tied winners share credit
            loss = -(target * torch.log_softmax(logits, dim=1)).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        acc = mlp_agreement(model, Xv, yv, mv)
        if acc > best:
            best, best_state, waited = acc, copy.deepcopy(model.state_dict()), 0
        else:
            waited += 1
            if waited == 10:  # early stopping
                break
    model.load_state_dict(best_state)
    print(f"MLP: best val agreement {best:.3f} (stopped after {epoch + 1} epochs)")
    return model.eval()


def train_rf(train):
    rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=3, class_weight="balanced", random_state=0,
                                n_jobs=-1)
    rf.fit(train[FEATURES].to_numpy(), train.label.to_numpy())
    rf.n_jobs = 1  # one small group at a time is faster without worker processes
    return rf


def grade(df, scorers):
    """Quality of each ranker's top-1 choice on one split. The model rankers break ties like MLRanker."""
    df = df.sort_values(["group_id", "robot"])
    df = df.assign(regret=df.outcome - df.groupby("group_id").outcome.transform("min"))
    ordered = {"shortest_first": df.sort_values(["group_id", "path_len", "robot"]),
               "longest_first": df.assign(k=-df.path_len).sort_values(["group_id", "k", "robot"]),
               "random": df.assign(k=np.random.default_rng(0).random(len(df))).sort_values(["group_id", "k"])}
    confidence = {}
    for name, scorer in scorers.items():
        score = np.concatenate([scorer(g[FEATURES].to_numpy()) for _, g in df.groupby("group_id")])
        d = df.assign(score=score, k=-score)
        confidence[name] = d.groupby("group_id").score.max().mean()
        ordered[name] = d.sort_values(["group_id", "k", "path_len", "robot"])
    rows = []
    for name in [*scorers, "shortest_first", "longest_first", "random"]:
        top = ordered[name].groupby("group_id").head(1)
        precision, recall = top.label.mean(), top.label.sum() / df.label.sum()
        feasible = np.isfinite(top.regret)  # inf: the chosen winner can't be carried out
        rows.append({"ranker": name, "groups": len(top), "agreement": precision, "precision": precision,
                     "recall": recall, "f1": 2 * precision * recall / (precision + recall),
                     "regret": top.regret[feasible].mean(), "infeasible": 1 - feasible.mean(),
                     "confidence": confidence.get(name, np.nan)})
    return rows


def ms_per_decision(rankers, split):
    """Mean ms per decision of each ranker, all timed on the same real decisions (features included)."""
    ms = {name: [] for name in rankers}
    for seed in SPLITS[split][0][:TIMING_SCENARIOS]:
        scn = build_scenario(split, seed)
        log = []
        resolve(scn, shortest_first, log=log)
        for snap, G, cf in log:
            if 2 <= len(G) <= MAX_SIZE:
                for name, rank in rankers.items():
                    start = time.perf_counter()
                    rank(scn, snap, G, cf)
                    ms[name].append((time.perf_counter() - start) * 1000)
    return {name: float(np.mean(v)) for name, v in ms.items()}


if __name__ == "__main__":
    torch.set_num_threads(1)
    train, val, test = (pd.read_csv(f"data/{s}.csv") for s in ("train", "val", "test"))
    scaler = StandardScaler().fit(train[FEATURES].to_numpy())
    mlp = train_mlp(train, val, scaler)
    rf = train_rf(train)
    MODEL_DIR.mkdir(exist_ok=True)
    torch.save(mlp.state_dict(), MODEL_DIR / "mlp.pt")
    joblib.dump(scaler, MODEL_DIR / "scaler.joblib")
    joblib.dump(rf, MODEL_DIR / "rf.joblib")

    scorers = {"MLP": MLPScorer(mlp, scaler), "RF": RFScorer(rf)}
    rankers = {"MLP": MLRanker(scorers["MLP"]), "RF": MLRanker(scorers["RF"]), "shortest_first": shortest_first,
               "longest_first": longest_first, "random": random_rank(0), "expert": expert_rank}
    rows = []
    for split in TEST_SPLITS:
        ms = ms_per_decision(rankers, split)
        rows += [{"split": split, **row, "ms_per_decision": ms[row["ranker"]], "expert_ms_per_decision": ms["expert"]}
                 for row in grade(test[test.split == split], scorers)]
    metrics = pd.DataFrame(rows)
    metrics["speedup_vs_expert"] = metrics.expert_ms_per_decision / metrics.ms_per_decision
    Path("results").mkdir(exist_ok=True)
    metrics.to_csv("results/ml_metrics.csv", index=False)
    importance = pd.DataFrame({"feature": FEATURES, "importance": rf.feature_importances_})
    importance.sort_values("importance", ascending=False).to_csv("results/feature_importance.csv", index=False)
    print(metrics.drop(columns=["precision", "expert_ms_per_decision"]).round(3).to_string(index=False))
    print("\nTop RF features:", ", ".join(importance.nlargest(6, "importance").feature))
