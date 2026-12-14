"""Feature ablation for the learned rankers -> results/feature_ablation.csv.
Run as: python -m scripts.ablate_features   (needs data/ from python -m scripts.make_dataset)

Retrains the RF and the MLP on subsets of the 21 features, with exactly the hyperparameters, seeds and early
stopping of scripts/train.py, and grades every variant's top-1 choice on the two test splits with the same
`grade` function. The "all" variant must reproduce results/ml_metrics.csv; the script checks this."""
import copy

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

from hybrid_mapf.features import FEATURES
from hybrid_mapf.models import MAX_GROUP, MLP, MLPScorer, RFScorer
from scripts.train import TEST_SPLITS, grade

GEOMETRY = ["detour", "cell_degree", "congestion", "nearby"]  # what the conflict cell and its surroundings look like
VARIANTS = {
    "all": FEATURES,
    "no_group_relative": [f for f in FEATURES if not f.endswith("_rel") and f != "path_len_rank"],
    "no_local_geometry": [f for f in FEATURES if f.removesuffix("_rel") not in GEOMETRY],
    "path_length_only": ["path_len", "shortest", "path_len_rel", "path_len_rank"],
}


def padded(df, scaler, cols):
    g = pd.factorize(df.group_id)[0]
    pos = df.groupby("group_id").cumcount().to_numpy()
    X = np.zeros((g.max() + 1, MAX_GROUP, len(cols)), dtype=np.float32)
    y = np.zeros((g.max() + 1, MAX_GROUP), dtype=np.float32)
    mask = np.zeros((g.max() + 1, MAX_GROUP), dtype=bool)
    X[g, pos] = scaler.transform(df[cols].to_numpy())
    y[g, pos] = df.label.to_numpy()
    mask[g, pos] = True
    return torch.tensor(X), torch.tensor(y), torch.tensor(mask)


def agreement(model, X, y, mask):
    model.eval()
    with torch.no_grad():
        pick = model(X).squeeze(-1).masked_fill(~mask, -1e9).argmax(1)
    return y[torch.arange(len(y)), pick].mean().item()


def train_mlp(train, val, scaler, cols):
    """Same loop as scripts/train.py: listwise loss, Adam 1e-3, wd 1e-4, batch 128, patience 10."""
    torch.manual_seed(0)
    Xt, yt, mt = padded(train, scaler, cols)
    Xv, yv, mv = padded(val, scaler, cols)
    model = MLP(d=len(cols))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best, best_state, waited = -1.0, None, 0
    for epoch in range(100):
        model.train()
        for idx in torch.randperm(len(Xt)).split(128):
            logits = model(Xt[idx]).squeeze(-1).masked_fill(~mt[idx], -1e9)
            target = yt[idx] / yt[idx].sum(1, keepdim=True)
            loss = -(target * torch.log_softmax(logits, dim=1)).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        acc = agreement(model, Xv, yv, mv)
        if acc > best:
            best, best_state, waited = acc, copy.deepcopy(model.state_dict()), 0
        else:
            waited += 1
            if waited == 10:
                break
    model.load_state_dict(best_state)
    return model.eval(), best, epoch + 1


def train_rf(train, cols):
    rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=3, class_weight="balanced", random_state=0,
                                n_jobs=-1)
    rf.fit(train[cols].to_numpy(), train.label.to_numpy())
    return rf


def on_columns(scorer, cols):
    """grade() hands every scorer all 21 features; keep only this variant's columns."""
    idx = [FEATURES.index(c) for c in cols]
    return lambda X: scorer(X[:, idx])


if __name__ == "__main__":
    torch.set_num_threads(1)
    train, val, test = (pd.read_csv(f"data/{s}.csv") for s in ("train", "val", "test"))
    rows = []
    for name, cols in VARIANTS.items():
        scaler = StandardScaler().fit(train[cols].to_numpy())
        mlp, val_acc, epochs = train_mlp(train, val, scaler, cols)
        rf = train_rf(train, cols)
        scorers = {"MLP": on_columns(MLPScorer(mlp, scaler), cols), "RF": on_columns(RFScorer(rf), cols)}
        print(f"{name}: {len(cols)} features, MLP val agreement {val_acc:.3f} after {epochs} epochs")
        for split in TEST_SPLITS:
            for r in grade(test[test.split == split], scorers):
                if r["ranker"] in scorers:
                    rows.append({"variant": name, "n_features": len(cols), "split": split, **r})
    out = pd.DataFrame(rows)
    out.to_csv("results/feature_ablation.csv", index=False)
    print(out[["variant", "n_features", "split", "ranker", "agreement", "regret", "infeasible"]].round(3)
          .to_string(index=False))

    # The "all" variant is the shipped model: it must reproduce results/ml_metrics.csv exactly.
    ref = pd.read_csv("results/ml_metrics.csv").set_index(["split", "ranker"])
    mine = out[out.variant == "all"].set_index(["split", "ranker"])
    for col in ("agreement", "regret", "infeasible"):
        assert np.allclose(mine[col], ref.loc[mine.index, col]), f"'all' variant does not reproduce {col}"
    print("check: the 'all' variant reproduces results/ml_metrics.csv")
