"""The learned rankers. An MLP or a Random Forest scores every robot in a conflict group; MLRanker plugs either
into the resolver in place of shortest-first."""
from pathlib import Path

import joblib
import numpy as np
import torch
from torch import nn

from .features import FEATURES, group_features
from .resolver import shortest_first

MODEL_DIR = Path("models")
MAX_GROUP = 8  # the MLP trains on groups padded to this many rows


class MLP(nn.Module):
    """Scores one robot from its features (d -> 64 -> 32 -> 1). A softmax over the group gives priorities."""

    def __init__(self, d=len(FEATURES)):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Dropout(0.1),
                                 nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.1),
                                 nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x)


class MLPScorer:
    """Group rows (raw features) -> priority scores: softmax of the MLP's logits within the group."""

    def __init__(self, mlp, scaler):
        self.mlp = mlp.eval()
        self.mean, self.scale = scaler.mean_, scaler.scale_

    def __call__(self, X):
        x = torch.as_tensor((X - self.mean) / self.scale, dtype=torch.float32)
        with torch.no_grad():
            return torch.softmax(self.mlp(x).squeeze(-1), 0).numpy()


class RFScorer:
    """Group rows (raw features) -> priority scores: the RF's P(best winner), normalised within the group."""

    def __init__(self, rf):
        self.rf = rf

    def __call__(self, X):
        p = self.rf.predict_proba(X)[:, 1]
        return p / p.sum() if p.sum() > 0 else np.full(len(p), 1 / len(p))


class MLRanker:
    """A ranker with shortest_first's signature. The robot the model scores highest wins (ties: shortest-first
    order) and the rest follow in shortest-first order: the action space the expert's labels describe.
    `resolve` times every ranker call, so per-decision ms comes from its stats."""

    def __init__(self, scorer):
        self.scorer = scorer

    def __call__(self, scn, paths, group, conflicts):
        sf = shortest_first(scn, paths, group, conflicts)
        score = dict(zip(sorted(group), self.scorer(group_features(scn, paths, group, conflicts))))
        w = max(sf, key=score.get)
        return [w] + [r for r in sf if r != w]


def load_rankers(folder=MODEL_DIR):
    """{"Hybrid-MLP": ranker, "Hybrid-RF": ranker} from the files scripts/train.py saved."""
    folder = Path(folder)
    mlp = MLP()
    mlp.load_state_dict(torch.load(folder / "mlp.pt"))
    rf = joblib.load(folder / "rf.joblib")
    rf.n_jobs = 1
    return {"Hybrid-MLP": MLRanker(MLPScorer(mlp, joblib.load(folder / "scaler.joblib"))),
            "Hybrid-RF": MLRanker(RFScorer(rf))}
