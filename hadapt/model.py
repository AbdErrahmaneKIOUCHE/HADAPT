"""Isolation-Forest detector of anomalous graphs.

The forest is trained on the histograms of benign training graphs; its anomaly
score is -score_samples (higher = more anomalous). Histograms are first
transformed (`normalize`):

  * "log" (default): log(1 + z) then L2 normalisation. Graphs are compared by
    the cosine of their (damped) histograms, so their size does not matter and a
    few very frequent substrings do not dominate;
  * "l2", "l1": plain normalisation; "none": raw counts (original script).

A graph is flagged when its score reaches the decision threshold:

  * "cantelli" (default): every training graph is scored by a forest that did
    not see it (cv_folds-fold cross-validation); the threshold is
    mean + num_devs * std of these out-of-fold benign scores (by Cantelli's
    inequality, at most 1 / (1 + num_devs^2) = 10 % of benign graphs exceed it,
    usually far fewer). The final forest is then trained on all training graphs;
  * "contamination" (original script): the threshold of the Isolation Forest
    itself, i.e. the quantile of the training scores given by `contamination`;
  * "validation_quantile": the (1 - target_fpr) quantile of the scores of
    benign training graphs held out from the forest (`validation_fraction`).

`train_on_prefixes` also trains the forest on the histograms of every training
graph after every `prefix_every` edges.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
from sklearn.ensemble import IsolationForest

NORMALIZATIONS = ("log", "l2", "l1", "none")
THRESHOLDS = ("cantelli", "contamination", "validation_quantile")


def normalize(X: np.ndarray, kind: str) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if kind == "none":
        return X
    if kind == "log":
        X = np.log1p(X)
        kind = "l2"
    norm = np.abs(X).sum(axis=1, keepdims=True) if kind == "l1" else np.sqrt((X * X).sum(axis=1, keepdims=True))
    return X / np.where(norm > 0, norm, 1.0)


@dataclass
class Detector:
    forest: IsolationForest
    normalize: str
    threshold: float
    info: Dict[str, object] = field(default_factory=dict)

    def score(self, X: np.ndarray) -> np.ndarray:
        """Anomaly score (higher = more anomalous)."""
        X = np.asarray(X)
        if X.shape[0] == 0:
            return np.zeros(0)
        return -self.forest.score_samples(normalize(X, self.normalize))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.score(X) >= self.threshold


def _forest(X: np.ndarray, n_estimators: int, max_samples, contamination, seed: int) -> IsolationForest:
    return IsolationForest(n_estimators=n_estimators, max_samples=max_samples, contamination=contamination,
                           random_state=seed).fit(X)


def fit_detector(
    train_vectors: np.ndarray,
    prefix_vectors: Optional[Sequence[np.ndarray]] = None,
    *,
    n_estimators: int = 200,
    max_samples="auto",
    contamination="auto",
    threshold: str = "cantelli",
    num_devs: float = 3.0,
    cv_folds: int = 5,
    validation_fraction: float = 0.0,
    target_fpr: float = 0.05,
    normalize_kind: str = "log",
    seed: int = 0,
) -> Detector:
    """`train_vectors[i]` is the final histogram of benign training graph i and
    `prefix_vectors[i]` (optional) the histograms of its prefixes."""
    if threshold not in THRESHOLDS:
        raise ValueError(f"unknown threshold {threshold!r}")
    if normalize_kind not in NORMALIZATIONS:
        raise ValueError(f"unknown normalisation {normalize_kind!r}")
    rng = np.random.default_rng(seed)
    n = train_vectors.shape[0]
    n_val = int(round(validation_fraction * n)) if n > 1 else 0
    perm = rng.permutation(n)
    val_idx, fit_idx = np.sort(perm[:n_val]), np.sort(perm[n_val:])

    def rows(idx) -> np.ndarray:
        parts: List[np.ndarray] = [train_vectors[idx]]
        if prefix_vectors is not None:
            parts += [prefix_vectors[i] for i in idx if len(prefix_vectors[i])]
        return normalize(np.vstack(parts), normalize_kind)

    forest_seed = int(rng.integers(2**31 - 1))
    X_fit = rows(fit_idx)
    forest = _forest(X_fit, n_estimators, max_samples, contamination, forest_seed)
    det = Detector(forest, normalize_kind, threshold=float(-forest.offset_))
    info: Dict[str, object] = {"n_fit_graphs": int(fit_idx.size), "n_fit_vectors": int(X_fit.shape[0]),
                               "n_validation_graphs": int(val_idx.size), "threshold_mode": threshold}

    if threshold == "cantelli":
        folds = min(cv_folds, fit_idx.size)
        if folds < 2:
            raise ValueError("threshold = cantelli needs at least 2 training graphs")
        oof = np.empty(fit_idx.size)
        order = rng.permutation(fit_idx.size)
        for f in range(folds):
            held = order[f::folds]
            kept = np.setdiff1d(order, held)
            m = _forest(rows(fit_idx[kept]), n_estimators, max_samples, contamination, forest_seed + 1 + f)
            oof[held] = -m.score_samples(normalize(train_vectors[fit_idx[held]], normalize_kind))
        det.threshold = float(oof.mean() + num_devs * oof.std())
        info["oof_fpr"] = float(np.mean(oof >= det.threshold))
    elif threshold == "validation_quantile":
        if val_idx.size == 0:
            raise ValueError("threshold = validation_quantile needs model.validation_fraction > 0")
        det.threshold = float(np.quantile(det.score(train_vectors[val_idx]), 1 - target_fpr))
    if val_idx.size:
        info["validation_fpr"] = float(np.mean(det.score(train_vectors[val_idx]) >= det.threshold))
    info["threshold"] = det.threshold
    det.info = info
    return det
