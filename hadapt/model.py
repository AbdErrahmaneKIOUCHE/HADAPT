"""Isolation-Forest detector of anomalous graphs (paper, Section 3.2).

The forest is trained on histograms of benign training graphs. Its anomaly
score is -score_samples (higher = more anomalous). A graph is flagged when its
score reaches the decision threshold:

  * "contamination" (original code): the threshold of the Isolation Forest
    itself, i.e. the quantile of the training scores given by `contamination`.
    (The original script also tried to tune a threshold on validation graphs
    that were all benign; because of an indentation error the tuned value was
    always 0, which is exactly this threshold.)
  * "validation_quantile": the (1 - target_fpr) quantile of the scores of
    benign training graphs held out from the forest.

Options (off by default, as in the original code):
  * train_on_prefixes: the paper initialises the forest with benign graphs
    "at all stages of their evolution"; the forest is then also trained on
    the histograms of every training graph after each `prefix_every` edges,
    which helps scoring graphs that are still growing.
  * normalize: L1/L2 normalisation of the histograms (the paper compares
    graphs with the cosine similarity of their histograms).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
from sklearn.ensemble import IsolationForest


def normalize(X: np.ndarray, kind: str) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if kind == "none":
        return X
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


def fit_detector(
    train_vectors: np.ndarray,
    prefix_vectors: Optional[Sequence[np.ndarray]] = None,
    *,
    n_estimators: int = 100,
    max_samples="auto",
    contamination: float = 0.2,
    validation_fraction: float = 0.2,
    threshold: str = "contamination",
    target_fpr: float = 0.05,
    normalize_kind: str = "none",
    seed: int = 0,
) -> Detector:
    """`train_vectors[i]` is the final histogram of training graph i and
    `prefix_vectors[i]` (optional) the histograms of its prefixes."""
    rng = np.random.default_rng(seed)
    n = train_vectors.shape[0]
    n_val = int(round(validation_fraction * n)) if n > 1 else 0
    perm = rng.permutation(n)
    val_idx, fit_idx = np.sort(perm[:n_val]), np.sort(perm[n_val:])

    fit_rows: List[np.ndarray] = [train_vectors[fit_idx]]
    if prefix_vectors is not None:
        fit_rows += [prefix_vectors[i] for i in fit_idx if len(prefix_vectors[i])]
    X_fit = np.vstack(fit_rows)
    forest = IsolationForest(
        n_estimators=n_estimators,
        max_samples=max_samples,
        contamination=contamination,
        random_state=int(rng.integers(2**31 - 1)),
    ).fit(normalize(X_fit, normalize_kind))
    det = Detector(forest, normalize_kind, threshold=float(-forest.offset_))

    info: Dict[str, object] = {"n_fit_graphs": int(fit_idx.size), "n_fit_vectors": int(X_fit.shape[0]),
                               "n_validation_graphs": int(val_idx.size)}
    if val_idx.size:
        val_scores = det.score(train_vectors[val_idx])
        if threshold == "validation_quantile":
            det.threshold = float(np.quantile(val_scores, 1 - target_fpr))
        info["validation_fpr"] = float(np.mean(val_scores >= det.threshold))
    elif threshold == "validation_quantile":
        raise ValueError("threshold = validation_quantile needs model.validation_fraction > 0")
    info["threshold"] = det.threshold
    info["threshold_mode"] = threshold
    det.info = info
    return det
