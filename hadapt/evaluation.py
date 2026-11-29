"""Metrics (paper, Section 4): attacks are the positive class.

FPR, FNR, precision (PR), recall, F1, balanced accuracy (BACC), average
precision (AP) and area under the ROC curve (AUC), computed on the test graphs
that have started to arrive (streaming) or on complete graphs (static).
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

METRICS = ["fpr", "fnr", "precision", "recall", "f1", "bacc", "ap", "auc"]


def _ratio(a: float, b: float) -> float:
    return a / b if b > 0 else math.nan


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, score: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(bool)
    y_pred = np.asarray(y_pred).astype(bool)
    tp = int(np.sum(y_true & y_pred))
    fp = int(np.sum(~y_true & y_pred))
    tn = int(np.sum(~y_true & ~y_pred))
    fn = int(np.sum(y_true & ~y_pred))
    fpr, fnr = _ratio(fp, fp + tn), _ratio(fn, fn + tp)
    both = 0 < y_true.sum() < y_true.size
    return {
        "n_graphs": int(y_true.size),
        "n_attack": int(y_true.sum()),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "fpr": fpr,
        "fnr": fnr,
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fn > 0 else math.nan,
        "bacc": 1 - (fpr + fnr) / 2,
        "ap": float(average_precision_score(y_true, score)) if both else math.nan,
        "auc": float(roc_auc_score(y_true, score)) if both else math.nan,
    }


def write_csv(rows: List[Dict[str, object]], path: Path) -> None:
    if not rows:
        return
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def mean_metrics(rows: List[Dict[str, float]]) -> Dict[str, float]:
    out = {}
    for m in METRICS:
        v = np.array([r[m] for r in rows], dtype=float)
        v = v[~np.isnan(v)]
        out[m] = float(v.mean()) if v.size else math.nan
    return out
