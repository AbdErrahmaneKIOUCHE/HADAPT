"""Metrics: attacks are the positive class.

FPR, FNR, precision (PR), recall, F1, balanced accuracy (BACC), average
precision (AP) and area under the ROC curve (AUC), computed on the test graphs
that have started to arrive (streaming), on complete graphs (static), or on
the test graphs truncated to the same number of edges (prefix-matched: the
size of a graph cannot reveal its class). `StreamTracker` summarises the
decisions along a stream replay (metrics before the first attack graph is
complete, alarms on growing benign graphs, graphs ever flagged, delays).
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, List, Optional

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


class StreamTracker:
    """Summary of a stream replay beyond the per-snapshot metrics, from the decisions at every snapshot.

    * ``mean_before_first_attack_complete``: mean of the per-snapshot metrics over the snapshots taken before the
      first attack graph is complete (afterwards, complete attack graphs are the shortest graphs of the stream and
      their size alone separates them), with ``first_attack_complete_edges`` the stream position of the first
      snapshot at which an attack graph is complete;
    * ``growing_benign_fpr``: mean over snapshots of the fraction of alarmed graphs among the benign graphs that have
      started but are not complete;
    * ``benign_ever_alarmed`` / ``attacks_detected``: fraction of benign / attack graphs alarmed at one snapshot at
      least;
    * ``detection_delay_edges_median`` / ``detection_delay_fraction_median``: median, over detected attack graphs,
      of the number (fraction) of their edges seen at the first snapshot where they are alarmed.
    """

    def __init__(self, y: np.ndarray, lengths: np.ndarray):
        self.y = np.asarray(y).astype(bool)
        self.lengths = np.asarray(lengths, dtype=np.int64)
        n = self.y.size
        self.ever = np.zeros(n, dtype=bool)
        self.first_alarm_edges = np.full(n, -1, dtype=np.int64)
        self.pre_rows: List[Dict[str, float]] = []
        self.first_attack_complete_edges: Optional[int] = None
        self.growing_fpr: List[float] = []

    def add(self, stream_edges: int, seen: np.ndarray, row: Dict[str, float], alarms: np.ndarray) -> None:
        """`seen`: edges seen of every graph at this snapshot; `alarms`: decision of every graph (any value for the
        graphs not seen yet); `row`: the per-snapshot metrics."""
        seen = np.asarray(seen)
        started = seen > 0
        alarms = np.asarray(alarms).astype(bool) & started
        newly = alarms & ~self.ever
        self.first_alarm_edges[newly] = seen[newly]
        self.ever |= alarms
        complete = seen >= self.lengths
        if self.first_attack_complete_edges is None:
            if (complete & self.y).any():
                self.first_attack_complete_edges = int(stream_edges)
            else:
                self.pre_rows.append(row)
        growing = started & ~complete & ~self.y
        if growing.any():
            self.growing_fpr.append(float(alarms[growing].mean()))

    def summary(self) -> Dict[str, object]:
        y = self.y
        delays = self.first_alarm_edges[y]
        detected = delays >= 0
        frac = delays[detected] / self.lengths[y][detected]
        return {
            "mean_before_first_attack_complete": mean_metrics(self.pre_rows) if self.pre_rows else {},
            "snapshots_before_first_attack_complete": len(self.pre_rows),
            "first_attack_complete_edges": self.first_attack_complete_edges,
            "growing_benign_fpr": float(np.mean(self.growing_fpr)) if self.growing_fpr else math.nan,
            "benign_ever_alarmed": float(self.ever[~y].mean()) if (~y).any() else math.nan,
            "attacks_detected": float(detected.mean()) if y.any() else math.nan,
            "detection_delay_edges_median": float(np.median(delays[detected])) if detected.any() else math.nan,
            "detection_delay_fraction_median": float(np.median(frac)) if detected.any() else math.nan,
        }


PREFIX_KEYS = (5000, 10000, 15000, 20000)


def prefix_stages(prefix: Dict[str, Dict[str, float]], keys=PREFIX_KEYS) -> Dict[str, int]:
    """Stage closest (in log) to each key, for the keys <= 1.1 x the largest stage available (for StreamSpot and 4
    stages per doubling: 4871, 9742, 13777 and 19484 edges)."""
    qs = np.array(sorted(int(q) for q in prefix))
    out = {}
    for k in keys:
        if qs.size and k <= 1.1 * qs.max():
            out[str(k)] = int(qs[np.argmin(np.abs(np.log(qs) - np.log(k)))])
    return out


def prefix_auc(prefix: Dict[str, Dict[str, float]], keys=PREFIX_KEYS) -> Dict[str, float]:
    """AUC at the stage closest (in log) to each key (see `prefix_stages`)."""
    return {k: prefix[str(q)]["auc"] for k, q in prefix_stages(prefix, keys).items()}
