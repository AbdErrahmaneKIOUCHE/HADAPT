"""Stage-wise (size-conditional) detection of growing graphs.

The detector of :mod:`hadapt.model` is trained on complete benign graphs. In a stream, a graph is scored while it
is still growing, and a partial graph does not look like any complete graph, whatever its activity: in a replay of
StreamSpot nearly every benign graph is flagged before it is complete. Stage-wise detection only compares graphs of
similar sizes:

* the stages are the log-spaced numbers of edges ``stages()``: round(2^(i/4)) for i = 0, 1, ..., i.e. 1, 2, 3, 4,
  5, 6, 7, 8, 10, 11, 13, 16, 19, 23, 27, 32, ... (4 stages per doubling, ``per_doubling``);
* the reference set of stage q holds one histogram per benign training graph g: g after min(q, |E_g|) edges;
* every stage has its own detector, trained on its reference set with the settings of the run (Isolation Forest,
  normalisation, threshold rule; the Cantelli threshold is computed on out-of-fold scores of that stage);
* a test graph is scored when its number of edges n reaches a stage q: its histogram after exactly q edges is
  scored by the detector of stage q, and the graph is flagged when its score is above the threshold of that stage
  by more than ``TOLERANCE`` (1e-9). When every reference histogram of a stage is the same (e.g. the first edges of
  all StreamSpot graphs), no tree of the forest can split: every input gets the score 1/2, which is also the
  threshold, up to floating-point rounding, and must not raise an alarm. Between two stages, the graph keeps its
  last score and decision (a graph is re-scored every ~19 % of growth).

Let q_last be the first stage >= the length of the longest training graph. From q_last on, every reference
histogram is a complete graph, so the detector of every stage q >= q_last is the original detector, trained on the
complete training graphs; it is not refitted.
"""

from __future__ import annotations

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .embedding import Hasher, prefix_histograms
from .model import Detector, fit_detector

__all__ = ["stages", "quantize", "StagewiseDetector", "fit_stagewise", "stage_histograms", "TOLERANCE"]

#: A score must exceed the threshold of its stage by more than this to raise an alarm (rounding of equal scores).
TOLERANCE = 1e-9


def stages(max_n: int, per_doubling: int = 4) -> np.ndarray:
    """Distinct stages round(2^(i / per_doubling)) <= max_n, from 1."""
    i = np.arange(0, int(np.floor(per_doubling * np.log2(max(1, int(max_n))))) + 2)
    q = np.unique(np.round(2.0 ** (i / per_doubling)).astype(np.int64))
    return q[q <= max_n]


def quantize(n, grid: np.ndarray) -> np.ndarray:
    """Largest stage of `grid` <= n (n >= 1)."""
    idx = np.searchsorted(grid, np.asarray(n), side="right") - 1
    return grid[np.maximum(idx, 0)]


def _grid_through(n: int, per_doubling: int) -> np.ndarray:
    """Stages up to and including the first stage >= n."""
    grid = stages(max(1, 2 * int(n)), per_doubling)
    return grid[: int(np.searchsorted(grid, n, side="left")) + 1]


@dataclass
class StagewiseDetector:
    """One :class:`Detector` per stage; ``detectors[-1]`` (stage q_last) is the complete-graph detector."""

    stage_list: np.ndarray  # stages with a detector, increasing; the last one is q_last
    detectors: List[Detector]
    per_doubling: int = 4
    info: Dict[str, Any] = field(default_factory=dict)

    @property
    def q_last(self) -> int:
        return int(self.stage_list[-1])

    def grid(self, max_n: int) -> np.ndarray:
        """Evaluation stages up to max_n (beyond q_last they keep the grid but share the last detector)."""
        return stages(max_n, self.per_doubling)

    def detector(self, q: int) -> Detector:
        i = min(int(np.searchsorted(self.stage_list, int(q), side="left")), self.stage_list.size - 1)
        if int(q) < self.q_last and self.stage_list[i] != int(q):
            raise ValueError(f"{q} is not a stage of the grid")
        return self.detectors[i]

    def score(self, q: int, X: np.ndarray) -> np.ndarray:
        """Scores of histograms taken after exactly q edges (q a stage)."""
        return self.detector(q).score(X)

    def threshold(self, q: int) -> float:
        return float(self.detector(q).threshold)

    def alarm(self, q: int, scores: np.ndarray) -> np.ndarray:
        """Decisions for scores of stage q."""
        return np.asarray(scores) > self.threshold(q) + TOLERANCE

    def predict(self, q: int, X: np.ndarray) -> np.ndarray:
        return self.alarm(q, self.score(q, X))

    def is_stage(self, n: int) -> bool:
        """Whether a graph that has just received its n-th edge must be re-scored."""
        grid = stages(n, self.per_doubling)
        return grid.size > 0 and int(grid[-1]) == int(n)


def stage_histograms(buckets: np.ndarray, hasher: Hasher, length: int, grid: np.ndarray,
                     complete: bool = False) -> np.ndarray:
    """Histograms of a graph after min(q, length) edges for every q of `grid` (rows aligned with `grid`)."""
    n = np.minimum(np.asarray(grid, dtype=np.int64), int(length))
    uniq, inv = np.unique(n, return_inverse=True)
    return prefix_histograms(buckets, hasher, uniq)[inv]


def _fit_one(args) -> Detector:
    X, kwargs = args
    return fit_detector(X, None, **kwargs)


def fit_stagewise(complete: Detector, train_buckets: Sequence[np.ndarray], train_lengths: Sequence[int],
                  hasher: Hasher, fit_kwargs: Dict[str, Any], per_doubling: int = 4, workers: int = 0
                  ) -> StagewiseDetector:
    """Fits the detector of every stage < q_last on the training graphs truncated to that stage.

    `complete` is the detector trained on the complete training graphs (used for q >= q_last); `fit_kwargs` are the
    keyword arguments of :func:`hadapt.model.fit_detector` used for it (same seed for every stage). Stages are
    independent and fitted by `workers` processes (0: one per CPU); the result does not depend on `workers`.
    """
    lengths = np.asarray(train_lengths, dtype=np.int64)
    grid = _grid_through(int(lengths.max()), per_doubling)
    per_graph = [stage_histograms(b, hasher, L, grid[:-1]) for b, L in zip(train_buckets, lengths)]
    jobs = [(np.vstack([h[j] for h in per_graph]), dict(fit_kwargs)) for j in range(grid.size - 1)]
    workers = (os.cpu_count() or 1) if workers <= 0 else int(workers)
    if workers > 1 and len(jobs) > 1:
        ctx = multiprocessing.get_context("fork" if "fork" in multiprocessing.get_all_start_methods() else None)
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=ctx) as pool:
            dets = list(pool.map(_fit_one, jobs))
    else:
        dets = [_fit_one(j) for j in jobs]
    info = {"q_last": int(grid[-1]), "num_stage_models": len(dets) + 1,
            "thresholds": {int(q): float(d.threshold) for q, d in zip(grid, dets + [complete])}}
    return StagewiseDetector(stage_list=grid, detectors=dets + [complete], per_doubling=int(per_doubling), info=info)
