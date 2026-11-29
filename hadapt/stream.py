"""Simulation of the edge stream and of the state of every graph along it.

Test graphs arrive in groups (all at once by default, as in the original code;
groups of 50 graphs in the StreamSpot/LEADS protocol). Inside a group, the next
edge is taken from a graph drawn uniformly among the graphs that still have
edges, each graph keeping its own edge order.

Since the embedding of a graph only depends on its own edges, the state of the
stream at a given time is fully described by the number of edges seen of each
graph. `simulate` computes these counts at every snapshot without a Python loop
per edge: between two events (snapshot or exhaustion of a graph) the draws are
i.i.d. uniform over a fixed set of graphs, so they are drawn in blocks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterator, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class StreamLayout:
    edges: np.ndarray  # (S,) number of edges processed at each snapshot
    seen: np.ndarray  # (S, n) edges seen of each graph at each snapshot
    group_starts: List[int]  # edge count at the start of each group
    order: np.ndarray  # arrival order of the graphs (indices)


def simulate(lengths: Sequence[int], group_size: Optional[int], snapshot_every: int,
             rng: np.random.Generator) -> StreamLayout:
    lengths = np.asarray(lengths, dtype=np.int64)
    n = lengths.size
    order = rng.permutation(n)
    order = order[lengths[order] > 0]
    gs = n if not group_size else int(group_size)
    seen = np.zeros(n, dtype=np.int64)
    snaps: List[np.ndarray] = []
    snap_edges: List[int] = []
    group_starts: List[int] = []
    t = 0
    for start in range(0, order.size, gs):
        group_starts.append(t)
        active = list(order[start:start + gs])
        while active:
            act = np.asarray(active)
            remaining = lengths[act] - seen[act]
            block = snapshot_every - t % snapshot_every
            draws = rng.integers(len(active), size=block)
            # first draw at which a graph receives its last edge
            idx = np.argsort(draws, kind="stable")
            counts = np.bincount(draws, minlength=len(active))
            first = np.concatenate([[0], np.cumsum(counts)[:-1]])
            full = np.flatnonzero(counts >= remaining)
            stop = block
            if full.size:
                stop = int(idx[first[full] + remaining[full] - 1].min()) + 1
            seen[act] += np.bincount(draws[:stop], minlength=len(active))
            t += stop
            exhausted = seen[act] >= lengths[act]
            if exhausted.any():
                active = [g for g, e in zip(active, exhausted) if not e]
            if t % snapshot_every == 0:
                snaps.append(seen.copy())
                snap_edges.append(t)
    if not snap_edges or snap_edges[-1] != t:
        snaps.append(seen.copy())
        snap_edges.append(t)
    return StreamLayout(np.asarray(snap_edges, dtype=np.int64), np.vstack(snaps), group_starts, order)


def snapshot_vectors(buckets: Sequence[np.ndarray], windows_after: Callable[[np.ndarray], np.ndarray],
                     seen: np.ndarray, M: int, block: int = 256) -> Iterator[Tuple[int, np.ndarray]]:
    """Yields (first snapshot index, X) where X[s, g] is the histogram z_G of
    graph g at snapshot first + s, for blocks of snapshots. `windows_after(n)`
    gives the number of complete windows of a graph after n edges."""
    S, n = seen.shape
    base = np.zeros((n, M), dtype=np.float64)
    done = np.zeros(n, dtype=np.int64)  # windows already accumulated in `base`
    for s0 in range(0, S, block):
        s1 = min(S, s0 + block)
        chunks = np.asarray(windows_after(seen[s0:s1]), dtype=np.int64)
        out = np.empty((s1 - s0, n, M), dtype=np.float64)
        for g in range(n):
            mg = chunks[:, g]
            lo, hi = done[g], int(mg[-1])
            if hi > lo:
                b = buckets[g][lo:hi]
                # snapshot (in the block) at which each new window becomes visible
                at = np.searchsorted(mg, np.arange(lo, hi), side="right")
                inc = np.bincount(at * M + b, minlength=(s1 - s0) * M).reshape(s1 - s0, M).cumsum(axis=0)
                out[:, g, :] = base[g] + inc
                base[g] += inc[-1]
                done[g] = hi
            else:
                out[:, g, :] = base[g]
        yield s0, out
