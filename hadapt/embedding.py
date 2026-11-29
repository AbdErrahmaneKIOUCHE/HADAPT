"""Incremental, compact embedding of streaming graphs.

Every edge e = (u, v) of a graph G is written as four symbols

    w_e = <code> <type(u)> <type(v)> <type(e)>

where the structural/temporal code compares e with the previous edge of G:
    "0"  same source and same destination (the edge is repeated),
    "1"  one endpoint changed (we stay in the same star),
    "2"  both endpoints changed (we move to another star).
The first edge of a graph gets "0". The graph is thus a string, and its
substrings of k symbols (the last c = ceil(k / 4) edges) are hashed into one
of M buckets of the histogram z_G:

  * window = "sliding" (default): every edge completes a window made of the last
    c edges, which is hashed (k-shingles, as in text mining). The histogram
    does not depend on how the string is cut, and grows by one per edge;
  * window = "tumbling" (original algorithm): the string is cut into
    consecutive, non-overlapping windows of c edges.

Each edge costs O(k) and a graph needs O(M + k) memory.

Two hash functions are available:
  * "polynomial": h(s) = sum_i c_i a^(n-i) mod p, with a drawn at random from
    the seed, p = 2^31 - 1, bucket = h(s) mod M;
  * "legacy" (original HADAPT.py): the first k characters are read as a
    little-endian integer x and bucket = ((A x + B) mod p) mod M.

Symbols are hashed as atomic labels (character code for one-letter labels, as
in StreamSpot). Because an edge always adds four symbols, whole graphs (or any
of their prefixes) are embedded with vectorised NumPy code; `OnlineEmbedder` is
the equivalent edge-by-edge implementation.
"""

from __future__ import annotations

from collections import deque
from typing import Dict, Hashable, List, Optional, Sequence

import numpy as np

P = 2**31 - 1  # Mersenne prime used by both hash families
SYMBOLS_PER_EDGE = 4
CODE_SYMBOLS = np.array([ord("0"), ord("1"), ord("2")], dtype=np.uint64)
LEGACY_A, LEGACY_B = 123456789, 987654321


def label_code(label: str) -> int:
    """Integer code of a label: its UTF-8 bytes read as a little-endian integer, mod p
    (the character code for one-letter ASCII labels)."""
    return int.from_bytes(str(label).encode("utf-8"), "little") % P


class Hasher:
    """Cuts the symbol string of a graph into windows and hashes them into M buckets."""

    def __init__(self, k: int, M: int, kind: str = "polynomial", seed: int = 0, window: str = "sliding"):
        if kind not in ("polynomial", "legacy"):
            raise ValueError(f"unknown hash {kind!r}")
        if window not in ("sliding", "tumbling"):
            raise ValueError(f"unknown window {window!r}")
        self.k, self.M, self.kind, self.window = int(k), int(M), kind, window
        self.edges_per_window = -(-self.k // SYMBOLS_PER_EDGE)  # c = ceil(k / 4)
        self.a = int(np.random.default_rng(seed).integers(1, P)) if kind == "polynomial" else None

    def windows_after(self, n_edges):
        """Number of complete windows after the first `n_edges` edges of a graph."""
        c = self.edges_per_window
        if self.window == "tumbling":
            return np.asarray(n_edges) // c
        return np.maximum(np.asarray(n_edges) - c + 1, 0)

    def hash_rows(self, sym: np.ndarray) -> np.ndarray:
        """Hash values (in [0, p)) of each row of a (n, 4c) symbol matrix."""
        h = np.zeros(sym.shape[0], dtype=np.uint64)
        if self.kind == "polynomial":  # Horner: h = h * a + c (mod p)
            a = np.uint64(self.a)
            for j in range(sym.shape[1]):
                h = (h * a + sym[:, j]) % np.uint64(P)
        else:  # first k symbols as a little-endian base-256 integer, then (A x + B) mod p
            for j in range(min(self.k, sym.shape[1]) - 1, -1, -1):
                h = (h * np.uint64(256) + sym[:, j]) % np.uint64(P)
            h = (h * np.uint64(LEGACY_A) + np.uint64(LEGACY_B)) % np.uint64(P)
        return h

    def hash_one(self, symbols: Sequence[int]) -> int:
        h = 0
        if self.kind == "polynomial":
            for c in symbols:
                h = (h * self.a + int(c)) % P
        else:
            for c in reversed(list(symbols)[: self.k]):
                h = (h * 256 + int(c)) % P
            h = (LEGACY_A * h + LEGACY_B) % P
        return h

    def bucket(self, symbols: Sequence[int]) -> int:
        return self.hash_one(symbols) % self.M


def edge_codes(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Structural/temporal code (0, 1 or 2) of every edge of a graph."""
    codes = np.zeros(src.size, dtype=np.int64)
    if src.size > 1:
        codes[1:] = (src[1:] != src[:-1]).astype(np.int64) + (dst[1:] != dst[:-1]).astype(np.int64)
    return codes


def graph_buckets(graph: Dict[str, np.ndarray], type_codes: np.ndarray, hasher: Hasher) -> np.ndarray:
    """Bucket of every window of a graph, in the order in which the windows are
    completed (window j is complete once the graph has received the number of
    edges given by `hasher.windows_after`)."""
    c = hasher.edges_per_window
    n = graph["src"].size
    n_windows = int(hasher.windows_after(n))
    if n_windows == 0:
        return np.zeros(0, dtype=np.int32)
    if hasher.window == "tumbling":
        n = n_windows * c
    sym = np.empty((n, SYMBOLS_PER_EDGE), dtype=np.uint64)
    sym[:, 0] = CODE_SYMBOLS[edge_codes(graph["src"][:n], graph["dst"][:n])]
    sym[:, 1] = type_codes[graph["src_type"][:n]]
    sym[:, 2] = type_codes[graph["dst_type"][:n]]
    sym[:, 3] = type_codes[graph["e_type"][:n]]
    width = SYMBOLS_PER_EDGE * c
    if hasher.window == "tumbling":
        rows = sym.reshape(n_windows, width)
    else:
        rows = np.lib.stride_tricks.sliding_window_view(sym.reshape(-1), width)[::SYMBOLS_PER_EDGE]
    return (hasher.hash_rows(rows) % np.uint64(hasher.M)).astype(np.int32)


def histogram(buckets: np.ndarray, hasher: Hasher, n_edges: Optional[int] = None) -> np.ndarray:
    """z_G after the first `n_edges` edges of the graph (all edges if None)."""
    if n_edges is not None:
        buckets = buckets[: int(hasher.windows_after(n_edges))]
    return np.bincount(buckets, minlength=hasher.M).astype(np.float64)


def prefix_histograms(buckets: np.ndarray, hasher: Hasher, n_edges: Sequence[int]) -> np.ndarray:
    """Histograms of a graph after each number of edges of `n_edges` (increasing)."""
    M = hasher.M
    w = np.asarray(hasher.windows_after(np.asarray(n_edges)), dtype=np.int64)
    if w.size == 0:
        return np.zeros((0, M))
    b = buckets[: int(w[-1])]
    at = np.searchsorted(w, np.arange(b.size), side="right")
    return np.bincount(at * M + b, minlength=w.size * M).reshape(w.size, M).cumsum(axis=0).astype(np.float64)


class OnlineEmbedder:
    """Edge-by-edge version of the embedding, for deployment on a live stream.

    >>> emb = OnlineEmbedder(Hasher(k=20, M=512))
    >>> z = emb.add_edge("g1", 1, "a", 2, "b", "c")   # returns the current z_G
    """

    def __init__(self, hasher: Hasher):
        self.hasher = hasher
        self._codes: Dict[str, int] = {}
        self._state: Dict[Hashable, list] = {}  # gid -> [prev src, prev dst, window, z_G]

    def _code(self, label: str) -> int:
        c = self._codes.get(label)
        if c is None:
            c = self._codes[label] = label_code(label)
        return c

    def add_edge(self, gid: Hashable, src, src_type: str, dst, dst_type: str, e_type: str) -> np.ndarray:
        h = self.hasher
        st = self._state.get(gid)
        if st is None:
            win = deque(maxlen=h.edges_per_window) if h.window == "sliding" else []
            st = self._state[gid] = [src, dst, win, np.zeros(h.M)]
            code = 0
        else:
            code = int(src != st[0]) + int(dst != st[1])
            st[0], st[1] = src, dst
        edge = (int(CODE_SYMBOLS[code]), self._code(src_type), self._code(dst_type), self._code(e_type))
        win = st[2]
        if h.window == "sliding":
            win.append(edge)
            if len(win) == h.edges_per_window:
                st[3][h.bucket([s for e in win for s in e])] += 1
        else:
            win.extend(edge)
            if len(win) >= h.k:
                st[3][h.bucket(win)] += 1
                win.clear()
        return st[3]

    def vector(self, gid: Hashable) -> np.ndarray:
        st = self._state.get(gid)
        return np.zeros(self.hasher.M) if st is None else st[3]

    def forget(self, gid: Hashable) -> None:
        self._state.pop(gid, None)
