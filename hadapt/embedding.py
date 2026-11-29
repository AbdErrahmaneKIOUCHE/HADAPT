"""Incremental, compact embedding of streaming graphs (paper, Section 3.1).

Every edge e = (u, v) of a graph G is written as four symbols

    w_e = <code> <type(u)> <type(v)> <type(e)>

where the structural/temporal code compares e with the previous edge of G:
    "0"  same source and same destination (the edge is repeated),
    "1"  one endpoint changed (we stay in the same star),
    "2"  both endpoints changed (we move to another star).
The first edge of a graph gets "0". The symbols of consecutive edges are
appended to a buffer; as soon as the buffer holds at least k symbols it is
hashed into one of M buckets, the bucket counter of the histogram z_G is
incremented and the buffer is emptied (Algorithm 1). Each edge therefore costs
O(k) and a graph needs O(M + k) memory.

Two hash functions are available:
  * "polynomial" (paper): h(s) = sum_i c_i a^(n-i) mod p, with a drawn at random
    from the seed, p = 2^31 - 1, bucket = h(s) mod M;
  * "legacy" (original HADAPT.py): the first k characters are read as a
    little-endian integer x and bucket = ((A x + B) mod p) mod M.

Symbols are compared and hashed as atomic labels (character code for one-letter
labels, as in StreamSpot). Because an edge always adds four symbols, a buffer
is hashed every ceil(k / 4) edges, which lets us embed whole graphs (or any of
their prefixes) with vectorised NumPy code; `OnlineEmbedder` is the equivalent
edge-by-edge implementation.
"""

from __future__ import annotations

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
    """Hashes buffers of symbols into M buckets."""

    def __init__(self, k: int, M: int, kind: str = "polynomial", seed: int = 0):
        if kind not in ("polynomial", "legacy"):
            raise ValueError(f"unknown hash {kind!r}")
        self.k, self.M, self.kind = int(k), int(M), kind
        self.edges_per_chunk = -(-self.k // SYMBOLS_PER_EDGE)  # ceil(k / 4)
        self.a = int(np.random.default_rng(seed).integers(1, P)) if kind == "polynomial" else None

    def hash_rows(self, sym: np.ndarray) -> np.ndarray:
        """Hash values (in [0, p)) of each row of a (n, 4 * edges_per_chunk) symbol matrix."""
        sym = sym.astype(np.uint64, copy=False)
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
    """Bucket of every complete buffer of a graph, in order: buffer j is hashed
    when the graph receives its ((j + 1) * edges_per_chunk)-th edge."""
    c = hasher.edges_per_chunk
    n_chunks = graph["src"].size // c
    if n_chunks == 0:
        return np.zeros(0, dtype=np.int64)
    n = n_chunks * c
    sym = np.empty((n, SYMBOLS_PER_EDGE), dtype=np.uint64)
    sym[:, 0] = CODE_SYMBOLS[edge_codes(graph["src"][:n], graph["dst"][:n])]
    sym[:, 1] = type_codes[graph["src_type"][:n]]
    sym[:, 2] = type_codes[graph["dst_type"][:n]]
    sym[:, 3] = type_codes[graph["e_type"][:n]]
    return (hasher.hash_rows(sym.reshape(n_chunks, SYMBOLS_PER_EDGE * c)) % np.uint64(hasher.M)).astype(np.int64)


def histogram(buckets: np.ndarray, M: int, n_edges: Optional[int] = None, edges_per_chunk: int = 1) -> np.ndarray:
    """z_G after the first `n_edges` edges of the graph (all edges if None)."""
    if n_edges is not None:
        buckets = buckets[: n_edges // edges_per_chunk]
    return np.bincount(buckets, minlength=M).astype(np.float64)


class OnlineEmbedder:
    """Edge-by-edge version of the embedding, for deployment on a live stream.

    >>> emb = OnlineEmbedder(Hasher(k=20, M=25))
    >>> z = emb.add_edge("g1", 1, "a", 2, "b", "c")   # returns the current z_G
    """

    def __init__(self, hasher: Hasher):
        self.hasher = hasher
        self._codes: Dict[str, int] = {}
        self._state: Dict[Hashable, list] = {}  # gid -> [prev src, prev dst, buffer, z_G]

    def _code(self, label: str) -> int:
        c = self._codes.get(label)
        if c is None:
            c = self._codes[label] = label_code(label)
        return c

    def add_edge(self, gid: Hashable, src, src_type: str, dst, dst_type: str, e_type: str) -> np.ndarray:
        st = self._state.get(gid)
        if st is None:
            st = self._state[gid] = [src, dst, [], np.zeros(self.hasher.M)]
            code = 0
        else:
            code = int(src != st[0]) + int(dst != st[1])
            st[0], st[1] = src, dst
        buf: List[int] = st[2]
        buf += [int(CODE_SYMBOLS[code]), self._code(src_type), self._code(dst_type), self._code(e_type)]
        if len(buf) >= self.hasher.k:
            st[3][self.hasher.bucket(buf)] += 1
            buf.clear()
        return st[3]

    def vector(self, gid: Hashable) -> np.ndarray:
        st = self._state.get(gid)
        return np.zeros(self.hasher.M) if st is None else st[3]

    def forget(self, gid: Hashable) -> None:
        self._state.pop(gid, None)
