"""The vectorised embedding must equal the edge-by-edge algorithm and the original code."""

import numpy as np
import pytest

from hadapt.data import load_edges
from hadapt.embedding import Hasher, OnlineEmbedder, edge_codes, graph_buckets, histogram, label_code, prefix_histograms


# ---- the original HADAPT.py functions, verbatim --------------------------------
def universal_hash(x, a=123456789, b=987654321, p=2**31 - 1, m=4):
    return (a * x + b) % p % m


def str_to_int(s):
    return int.from_bytes(s.encode(), "little")


def original_histogram(rows, M, k):
    """Embedding loop of the original train()/test() for one graph."""
    v = np.zeros(M)
    prev, string = None, ""
    for src, st, dst, dt, et in rows:
        if prev is None:
            enc = 0
        elif src != prev[0] and dst != prev[1]:
            enc = 2
        elif src != prev[0] or dst != prev[1]:
            enc = 1
        else:
            enc = 0
        string += str(enc) + st + dt + et
        if len(string) >= k:
            v[universal_hash(str_to_int(string[:k]), m=M)] += 1
            string = ""
        prev = (src, dst)
    return v


def test_edge_codes():
    src = np.array([1, 1, 1, 2, 3, 3])
    dst = np.array([5, 5, 6, 7, 7, 7])
    assert edge_codes(src, dst).tolist() == [0, 0, 1, 2, 1, 0]


@pytest.mark.parametrize("M,k", [(25, 20), (128, 4), (40, 10), (7, 3)])
def test_legacy_hash_reproduces_original_code(synthetic, M, k):
    path, _ = synthetic
    es = load_edges(path)
    hasher = Hasher(k, M, "legacy", window="tumbling")
    codes = np.array([label_code(lbl) for lbl in es.labels], dtype=np.uint64)
    for gid in es.gids[:8]:
        ours = histogram(graph_buckets(es.graph(gid), codes, hasher), hasher)
        np.testing.assert_array_equal(ours, original_histogram(es.rows(gid), M, k))


@pytest.mark.parametrize("window", ["sliding", "tumbling"])
@pytest.mark.parametrize("kind", ["polynomial", "legacy"])
@pytest.mark.parametrize("k", [20, 9])
def test_online_embedder_equals_vectorised(synthetic, kind, k, window):
    path, _ = synthetic
    es = load_edges(path)
    hasher = Hasher(k, 25, kind, seed=11, window=window)
    codes = np.array([label_code(lbl) for lbl in es.labels], dtype=np.uint64)
    online = OnlineEmbedder(hasher)
    # interleave the edges of a few graphs
    streams = {int(g): list(es.rows(g)) for g in es.gids[:5]}
    pos = {g: 0 for g in streams}
    rng = np.random.default_rng(0)
    while pos:
        g = list(pos)[rng.integers(len(pos))]
        online.add_edge(g, *streams[g][pos[g]])
        pos[g] += 1
        n = pos[g]
        if n % 37 == 0 or n == len(streams[g]):  # check prefixes too
            buckets = graph_buckets(es.graph(g), codes, hasher)
            np.testing.assert_array_equal(online.vector(g), histogram(buckets, hasher, n))
        if n == len(streams[g]):
            del pos[g]


def test_polynomial_hash_is_seeded():
    a, b = Hasher(20, 25, seed=1), Hasher(20, 25, seed=2)
    assert a.a != b.a and Hasher(20, 25, seed=1).a == a.a
    sym = np.arange(20, dtype=np.uint64)[None, :] + 97
    assert a.hash_rows(sym)[0] == a.hash_one(sym[0].tolist())


def test_cache_returns_the_same_edges(synthetic, tmp_path):
    path, _ = synthetic
    direct = load_edges(path, [3, 61, 7])
    load_edges(path, cache_dir=tmp_path)  # builds the cache
    cached = load_edges(path, [7, 3, 61, 999], cache_dir=tmp_path)
    assert cached.gids.tolist() == direct.gids.tolist() == [3, 7, 61]
    for k in ("offsets", "src", "dst"):
        assert getattr(cached, k).tolist() == getattr(direct, k).tolist()
    for g in (3, 7, 61):
        assert list(cached.rows(g)) == list(direct.rows(g))


@pytest.mark.parametrize("window", ["sliding", "tumbling"])
def test_prefix_histograms(synthetic, window):
    path, _ = synthetic
    es = load_edges(path, [5])
    hasher = Hasher(20, 64, window=window)
    codes = np.array([label_code(lbl) for lbl in es.labels], dtype=np.uint64)
    b = graph_buckets(es.graph(5), codes, hasher)
    points = [1, 4, 5, 9, 100, 333, es.num_edges(5)]
    got = prefix_histograms(b, hasher, points)
    for row, n in zip(got, points):
        np.testing.assert_array_equal(row, histogram(b, hasher, n))


def test_sliding_windows_count_one_substring_per_edge(synthetic):
    path, _ = synthetic
    es = load_edges(path, [2])
    n = es.num_edges(2)
    codes = np.array([label_code(lbl) for lbl in es.labels], dtype=np.uint64)
    assert graph_buckets(es.graph(2), codes, Hasher(20, 64)).size == n - 4  # windows of 5 edges
    assert graph_buckets(es.graph(2), codes, Hasher(20, 64, window="tumbling")).size == n // 5
