import numpy as np

from hadapt.embedding import histogram
from hadapt.stream import simulate, snapshot_vectors


def test_layout_is_consistent():
    lengths = [5, 0, 17, 3, 40, 12]
    lay = simulate(lengths, group_size=None, snapshot_every=7, rng=np.random.default_rng(0))
    assert lay.edges[-1] == sum(lengths)
    assert np.array_equal(lay.seen[-1], lengths)
    assert all(e % 7 == 0 for e in lay.edges[:-1])
    assert np.all(np.diff(lay.seen, axis=0) >= 0)
    assert np.array_equal(lay.seen.sum(axis=1), lay.edges)


def test_groups_arrive_one_after_the_other():
    lengths = [10] * 6
    lay = simulate(lengths, group_size=2, snapshot_every=1, rng=np.random.default_rng(1))
    assert lay.group_starts == [0, 20, 40]
    first = lay.order[:2]
    at20 = lay.seen[19]  # after 20 edges, the first group is complete and nothing else started
    assert set(np.flatnonzero(at20 == 10)) == set(first) and at20.sum() == 20


def test_same_seed_same_stream():
    a = simulate([30, 12, 50], None, 5, np.random.default_rng(7))
    b = simulate([30, 12, 50], None, 5, np.random.default_rng(7))
    assert np.array_equal(a.seen, b.seen)


def test_next_graph_is_uniform_among_active_graphs():
    """With lengths (1, 3), graph 1 finishes first only if its 3 edges are drawn
    before the single edge of graph 0: probability (1/2)^3 = 0.125."""
    rng = np.random.default_rng(123)
    trials, wins = 4000, 0
    for _ in range(trials):
        lay = simulate([1, 3], None, 1, rng)
        wins += int(lay.seen[2, 1] == 3)  # after 3 edges, graph 1 is complete
    assert abs(wins / trials - 0.125) < 0.02


def test_snapshot_vectors_match_direct_histograms():
    rng = np.random.default_rng(0)
    c, M = 3, 6
    lengths = [40, 7, 25, 2]
    buckets = [rng.integers(M, size=n // c) for n in lengths]
    lay = simulate(lengths, None, 4, rng)
    got = np.concatenate([X for _, X in snapshot_vectors(buckets, c, lay.seen, M, block=5)])
    for s in range(lay.seen.shape[0]):
        for g in range(len(lengths)):
            np.testing.assert_array_equal(got[s, g], histogram(buckets[g], M, lay.seen[s, g], c))
