import json
import pickle

import numpy as np
import yaml

from hadapt.config import apply_override, load_config
from hadapt.embedding import histogram
from hadapt.evaluation import StreamTracker, prefix_auc
from hadapt.model import fit_detector
from hadapt.pipeline import run_experiment
from hadapt.stages import StagewiseDetector, quantize, stages


def write_config(tmp_path, edges, classes, *overrides):
    cfg = {
        "name": "synthetic",
        "dataset": {"edges": str(edges), "classes": classes},
        "experiment": {"tau": 0.5, "seed": 3},
        "stream": {"snapshot_every": 500},
        "model": {"num_devs": 1.5, "n_estimators": 50},  # num_devs as in configs/synthetic.yaml
        "stagewise": {"enabled": True, "workers": 1},
        "evaluation": {"plot": False},
    }
    for o in overrides:
        apply_override(cfg, o)
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_stage_grid():
    assert stages(32).tolist() == [1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 13, 16, 19, 23, 27, 32]
    assert stages(31).tolist()[-1] == 27 and stages(1).tolist() == [1]
    g = stages(10**6)
    assert np.all(np.diff(g) > 0) and g[-1] <= 10**6 and g[-1] * 2 ** 0.25 > 10**6 - 1
    assert stages(10**6, per_doubling=1).tolist() == [2**i for i in range(20)]
    assert quantize([1, 9, 1000, 1024], g).tolist() == [1, 8, 861, 1024]


def test_identical_references_raise_no_alarm():
    """When all reference histograms of a stage are equal, the forest gives every input the threshold score: no
    alarm (strict inequality), as for the first edges of all StreamSpot graphs."""
    X = np.tile(np.arange(8.0), (20, 1))
    det = fit_detector(X, None, n_estimators=50, seed=0)
    sw = StagewiseDetector(np.array([1]), [det])
    assert abs(sw.score(1, X[:1])[0] - det.threshold) < 1e-12 and abs(det.threshold - 0.5) < 1e-12
    assert not sw.predict(1, np.vstack([X[:1], X[:1] + 1.0])).any()


def test_stream_tracker():
    y = np.array([0, 0, 1])
    lengths = np.array([10, 4, 5])
    tr = StreamTracker(y, lengths)
    seen = [[2, 1, 0], [4, 3, 3], [6, 4, 5], [10, 4, 5]]
    alarms = [[0, 1, 0], [0, 0, 1], [0, 1, 1], [0, 0, 0]]
    rows = [{"auc": a, "fpr": f} for a, f in ((0.5, 0.5), (1.0, 0.0), (0.9, 0.5), (0.8, 0.0))]
    for s in range(4):
        tr.add(10 * (s + 1), np.array(seen[s]), {**{m: np.nan for m in ("fnr", "precision", "recall", "f1", "bacc",
                                                                         "ap")}, **rows[s]}, np.array(alarms[s]))
    out = tr.summary()
    assert out["first_attack_complete_edges"] == 30 and out["snapshots_before_first_attack_complete"] == 2
    assert out["mean_before_first_attack_complete"]["auc"] == 0.75
    assert out["benign_ever_alarmed"] == 0.5  # graph 1, alarmed at snapshot 0 (1 edge seen)
    assert out["attacks_detected"] == 1.0 and out["detection_delay_edges_median"] == 3
    assert abs(out["detection_delay_fraction_median"] - 0.6) < 1e-12
    # growing benign graphs: s0 {0, 1} -> 1/2, s1 {0, 1} -> 0, s2 {0} (graph 1 complete) -> 0, s3 none
    assert abs(out["growing_benign_fpr"] - 1 / 6) < 1e-12


def test_prefix_auc_keys():
    prefix = {str(q): {"auc": q / 1e5} for q in stages(24018)}
    assert prefix_auc(prefix) == {"5000": 0.04871, "10000": 0.09742, "15000": 0.13777, "20000": 0.19484}
    assert prefix_auc({str(q): {"auc": 1.0} for q in stages(3000)}) == {}


def test_stagewise_run(synthetic, tmp_path):
    edges, classes = synthetic
    out = []
    for name, workers in (("a", 1), ("b", 2)):
        s = run_experiment(load_config(write_config(tmp_path, edges, classes, f"stagewise.workers={workers}")),
                           tmp_path / name, echo=False)
        out.append(s)
    a, b = out
    assert (tmp_path / "a" / "metrics.csv").read_text() == (tmp_path / "b" / "metrics.csv").read_text()
    assert a["stream"] == b["stream"] and a["prefix"] == b["prefix"]
    assert a["stagewise"]["enabled"] and a["stagewise"]["num_stage_models"] > 10
    assert a["prefix"] and a["stream"]["attacks_detected"] > 0.5

    # the complete graphs are scored by the complete-graph detector: same static results as the original mode
    s_orig = run_experiment(load_config(write_config(tmp_path, edges, classes, "stagewise.enabled=false")),
                            tmp_path / "orig", echo=False)
    assert s_orig["static"] == a["static"]
    assert not s_orig["stagewise"]["enabled"] and s_orig["stream"] and s_orig["prefix"]

    # at the end of the stream, a graph is scored by the detector of its last stage on its histogram at that stage
    with open(tmp_path / "a" / "stage_models.pkl", "rb") as fh:
        saved = pickle.load(fh)
    sw, hasher = saved["stagewise"], saved["hasher"]
    with open(tmp_path / "a" / "model.pkl", "rb") as fh:
        assert pickle.load(fh)["detector"].threshold == sw.detectors[-1].threshold
    from hadapt.data import load_edges
    from hadapt.embedding import graph_buckets, label_code

    es = load_edges(edges)
    codes = np.array([label_code(lbl) for lbl in es.labels], dtype=np.uint64)
    import csv

    with open(tmp_path / "a" / "final_scores.csv") as fh:
        final = list(csv.DictReader(fh))
    grid = stages(max(int(r["n_edges"]) for r in final))
    for r in final[::7]:
        g, L = int(r["gid"]), int(r["n_edges"])
        q = int(quantize(L, grid))
        x = histogram(graph_buckets(es.graph(g), codes, hasher), hasher, q)[None, :]
        assert abs(sw.score(q, x)[0] - float(r["score"])) < 1e-5
        assert int(r["anomaly"]) == int(sw.predict(q, x)[0])

    # replay: at every snapshot, a started graph with n edges seen is judged by the detector of the largest stage
    # q <= n on its histogram after exactly q edges (no look-ahead to the next stage)
    from hadapt.pipeline import RNG_STREAM
    from hadapt.stream import simulate

    with open(tmp_path / "a" / "config.yaml") as fh:
        run_cfg = yaml.safe_load(fh)
    with open(tmp_path / "a" / "metrics.csv") as fh:
        snap_rows = list(csv.DictReader(fh))
    lengths = np.array([int(r["n_edges"]) for r in final])
    y = np.array([int(r["attack"]) for r in final], dtype=bool)
    layout = simulate(lengths, run_cfg["stream"]["group_size"], int(run_cfg["stream"]["snapshot_every"]),
                      np.random.default_rng([int(run_cfg["experiment"]["seed"]), RNG_STREAM]))
    assert [int(r["edges"]) for r in snap_rows] == layout.edges.tolist()
    graph_bk = [graph_buckets(es.graph(int(r["gid"])), codes, hasher) for r in final]
    decided = {}  # (graph, stage) -> alarm
    tracker = StreamTracker(y, lengths)
    for s, seen in enumerate(layout.seen):
        started = seen > 0
        qs = quantize(np.maximum(seen, 1), grid)
        alarms = np.zeros(len(final), dtype=bool)
        for i in np.flatnonzero(started):
            key = (i, int(qs[i]))
            if key not in decided:
                decided[key] = bool(sw.predict(key[1], histogram(graph_bk[i], hasher, key[1])[None, :])[0])
            alarms[i] = decided[key]
        for col, val in (("tp", alarms & y), ("fp", alarms & ~y), ("tn", ~alarms & ~y), ("fn", ~alarms & y)):
            assert int(snap_rows[s][col]) == int(np.sum(val & started)), (s, col)
        tracker.add(int(layout.edges[s]), seen, {}, alarms)
    assert [int(r["first_alarm_edges"]) for r in final] == tracker.first_alarm_edges.tolist()
    with open(tmp_path / "a" / "summary.json") as fh:
        assert json.load(fh)["experiment"]["stagewise"] is True


def test_stagewise_rejects_training_prefixes(synthetic, tmp_path):
    edges, classes = synthetic
    import pytest

    with pytest.raises(ValueError):
        load_config(write_config(tmp_path, edges, classes, "model.train_on_prefixes=true"))


def test_static_run_first_alarm(synthetic, tmp_path):
    """Without replay a graph is scored once, complete: a flagged graph is first flagged after all its edges."""
    edges, classes = synthetic
    run_experiment(load_config(write_config(tmp_path, edges, classes, "stream.enabled=false")), tmp_path / "s",
                   echo=False)
    import csv

    with open(tmp_path / "s" / "final_scores.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert any(r["anomaly"] == "1" for r in rows)
    for r in rows:
        assert int(r["first_alarm_edges"]) == (int(r["n_edges"]) if r["anomaly"] == "1" else -1)
