import json

import yaml

from hadapt.config import Dataset, apply_override, load_config, parse_gids
from hadapt.pipeline import run_experiment
from hadapt.splits import make_split


def write_config(tmp_path, edges, classes, *overrides):
    cfg = {
        "name": "synthetic",
        "dataset": {"edges": str(edges), "classes": classes},
        "experiment": {"tau": 0.5, "seed": 3},
        "stream": {"snapshot_every": 500},
        "evaluation": {"plot": False},
    }
    for o in overrides:
        apply_override(cfg, o)
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_parse_gids():
    assert parse_gids("0-3, 7,9-10") == [0, 1, 2, 3, 7, 9, 10]


def test_split(synthetic, tmp_path):
    edges, classes = synthetic
    cfg = load_config(write_config(tmp_path, edges, classes, "experiment.tuning_fraction=0.25",
                                   "experiment.attack_rate=0.2"))
    split = make_split(Dataset(cfg), cfg["experiment"])
    assert len(split.train) == 30  # 10 of each of the 3 benign classes
    assert len(split.tuning) == 4 * 5  # 25 % of every class
    benign_test = [g for g in split.test if g < 60]
    attack_test = [g for g in split.test if g >= 60]
    assert len(benign_test) == 15 and len(attack_test) == 4  # ~20 % of attacks
    assert not set(split.train) & set(split.test) and not set(split.tuning) & set(split.test)


def test_split_from_original_id_files(synthetic, tmp_path):
    edges, classes = synthetic
    (tmp_path / "train.txt").write_text("0\n1\n17\n")
    (tmp_path / "all.txt").write_text("0\n1\n2\n17\n18\n40\n")
    cfg = load_config(write_config(tmp_path, edges, classes, f"experiment.train_ids={tmp_path / 'train.txt'}",
                                   f"experiment.dataset_ids={tmp_path / 'all.txt'}"))
    split = make_split(Dataset(cfg), cfg["experiment"])
    assert split.train == [0, 1, 17] and split.test == [2, 18, 40]


def test_end_to_end_is_reproducible(synthetic, tmp_path):
    edges, classes = synthetic
    cfg_path = write_config(tmp_path, edges, classes)
    out = []
    for name in ("a", "b"):
        s = run_experiment(load_config(cfg_path), tmp_path / name, echo=False)
        out.append(s)
    assert out[0]["static"] == out[1]["static"]
    assert (tmp_path / "a" / "metrics.csv").read_text() == (tmp_path / "b" / "metrics.csv").read_text()
    static = out[0]["static"]
    assert static["n_graphs"] == 50 and static["n_attack"] == 20
    assert static["auc"] > 0.9
    with open(tmp_path / "a" / "summary.json") as fh:
        assert json.load(fh)["num_test_edges"] > 0


def test_static_evaluation_equals_end_of_stream(synthetic, tmp_path):
    edges, classes = synthetic
    s_stream = run_experiment(load_config(write_config(tmp_path, edges, classes)), tmp_path / "a", echo=False)
    s_static = run_experiment(load_config(write_config(tmp_path, edges, classes, "stream.enabled=false")),
                              tmp_path / "b", echo=False)
    for m in ("auc", "bacc", "fpr", "fnr", "tp", "fp"):
        assert s_static["static"][m] == s_stream["static"][m]
