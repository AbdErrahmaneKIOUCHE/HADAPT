"""Experiment configuration: YAML files + command-line overrides."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import yaml

#: Default value of every option; a configuration file only lists what it changes.
DEFAULTS: Dict[str, Any] = {
    "name": "experiment",
    "dataset": {
        "edges": None,  # TSV edge stream
        "classes": [],  # [{name, gids, attack}]
        "subsets": {},  # name -> list of benign class names
    },
    "experiment": {
        "subset": None,  # benign activities monitored (None = all)
        "tau": 0.25,  # fraction of the benign graphs used for training
        "attack_rate": None,  # if set, subsample attack graphs to this share of the test graphs
        "tuning_fraction": 0.0,  # graphs (benign and attack) held out to tune the settings
        "train_ids": None,  # optional file of training gids (original HADAPT.py format)
        "dataset_ids": None,  # optional file of all gids of the dataset (original HADAPT.py format)
        "seed": 0,
    },
    "embedding": {
        "M": 512,  # size of the histogram vector
        "k": 20,  # length of the hashed substrings (in symbols, 4 per edge)
        "window": "sliding",  # sliding (one substring per edge) | tumbling (original algorithm)
        "hash": "polynomial",  # polynomial | legacy (original HADAPT.py)
    },
    "model": {
        "n_estimators": 200,
        "max_samples": "auto",
        "contamination": "auto",  # Isolation Forest contamination (original script: 0.2)
        "normalize": "log",  # log | l2 | l1 | none (original script)
        "threshold": "cantelli",  # cantelli | contamination (original script) | validation_quantile
        "num_devs": 3.0,  # cantelli: threshold = mean + num_devs * std of out-of-fold benign scores
        "cv_folds": 5,  # cantelli: folds of the out-of-fold scoring
        "validation_fraction": 0.0,  # training graphs held out from the forest (original script: 0.2)
        "target_fpr": 0.05,  # validation_quantile: target false-positive rate
        "train_on_prefixes": False,  # also train on benign graphs at intermediate stages
        "prefix_every": 2000,  # edges between two training prefixes
    },
    "stagewise": {
        "enabled": False,  # one detector per stage (graph size), see hadapt.stages
        "per_doubling": 4,  # stages per doubling of the number of edges
        "workers": 0,  # processes fitting the stage detectors (0: one per CPU)
        "save": True,  # write the stage detectors to stage_models.pkl (~100 MB on StreamSpot)
    },
    "stream": {
        "enabled": True,  # replay the stream (False: static evaluation of the complete test graphs only)
        "group_size": None,  # None: all test graphs evolve simultaneously (original code)
        "snapshot_every": 10000,  # edges between two evaluation snapshots
    },
    "evaluation": {
        "plot": True,
        "prefix": True,  # metrics of the test graphs truncated to the same number of edges
    },
}


def deep_update(base: Dict[str, Any], other: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in (other or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def apply_override(cfg: Dict[str, Any], assignment: str) -> None:
    """Applies a `section.key=value` override (value parsed as YAML)."""
    if "=" not in assignment:
        raise ValueError(f"override must look like section.key=value, got {assignment!r}")
    path, raw = assignment.split("=", 1)
    keys = path.strip().split(".")
    node = cfg
    for key in keys[:-1]:
        node = node.setdefault(key, {})
        if not isinstance(node, dict):
            raise ValueError(f"cannot override {path!r}: {key!r} is not a section")
    node[keys[-1]] = yaml.safe_load(raw)


def _read_yaml(path: Path) -> Dict[str, Any]:
    """Reads a configuration file; `extends: other.yaml` inherits from another file."""
    with open(path) as fh:
        data = yaml.safe_load(fh) or {}
    parent = data.pop("extends", None)
    if parent:
        data = deep_update(_read_yaml(path.parent / parent), data)
    return data


def load_config(path: Optional[str], overrides: Iterable[str] = ()) -> Dict[str, Any]:
    cfg = copy.deepcopy(DEFAULTS)
    if path is not None:
        cfg = deep_update(cfg, _read_yaml(Path(path)))
        cfg["_config_dir"] = str(Path(path).resolve().parent)
    for assignment in overrides:
        apply_override(cfg, assignment)
    validate(cfg)
    return cfg


def validate(cfg: Dict[str, Any]) -> None:
    if not cfg["dataset"].get("edges"):
        raise ValueError("dataset.edges is required")
    if not cfg["dataset"].get("classes"):
        raise ValueError("dataset.classes is required")
    exp, emb, mod = cfg["experiment"], cfg["embedding"], cfg["model"]
    if not 0 < float(exp["tau"]) < 1:
        raise ValueError("experiment.tau must be in (0, 1)")
    if exp.get("attack_rate") is not None and not 0 < float(exp["attack_rate"]) < 1:
        raise ValueError("experiment.attack_rate must be in (0, 1)")
    if int(emb["M"]) < 1 or int(emb["k"]) < 1:
        raise ValueError("embedding.M and embedding.k must be >= 1")
    if emb["hash"] not in ("polynomial", "legacy"):
        raise ValueError("embedding.hash must be 'polynomial' or 'legacy'")
    if emb["window"] not in ("sliding", "tumbling"):
        raise ValueError("embedding.window must be 'sliding' or 'tumbling'")
    if mod["threshold"] not in ("cantelli", "contamination", "validation_quantile"):
        raise ValueError("model.threshold must be 'cantelli', 'contamination' or 'validation_quantile'")
    if mod["normalize"] not in ("log", "l2", "l1", "none"):
        raise ValueError("model.normalize must be 'log', 'l2', 'l1' or 'none'")
    sw = cfg["stagewise"]
    if int(sw["per_doubling"]) < 1 or int(sw["workers"]) < 0:
        raise ValueError("stagewise.per_doubling must be >= 1 and stagewise.workers >= 0")
    if sw["enabled"] and mod.get("train_on_prefixes"):
        raise ValueError("stagewise.enabled and model.train_on_prefixes cannot be combined")


# ---------------------------------------------------------------------------
# Dataset description


def parse_gids(spec: Any) -> List[int]:
    """Graph ids given as an int, a list, or a string like "0-99,150,200-210"."""
    if isinstance(spec, int):
        return [spec]
    if isinstance(spec, (list, tuple)):
        out: List[int] = []
        for item in spec:
            out.extend(parse_gids(item))
        return out
    out = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return out


@dataclass
class GraphClass:
    index: int
    name: str
    gids: List[int]
    attack: bool


class Dataset:
    """Graph classes (activities) of a dataset and its benign subsets."""

    def __init__(self, cfg: Dict[str, Any], base_dir: Optional[Path] = None):
        ds = cfg["dataset"]
        self.edges = resolve_path(ds["edges"], base_dir)
        self.classes = [
            GraphClass(i, c["name"], parse_gids(c["gids"]), bool(c.get("attack", False)))
            for i, c in enumerate(ds["classes"])
        ]
        self.by_name = {c.name: c for c in self.classes}
        self.subsets = {k: list(v) for k, v in (ds.get("subsets") or {}).items()}
        self.class_of = {g: c for c in self.classes for g in c.gids}

    def benign_classes(self, subset: Optional[str]) -> List[GraphClass]:
        if subset is None:
            return [c for c in self.classes if not c.attack]
        if subset not in self.subsets:
            raise ValueError(f"unknown subset {subset!r}; available: {sorted(self.subsets)}")
        unknown = [n for n in self.subsets[subset] if n not in self.by_name]
        if unknown:
            raise ValueError(f"subset {subset!r} refers to unknown classes {unknown}")
        return [self.by_name[n] for n in self.subsets[subset]]

    def attack_classes(self) -> List[GraphClass]:
        return [c for c in self.classes if c.attack]

    def is_attack(self, gid: int) -> bool:
        c = self.class_of.get(int(gid))
        return bool(c and c.attack)


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def resolve_path(path: str, base_dir: Optional[Path] = None) -> Path:
    """Resolves a relative path against the working directory, then the
    configuration directory, then the repository root."""
    p = Path(path)
    if p.is_absolute() or p.exists():
        return p
    for base in (base_dir, project_root()):
        if base is not None and (Path(base) / p).exists():
            return Path(base) / p
    return p
