"""Training / tuning / test graphs (paper, Section 4)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np

from .config import Dataset, parse_gids, resolve_path


@dataclass
class Split:
    train: List[int]  # benign training graphs
    tuning: List[int]  # held-out graphs (benign + attack) used to tune M and k
    test: List[int]  # test graphs (benign + attack)

    def write(self, directory: Path, dataset: Dataset) -> None:
        with open(directory / "split.tsv", "w") as fh:
            fh.write("# gid\tset\tclass\tattack\n")
            for name, gids in (("train", self.train), ("tuning", self.tuning), ("test", self.test)):
                for g in gids:
                    c = dataset.class_of.get(g)
                    fh.write(f"{g}\t{name}\t{c.name if c else ''}\t{int(dataset.is_attack(g))}\n")


def read_gid_file(path: Path) -> List[int]:
    gids: List[int] = []
    with open(path) as fh:
        for line in fh:
            line = line.split("#", 1)[0].strip()
            if line:
                gids.extend(parse_gids(line.split()[0]))
    return gids


def make_split(dataset: Dataset, exp: dict, base_dir: Optional[Path] = None) -> Split:
    """Training graphs: a fraction `tau` of the benign graphs of every benign
    activity of the subset. Tuning graphs: a fraction `tuning_fraction` of every
    class (benign and attack). Test graphs: the remaining benign graphs and the
    attack graphs, subsampled to `attack_rate` of the test set if requested.

    With `train_ids` / `dataset_ids` (files of the original HADAPT.py), the
    training graphs are read from `train_ids` and the test graphs are the other
    graphs of `dataset_ids`.
    """
    rng = np.random.default_rng(int(exp["seed"]))
    if exp.get("train_ids"):
        train = read_gid_file(resolve_path(exp["train_ids"], base_dir))
        if exp.get("dataset_ids"):
            all_gids = read_gid_file(resolve_path(exp["dataset_ids"], base_dir))
        else:
            all_gids = [g for c in dataset.benign_classes(exp.get("subset")) + dataset.attack_classes() for g in c.gids]
        train_set = set(train)
        return Split(train=sorted(train_set), tuning=[], test=sorted(g for g in set(all_gids) if g not in train_set))

    tau, tune = float(exp["tau"]), float(exp.get("tuning_fraction") or 0.0)
    train, tuning, test_benign, test_attack = [], [], [], []
    for c in dataset.benign_classes(exp.get("subset")):
        perm = [int(g) for g in rng.permutation(c.gids)]
        n_train = int(round(tau * len(perm)))
        n_tune = int(round(tune * len(perm)))
        train += perm[:n_train]
        tuning += perm[n_train:n_train + n_tune]
        test_benign += perm[n_train + n_tune:]
    for c in dataset.attack_classes():
        perm = [int(g) for g in rng.permutation(c.gids)]
        n_tune = int(round(tune * len(perm)))
        tuning += perm[:n_tune]
        test_attack += perm[n_tune:]
    rate = exp.get("attack_rate")
    if rate is not None:
        n_attack = max(1, int(round(float(rate) / (1 - float(rate)) * len(test_benign))))
        test_attack = sorted(int(g) for g in rng.choice(test_attack, size=min(n_attack, len(test_attack)),
                                                         replace=False))
    if not train:
        raise ValueError("the training set is empty")
    return Split(train=sorted(train), tuning=sorted(tuning), test=sorted(test_benign + test_attack))
