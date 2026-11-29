"""Small synthetic stream of heterogeneous labeled graphs.

Used by the test-suite and the quick-start: it lets you run the whole pipeline
in seconds without downloading the StreamSpot data.

Each activity (class) is a set of "scripts", short sequences of system-call
like edges that are replayed many times in a random order, as processes do.
A step of a script fixes the edge type, how it moves in the graph with
respect to the previous edge (change one endpoint, i.e. stay in the same star,
or jump elsewhere) and how many times the call is repeated (as in read/write
loops). Attack graphs replay the scripts of a
benign activity but inject scripts of their own. Output format and class
layout mirror the StreamSpot dataset (graph g belongs to class g // graphs_per_class).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np

VERTEX_LABELS = list("abcdefgh")
EDGE_LABELS = list("ABCDEFGHIJKLMNOP")


def _activity(rng: np.random.Generator, n_scripts: int = 6):
    scripts = []
    for _ in range(n_scripts):
        steps = []
        for _ in range(int(rng.integers(2, 6))):
            move = int(rng.choice([1, 2]))  # 1: same star, 2: jump
            repeat = float(rng.uniform(1, 12))  # mean number of repetitions of the call
            steps.append((rng.choice(VERTEX_LABELS), rng.choice(EDGE_LABELS), rng.choice(VERTEX_LABELS), move,
                          repeat))
        scripts.append(steps)
    return scripts, rng.dirichlet(np.full(n_scripts, 0.7))


def _graph(rng, scripts, weights, n_edges: int, gid: int) -> List[str]:
    labels: List[str] = []
    by_label: Dict[str, List[int]] = {}

    def vertex(label: str, reuse: float) -> int:
        pool = by_label.get(label)
        if pool and rng.random() < reuse:
            return pool[int(rng.integers(len(pool)))]
        labels.append(label)
        by_label.setdefault(label, []).append(len(labels) - 1)
        return len(labels) - 1

    src = vertex(scripts[0][0][0], 0.0)
    dst = vertex(scripts[0][0][2], 0.0)
    lines: List[str] = []
    while len(lines) < n_edges:
        for s_label, e_label, d_label, move, repeat in scripts[int(rng.choice(len(scripts), p=weights))]:
            if move == 1:
                if rng.random() < 0.5:
                    dst = vertex(d_label, 0.3)
                else:
                    src = vertex(s_label, 0.3)
            elif move == 2:
                src, dst = vertex(s_label, 0.5), vertex(d_label, 0.3)
            line = f"{src}\t{labels[src]}\t{dst}\t{labels[dst]}\t{e_label}\t{gid}\n"
            lines.extend([line] * (1 + int(rng.poisson(repeat))))
    return lines[:n_edges]


def generate(
    path: Path,
    n_benign: int = 3,
    n_attack: int = 1,
    graphs_per_class: int = 20,
    min_edges: int = 1000,
    max_edges: int = 3000,
    attack_strength: float = 0.3,
    seed: int = 0,
) -> List[Dict[str, object]]:
    """Writes the stream to `path` and returns the class description
    (usable as `dataset.classes` in a configuration file)."""
    rng = np.random.default_rng(seed)
    benign = [_activity(rng) for _ in range(n_benign)]
    profiles = list(benign)
    for a in range(n_attack):
        base_scripts, base_w = benign[a % n_benign]
        own_scripts, own_w = _activity(rng, 3)
        profiles.append((base_scripts + own_scripts,
                         np.concatenate([(1 - attack_strength) * base_w, attack_strength * own_w])))
    classes = []
    with open(path, "w") as fh:
        for c, (scripts, weights) in enumerate(profiles):
            lo, hi = c * graphs_per_class, (c + 1) * graphs_per_class - 1
            attack = c >= n_benign
            classes.append({"name": f"attack-{c - n_benign}" if attack else f"benign-{c}", "gids": f"{lo}-{hi}",
                            "attack": attack})
            for gid in range(lo, hi + 1):
                w = weights * rng.gamma(20.0, 1 / 20.0, size=weights.size)  # per-graph variability
                fh.writelines(_graph(rng, scripts, w / w.sum(), int(rng.integers(min_edges, max_edges + 1)), gid))
    return classes
