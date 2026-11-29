"""End-to-end experiment: split -> embedding -> Isolation Forest -> streaming
detection -> evaluation.

Artefacts written to the run directory:

    config.yaml        resolved configuration (re-run with `hadapt run <run>/config.yaml`)
    split.tsv          training / tuning / test graphs
    model.pkl          trained detector (Isolation Forest + threshold + normalisation)
    metrics.csv        metrics at every snapshot of the stream
    final_scores.csv   per-graph anomaly score and decision at the end of the stream
    summary.json       static results (end of stream), stream averages, tuning results, timings
    metrics.png        AUC / BACC / AP along the stream
    log.txt            log of the run
"""

from __future__ import annotations

import csv
import json
import pickle
import platform
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import yaml

from . import __version__
from .config import Dataset, project_root
from .data import load_edges
from .embedding import Hasher, graph_buckets, histogram, label_code, prefix_histograms
from .evaluation import binary_metrics, mean_metrics, write_csv
from .model import fit_detector
from .splits import make_split
from .stream import simulate, snapshot_vectors

# Independent random streams derived from experiment.seed
RNG_HASH, RNG_MODEL, RNG_STREAM = 1, 2, 3


def default_run_name(cfg: Dict[str, Any]) -> str:
    exp, emb = cfg["experiment"], cfg["embedding"]
    parts = [cfg.get("name", "experiment")]
    if exp.get("subset"):
        parts.append(str(exp["subset"]))
    parts += [f"M{emb['M']}", f"k{emb['k']}", f"seed{exp['seed']}"]
    return "_".join(parts)


def _git_commit() -> Optional[str]:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=project_root(), capture_output=True,
                             text=True, check=True)
        return out.stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def run_experiment(cfg: Dict[str, Any], run_dir: Path, echo: bool = True, cache_dir: Optional[Path] = None
                   ) -> Dict[str, Any]:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    base_dir = Path(cfg["_config_dir"]) if cfg.get("_config_dir") else None
    exp, emb, mod, stream = cfg["experiment"], cfg["embedding"], cfg["model"], cfg["stream"]
    seed, M, k = int(exp["seed"]), int(emb["M"]), int(emb["k"])
    with open(run_dir / "config.yaml", "w") as fh:
        yaml.safe_dump({k_: v for k_, v in cfg.items() if not k_.startswith("_")}, fh, sort_keys=False)

    log = open(run_dir / "log.txt", "w")

    def say(msg: str) -> None:
        log.write(msg + "\n")
        log.flush()
        if echo:
            print(msg, flush=True)

    timings: Dict[str, float] = {}
    t_start = time.perf_counter()
    dataset = Dataset(cfg, base_dir)
    if not dataset.edges.exists():
        raise FileNotFoundError(f"edge stream not found: {dataset.edges} (see data/README.md)")
    say(f"== HADAPT {__version__} | run {run_dir}")

    # 1. split + data ------------------------------------------------------------
    split = make_split(dataset, exp, base_dir)
    split.write(run_dir, dataset)
    t = time.perf_counter()
    es = load_edges(dataset.edges, split.train + split.tuning + split.test, cache_dir=cache_dir, verbose=echo)
    timings["load"] = time.perf_counter() - t
    missing = [g for g in split.train + split.tuning + split.test if es.num_edges(g) == 0]
    if missing:
        say(f"[data] warning: {len(missing)} graphs of the split have no edge and are ignored")
    train = [g for g in split.train if es.num_edges(g)]
    tuning = [g for g in split.tuning if es.num_edges(g)]
    test = [g for g in split.test if es.num_edges(g)]
    n_att = sum(dataset.is_attack(g) for g in test)
    say(f"[split] subset={exp.get('subset') or 'all'} tau={exp['tau']}: {len(train)} training graphs, "
        f"{len(test) - n_att} benign + {n_att} attack test graphs, {len(tuning)} tuning graphs")

    # 2. embedding (hash every buffer of every graph) ------------------------------
    t = time.perf_counter()
    hasher = Hasher(k, M, emb["hash"], seed=int(np.random.default_rng([seed, RNG_HASH]).integers(2**31)),
                    window=emb["window"])
    type_codes = np.array([label_code(lbl) for lbl in es.labels], dtype=np.uint64)
    buckets = {g: graph_buckets(es.graph(g), type_codes, hasher) for g in train + tuning + test}
    timings["embed"] = time.perf_counter() - t
    n_test_edges = int(sum(es.num_edges(g) for g in test))
    n_all_edges = int(sum(es.num_edges(g) for g in buckets))
    say(f"[embed] M={M} k={k} window={emb['window']} hash={emb['hash']}: {n_all_edges} edges hashed in {timings['embed']:.1f} s "
        f"({n_all_edges / max(timings['embed'], 1e-9):,.0f} edges/s)")

    # 3. Isolation Forest on benign training graphs -------------------------------
    t = time.perf_counter()
    X_train = np.vstack([histogram(buckets[g], hasher) for g in train])
    prefixes = None
    if mod.get("train_on_prefixes"):
        every = int(mod["prefix_every"])
        prefixes = [prefix_histograms(buckets[g], hasher, np.arange(every, es.num_edges(g), every)) for g in train]
    det = fit_detector(
        X_train, prefixes, n_estimators=int(mod["n_estimators"]), max_samples=mod["max_samples"],
        contamination=mod["contamination"], threshold=mod["threshold"], num_devs=float(mod["num_devs"]),
        cv_folds=int(mod["cv_folds"]), validation_fraction=float(mod["validation_fraction"]),
        target_fpr=float(mod["target_fpr"]), normalize_kind=mod["normalize"],
        seed=int(np.random.default_rng([seed, RNG_MODEL]).integers(2**31)),
    )  # fmt: skip
    timings["fit"] = time.perf_counter() - t
    with open(run_dir / "model.pkl", "wb") as fh:
        pickle.dump({"detector": det, "hasher": hasher, "config": {k_: v for k_, v in cfg.items()
                                                                    if not k_.startswith("_")}}, fh)
    say(f"[model] Isolation Forest on {det.info['n_fit_vectors']} vectors of {det.info['n_fit_graphs']} graphs, "
        f"normalize={mod['normalize']}, threshold={det.threshold:.4f} ({mod['threshold']})")

    summary: Dict[str, Any] = {"run": run_dir.name}

    # 4. tuning graphs (static) -------------------------------------------------------
    if tuning:
        X = np.vstack([histogram(buckets[g], hasher) for g in tuning])
        y = np.array([dataset.is_attack(g) for g in tuning])
        sc = det.score(X)
        summary["tuning"] = binary_metrics(y, sc >= det.threshold, sc)
        say(f"[tuning] {len(tuning)} graphs: AUC={summary['tuning']['auc']:.4f}")

    # 5. detection on the test graphs ------------------------------------------------
    t = time.perf_counter()
    lengths = [es.num_edges(g) for g in test]
    y = np.array([dataset.is_attack(g) for g in test])
    rows: List[Dict[str, Any]] = []
    t_score = 0.0
    group_starts: List[int] = []
    if stream.get("enabled", True):  # replay the stream, evaluate every `snapshot_every` edges
        layout = simulate(lengths, stream.get("group_size"), int(stream["snapshot_every"]),
                          np.random.default_rng([seed, RNG_STREAM]))
        group_starts = layout.group_starts
        test_buckets = [buckets[g] for g in test]
        n = len(test)
        cur = np.full(n, np.nan)
        last_chunks = np.full(n, -1, dtype=np.int64)
        for s0, X in snapshot_vectors(test_buckets, hasher.windows_after, layout.seen, M):
            Bs = X.shape[0]
            chunks = hasher.windows_after(layout.seen[s0:s0 + Bs])
            prev = np.vstack([last_chunks[None, :], chunks[:-1]])
            changed = chunks != prev  # only histograms that changed are re-scored
            ts = time.perf_counter()
            new_scores = det.score(X[changed])
            t_score += time.perf_counter() - ts
            filled = np.full((Bs, n), np.nan)
            filled[changed] = new_scores
            idx = np.maximum.accumulate(np.where(changed, np.arange(Bs)[:, None], -1), axis=0)
            block_scores = np.where(idx >= 0, filled[np.maximum(idx, 0), np.arange(n)[None, :]], cur[None, :])
            for s in range(Bs):
                mask = layout.seen[s0 + s] > 0
                sc = block_scores[s, mask]
                row = {"edges": int(layout.edges[s0 + s])}
                row.update(binary_metrics(y[mask], sc >= det.threshold, sc))
                rows.append(row)
            cur, last_chunks = block_scores[-1], chunks[-1]
    else:  # static evaluation only: complete test graphs
        ts = time.perf_counter()
        cur = det.score(np.vstack([histogram(buckets[g], hasher) for g in test]))
        t_score = time.perf_counter() - ts
        rows.append({"edges": n_test_edges, **binary_metrics(y, cur >= det.threshold, cur)})
    timings["detect"] = time.perf_counter() - t
    write_csv(rows, run_dir / "metrics.csv")

    final = rows[-1]
    with open(run_dir / "final_scores.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["gid", "class", "attack", "n_edges", "score", "anomaly"])
        for g, sc, att, ln in zip(test, cur, y, lengths):
            w.writerow([g, dataset.class_of[g].name if g in dataset.class_of else "", int(att), ln, f"{sc:.6g}",
                        int(sc >= det.threshold)])

    timings["total"] = time.perf_counter() - t_start
    summary.update({
        "static": final,
        "mean_over_stream": mean_metrics(rows),
        "num_test_edges": n_test_edges,
        "num_snapshots": len(rows),
        "group_start_edges": group_starts,
        "edges_per_second": n_test_edges / max(timings["embed"] * n_test_edges / max(n_all_edges, 1) + t_score, 1e-9),
        "model": det.info,
        "experiment": {
            "dataset": cfg.get("name"), "subset": exp.get("subset"), "tau": exp["tau"], "M": M, "k": k,
            "window": emb["window"], "hash": emb["hash"], "seed": seed, "group_size": stream.get("group_size"),
            "train_on_prefixes": bool(mod.get("train_on_prefixes")), "normalize": mod["normalize"],
            "threshold": mod["threshold"],
        },
        "timings_seconds": timings,
        "environment": {"hadapt": __version__, "git_commit": _git_commit(), "python": platform.python_version(),
                        "numpy": np.__version__, "platform": platform.platform()},
    })  # fmt: skip
    with open(run_dir / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)

    if cfg.get("evaluation", {}).get("plot", True) and len(rows) > 1:
        from .plotting import plot_metrics

        e = summary["experiment"]
        plot_metrics(rows, run_dir / "metrics.png",
                     f"HADAPT - {e['dataset']} {e['subset'] or ''} (M={M}, k={k})", group_starts)
    say("[result] end of stream: " + "  ".join(f"{m.upper()}={final[m]:.3f}" for m in
                                                ("auc", "bacc", "precision", "f1", "fpr", "fnr", "ap"))
        + f" | mean AUC over the stream {summary['mean_over_stream']['auc']:.3f}")
    say(f"[time] total {timings['total']:.1f} s (load {timings['load']:.1f}, embed {timings['embed']:.1f}, "
        f"fit {timings['fit']:.1f}, detect {timings['detect']:.1f}); "
        f"{summary['edges_per_second']:,.0f} test edges/s (embedding + scoring)")
    log.close()
    return summary
