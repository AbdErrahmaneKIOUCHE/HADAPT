"""End-to-end experiment: split -> embedding -> Isolation Forest -> streaming
detection -> evaluation.

Artefacts written to the run directory:

    config.yaml        resolved configuration (re-run with `hadapt run <run>/config.yaml`)
    split.tsv          training / tuning / test graphs
    model.pkl          trained detector (Isolation Forest + threshold + normalisation)
    stage_models.pkl   detectors of every stage (stage-wise detection only, see hadapt.stages)
    metrics.csv        metrics at every snapshot of the stream
    final_scores.csv   per-graph anomaly score and decision at the end of the stream
    summary.json       static results (complete graphs), stream averages and summaries, prefix-matched results,
                       tuning results, timings
    metrics.png        AUC / BACC / AP along the stream
    log.txt            log of the run
"""

from __future__ import annotations

import csv
import json
import math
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
from .evaluation import StreamTracker, binary_metrics, mean_metrics, prefix_auc, prefix_stages, write_csv
from .model import fit_detector
from .splits import make_split
from .stages import fit_stagewise, stage_histograms, stages
from .stream import simulate, snapshot_vectors

# Independent random streams derived from experiment.seed
RNG_HASH, RNG_MODEL, RNG_STREAM = 1, 2, 3


def default_run_name(cfg: Dict[str, Any]) -> str:
    exp, emb = cfg["experiment"], cfg["embedding"]
    parts = [cfg.get("name", "experiment")]
    if exp.get("subset"):
        parts.append(str(exp["subset"]))
    parts += [f"M{emb['M']}", f"k{emb['k']}"]
    if (cfg.get("stagewise") or {}).get("enabled"):
        parts.append("stagewise")
    parts.append(f"seed{exp['seed']}")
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
    fit_kwargs = dict(
        n_estimators=int(mod["n_estimators"]), max_samples=mod["max_samples"], contamination=mod["contamination"],
        threshold=mod["threshold"], num_devs=float(mod["num_devs"]), cv_folds=int(mod["cv_folds"]),
        validation_fraction=float(mod["validation_fraction"]), target_fpr=float(mod["target_fpr"]),
        normalize_kind=mod["normalize"], seed=int(np.random.default_rng([seed, RNG_MODEL]).integers(2**31)),
    )  # fmt: skip
    det = fit_detector(X_train, prefixes, **fit_kwargs)
    timings["fit"] = time.perf_counter() - t
    with open(run_dir / "model.pkl", "wb") as fh:
        pickle.dump({"detector": det, "hasher": hasher, "config": {k_: v for k_, v in cfg.items()
                                                                    if not k_.startswith("_")}}, fh)
    say(f"[model] Isolation Forest on {det.info['n_fit_vectors']} vectors of {det.info['n_fit_graphs']} graphs, "
        f"normalize={mod['normalize']}, threshold={det.threshold:.4f} ({mod['threshold']})")

    # 3b. stage-wise detectors: one per stage, trained on the training graphs truncated to that stage ------------
    sw = cfg.get("stagewise") or {}
    per_doubling = int(sw.get("per_doubling", 4))
    stage_det = None
    if sw.get("enabled"):
        t = time.perf_counter()
        stage_det = fit_stagewise(det, [buckets[g] for g in train], [es.num_edges(g) for g in train], hasher,
                                  fit_kwargs, per_doubling=per_doubling, workers=int(sw.get("workers", 0)))
        timings["fit_stagewise"] = time.perf_counter() - t
        if sw.get("save", True):
            with open(run_dir / "stage_models.pkl", "wb") as fh:
                pickle.dump({"stagewise": stage_det, "hasher": hasher}, fh)
        say(f"[stagewise] {stage_det.info['num_stage_models']} stage detectors ({per_doubling} stages per doubling, "
            f"q_last = {stage_det.q_last} edges) in {timings['fit_stagewise']:.1f} s")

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
    larr = np.asarray(lengths, dtype=np.int64)
    y = np.array([dataset.is_attack(g) for g in test])
    rows: List[Dict[str, Any]] = []
    t_score = 0.0
    group_starts: List[int] = []
    test_buckets = [buckets[g] for g in test]
    n = len(test)
    tracker: Optional[StreamTracker] = None
    if stage_det is not None:  # score of every test graph at every stage <= its length
        ts = time.perf_counter()
        grid = stage_det.grid(int(larr.max()))
        stage_scores = np.full((n, grid.size), np.nan)
        stage_alarms = np.zeros((n, grid.size), dtype=bool)
        hists = [stage_histograms(b, hasher, L, grid[grid <= L]) for b, L in zip(test_buckets, larr)]
        for j, q in enumerate(grid):
            idx = np.flatnonzero(larr >= q)
            sc = stage_det.score(int(q), np.vstack([hists[i][j] for i in idx]))
            stage_scores[idx, j] = sc
            stage_alarms[idx, j] = stage_det.alarm(int(q), sc)
        del hists
        t_score += time.perf_counter() - ts
        last = np.searchsorted(grid, larr, side="right") - 1
        cur, cur_alarm = stage_scores[np.arange(n), last], stage_alarms[np.arange(n), last]
    if stream.get("enabled", True) and stage_det is not None:  # replay; a graph is scored at its last stage
        layout = simulate(lengths, stream.get("group_size"), int(stream["snapshot_every"]),
                          np.random.default_rng([seed, RNG_STREAM]))
        group_starts = layout.group_starts
        tracker = StreamTracker(y, larr)
        for s in range(layout.seen.shape[0]):
            seen = layout.seen[s]
            mask = seen > 0
            j = np.searchsorted(grid, np.maximum(seen, 1), side="right") - 1
            sc, al = stage_scores[np.arange(n), j], stage_alarms[np.arange(n), j]
            row = {"edges": int(layout.edges[s])}
            row.update(binary_metrics(y[mask], al[mask], sc[mask]))
            rows.append(row)
            tracker.add(int(layout.edges[s]), seen, row, al)
    elif stream.get("enabled", True):  # replay the stream, evaluate every `snapshot_every` edges
        layout = simulate(lengths, stream.get("group_size"), int(stream["snapshot_every"]),
                          np.random.default_rng([seed, RNG_STREAM]))
        group_starts = layout.group_starts
        tracker = StreamTracker(y, larr)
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
                tracker.add(int(layout.edges[s0 + s]), layout.seen[s0 + s], row, block_scores[s] >= det.threshold)
            cur, last_chunks = block_scores[-1], chunks[-1]
        cur_alarm = cur >= det.threshold
    else:  # static evaluation only: complete test graphs
        ts = time.perf_counter()
        cur = det.score(np.vstack([histogram(buckets[g], hasher) for g in test]))
        t_score = time.perf_counter() - ts
        cur_alarm = cur >= det.threshold
        rows.append({"edges": n_test_edges, **binary_metrics(y, cur_alarm, cur)})
    timings["detect"] = time.perf_counter() - t
    write_csv(rows, run_dir / "metrics.csv")

    final = rows[-1]
    static = final
    if stage_det is not None and stream.get("enabled", True):
        # complete test graphs and the complete-graph detector (= end of the replay in the original mode)
        sc = det.score(np.vstack([histogram(b, hasher) for b in test_buckets]))
        static = {"edges": n_test_edges, **binary_metrics(y, sc >= det.threshold, sc)}

    # 6. prefix-matched evaluation: every test graph truncated to the same number of edges q -----------------------
    prefix: Dict[str, Dict[str, float]] = {}
    if cfg.get("evaluation", {}).get("prefix", True):
        t = time.perf_counter()
        for j, q in enumerate(stages(int(larr.min()), per_doubling)):
            if stage_det is not None:  # same grid, from stage 1
                sc, al = stage_scores[:, j], stage_alarms[:, j]
            else:
                sc = det.score(np.vstack([histogram(b, hasher, int(q)) for b in test_buckets]))
                al = sc >= det.threshold
            prefix[str(int(q))] = binary_metrics(y, al, sc)
        timings["prefix"] = time.perf_counter() - t

    # without replay, a graph is only scored when complete: a flagged graph is first flagged after all its edges
    first_alarm = tracker.first_alarm_edges if tracker is not None else np.where(cur_alarm, larr, -1)
    with open(run_dir / "final_scores.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["gid", "class", "attack", "n_edges", "score", "anomaly", "first_alarm_edges"])
        for g, sc, al, att, ln, fa in zip(test, cur, cur_alarm, y, lengths, first_alarm):
            w.writerow([g, dataset.class_of[g].name if g in dataset.class_of else "", int(att), ln, f"{sc:.6g}",
                        int(al), int(fa)])

    timings["total"] = time.perf_counter() - t_start
    summary.update({
        "static": static,
        "end_of_stream": final,
        "mean_over_stream": mean_metrics(rows),
        "stream": tracker.summary() if tracker is not None else {},
        "prefix": prefix,
        "prefix_auc": prefix_auc(prefix) if prefix else {},
        "prefix_auc_stages": prefix_stages(prefix) if prefix else {},
        "stagewise": {"enabled": stage_det is not None, "per_doubling": per_doubling,
                      "q_last": stage_det.q_last if stage_det is not None else None,
                      "num_stage_models": stage_det.info["num_stage_models"] if stage_det is not None else 0},
        "num_test_edges": n_test_edges,
        "num_snapshots": len(rows),
        "group_start_edges": group_starts,
        "edges_per_second": n_test_edges / max(timings["embed"] * n_test_edges / max(n_all_edges, 1) + t_score, 1e-9),
        "model": det.info,
        "experiment": {
            "dataset": cfg.get("name"), "subset": exp.get("subset"), "tau": exp["tau"], "M": M, "k": k,
            "window": emb["window"], "hash": emb["hash"], "seed": seed, "group_size": stream.get("group_size"),
            "train_on_prefixes": bool(mod.get("train_on_prefixes")), "normalize": mod["normalize"],
            "threshold": mod["threshold"], "num_devs": float(mod["num_devs"]), "stagewise": stage_det is not None,
            "per_doubling": per_doubling,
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
    say(("[result] end of stream: " if static is final else "[result] complete graphs: ")
        + "  ".join(f"{m.upper()}={static[m]:.3f}" for m in ("auc", "bacc", "precision", "f1", "fpr", "fnr", "ap"))
        + f" | mean AUC over the stream {summary['mean_over_stream']['auc']:.3f}")
    if tracker is not None:
        st, pre = summary["stream"], summary["stream"]["mean_before_first_attack_complete"]
        say(f"[stream] before the first complete attack graph: AUC={pre.get('auc', math.nan):.3f} "
            f"FPR={pre.get('fpr', math.nan):.3f} | growing benign graphs alarmed {st['growing_benign_fpr']:.3f} | "
            f"benign ever alarmed {st['benign_ever_alarmed']:.3f} | attacks detected {st['attacks_detected']:.3f}, "
            f"median delay {st['detection_delay_edges_median']:.0f} edges")
    if prefix:
        say("[prefix] AUC of graphs truncated to the same size: "
            + "  ".join(f"{q:,} edges: {summary['prefix_auc'][k]:.3f}" for k, q in summary["prefix_auc_stages"].items()))
    say(f"[time] total {timings['total']:.1f} s (load {timings['load']:.1f}, embed {timings['embed']:.1f}, "
        f"fit {timings['fit']:.1f}, detect {timings['detect']:.1f}); "
        f"{summary['edges_per_second']:,.0f} test edges/s (embedding + scoring)")
    log.close()
    return summary
