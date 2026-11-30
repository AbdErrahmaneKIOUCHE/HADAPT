"""Command-line interface: `hadapt <command> ...` (or `python -m hadapt ...`)."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np

from .config import Dataset, load_config
from .evaluation import PREFIX_KEYS


def _overrides(args) -> List[str]:
    out = list(args.set or [])
    for key, path in (("subset", "experiment.subset"), ("tau", "experiment.tau"), ("seed", "experiment.seed"),
                      ("M", "embedding.M"), ("k", "embedding.k"), ("edges", "dataset.edges")):  # fmt: skip
        value = getattr(args, key, None)
        if value is not None:
            out.append(f"{path}={value}")
    return out


def cmd_run(args) -> int:
    from .pipeline import default_run_name, run_experiment

    cfg = load_config(args.config, _overrides(args))
    run_dir = Path(args.out) if args.out else Path(args.runs_dir) / default_run_name(cfg)
    run_experiment(cfg, run_dir, echo=not args.quiet, cache_dir=Path(args.cache) if args.cache else None)
    print(f"results written to {run_dir}")
    return 0


def _fmt(x) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    return f"{x:.3f}" if isinstance(x, float) else str(x)


METRIC_KEYS = [("AUC", "auc"), ("BACC", "bacc"), ("PR", "precision"), ("F1", "f1"), ("FPR", "fpr"), ("FNR", "fnr"),
               ("AP", "ap")]

#: Columns of `hadapt summarize --stream` (see hadapt.evaluation.StreamTracker and the prefix-matched metrics).
STREAM_KEYS = [
    ("mean AUC along the stream", lambda s: s["mean_over_stream"]["auc"]),
    ("AUC before 1st complete attack", lambda s: s["stream"]["mean_before_first_attack_complete"]["auc"]),
    ("FPR before 1st complete attack", lambda s: s["stream"]["mean_before_first_attack_complete"]["fpr"]),
    ("growing benign alarmed", lambda s: s["stream"]["growing_benign_fpr"]),
    ("benign ever alarmed", lambda s: s["stream"]["benign_ever_alarmed"]),
    ("attacks detected", lambda s: s["stream"]["attacks_detected"]),
    ("median delay (edges)", lambda s: s["stream"]["detection_delay_edges_median"]),
] + [(f"AUC@~{k // 1000}k", lambda s, k=str(k): s["prefix_auc"][k]) for k in PREFIX_KEYS]
INTEGER_KEYS = {"median delay (edges)"}


def _prefix_label(name: str, runs) -> str:
    """'AUC@~5k' -> 'AUC@4.9k' when every run that has the column used the same stage (4,871 edges)."""
    if not name.startswith("AUC@~"):
        return name
    key = str(int(name[5:-1]) * 1000)
    qs = {(s.get("prefix_auc_stages") or {}).get(key) for s in runs if key in (s.get("prefix_auc") or {})}
    return f"AUC@{qs.pop() / 1000:.1f}k" if len(qs) == 1 and None not in qs else name


def _get(f, s):
    """Value of a column for a run, None when the run does not have it (older runs, static runs)."""
    try:
        return f(s)
    except (KeyError, TypeError):
        return None


def cmd_summarize(args) -> int:
    """Markdown table of the static (end of stream) results of several runs; with
    --aggregate, runs that only differ by their seed are averaged (mean +/- std)."""
    runs = []
    for run in args.runs:
        p = Path(run) / "summary.json"
        if p.exists():
            with open(p) as fh:
                runs.append(json.load(fh))
    if args.stream:
        metrics = [(_prefix_label(name, runs), f) for name, f in STREAM_KEYS]
    else:
        metrics = [(name, lambda s, k=key: s["static"][k]) for name, key in METRIC_KEYS]
        metrics.append(("mean AUC along the stream", lambda s: s["mean_over_stream"]["auc"]))
    if not args.aggregate:
        header = ["run", "subset", "M", "k", "seed"] + [m for m, _ in metrics] + ["tuning AUC", "edges/s"]
        rows = [[s["run"], s["experiment"].get("subset") or "-", s["experiment"]["M"], s["experiment"]["k"],
                 s["experiment"]["seed"]] + [_get(f, s) for _, f in metrics]
                + [s.get("tuning", {}).get("auc"), int(round(s["edges_per_second"]))] for s in runs]
    else:
        groups = {}
        for s in runs:
            e = s["experiment"]
            key = (e["dataset"], e.get("subset") or "-", e["M"], e["k"], e.get("window", "-"), e["normalize"],
                   e["threshold"], e.get("train_on_prefixes", False), e.get("stagewise", False),
                   (s.get("stagewise") or {}).get("per_doubling"), e.get("num_devs"), e.get("group_size"),
                   e.get("tau"), s.get("num_snapshots", 0) > 1)
            groups.setdefault(key, []).append(s)
        header = ["configuration", "subset", "runs"] + [m for m, _ in metrics]
        rows = []
        for key, ss in groups.items():
            cells = []
            for name, f in metrics:
                v = np.array([_get(f, s) for s in ss], dtype=float)
                v = v[~np.isnan(v)]
                if not v.size:
                    cells.append("-")
                elif name in INTEGER_KEYS:
                    cells.append(f"{v.mean():,.0f}")
                else:
                    cells.append(f"{v.mean():.3f} ± {v.std():.3f}")
            label = (key[0] + (f" (stage-wise, {key[9]} stages per doubling)" if key[8] else "")
                     + (" (+ prefixes)" if key[7] else "")
                     + (f" (num_devs {key[10]:g})" if key[6] == "cantelli" and key[10] not in (None, 3.0) else ""))
            rows.append([label, key[1], len(ss)] + cells)
    print("| " + " | ".join(header) + " |")
    print("|" + "|".join("---" for _ in header) + "|")
    for r in rows:
        print("| " + " | ".join(_fmt(x) for x in r) + " |")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump([dict(zip(header, r)) for r in rows], fh, indent=2)
    return 0


def cmd_sample(args) -> int:
    """Extracts a small sub-stream (a few graphs per class, truncated) and its configuration."""
    import yaml

    from .data import load_edges, write_edges

    cfg = load_config(args.config, _overrides(args))
    dataset = Dataset(cfg, Path(cfg["_config_dir"]))
    rng = np.random.default_rng(int(cfg["experiment"]["seed"]))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    gids, classes = [], []
    for c, spec in zip(dataset.classes, cfg["dataset"]["classes"]):
        chosen = sorted(int(g) for g in rng.choice(c.gids, size=min(args.graphs_per_class, len(c.gids)),
                                                   replace=False))
        gids += chosen
        classes.append({**spec, "gids": ",".join(map(str, chosen))})
    es = load_edges(dataset.edges, gids, verbose=True)
    n = write_edges(es, out, gids, args.max_edges)
    sample_cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
    sample_cfg["name"] = f"{cfg.get('name', 'experiment')}-sample"
    sample_cfg["dataset"] = {**cfg["dataset"], "edges": str(out), "classes": classes}
    sample_cfg["stream"] = {**cfg["stream"], "snapshot_every": args.snapshot_every}
    cfg_path = out.with_suffix(".yaml")
    with open(cfg_path, "w") as fh:
        yaml.safe_dump(sample_cfg, fh, sort_keys=False)
    print(f"wrote {n} edges of {len(gids)} graphs to {out} and the configuration {cfg_path}")
    print(f"run it with: hadapt run {cfg_path}")
    return 0


def cmd_synthetic(args) -> int:
    from .synthetic import generate

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    classes = generate(out, n_benign=args.benign, n_attack=args.attack, graphs_per_class=args.graphs_per_class,
                       seed=args.seed)
    print(f"wrote {out}")
    for c in classes:
        print(f"  {c['name']:<10} gids {c['gids']:<10} {'attack' if c['attack'] else 'benign'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="hadapt", description="HADAPT: APT detection in streams of labeled graphs")
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp):
        sp.add_argument("config", help="YAML configuration file (see configs/)")
        sp.add_argument("--set", action="append", metavar="SECTION.KEY=VALUE", help="override a configuration value")
        sp.add_argument("--subset", help="benign subset (ALL, GFC, YDC, YDG)")
        sp.add_argument("--tau", type=float, help="fraction of benign graphs used for training")
        sp.add_argument("--M", type=int, help="size of the histogram vectors")
        sp.add_argument("--k", type=int, help="length of the hashed substrings")
        sp.add_argument("--seed", type=int, help="random seed")
        sp.add_argument("--edges", help="edge stream to use instead of dataset.edges")

    sp = sub.add_parser("run", help="run a full experiment")
    common(sp)
    sp.add_argument("--out", help="run directory (default: <runs-dir>/<auto name>)")
    sp.add_argument("--runs-dir", default="runs")
    sp.add_argument("--cache", help="directory where the parsed edge stream is cached")
    sp.add_argument("--quiet", action="store_true")
    sp.set_defaults(func=cmd_run)

    sp = sub.add_parser("summarize", help="Markdown table of the results of several runs")
    sp.add_argument("runs", nargs="+")
    sp.add_argument("--aggregate", action="store_true",
                    help="average runs that only differ by their seed (same dataset, subset, tau, M, k, window, "
                         "normalisation, threshold rule and num_devs, training prefixes, stage-wise grid, groups)")
    sp.add_argument("--stream", action="store_true",
                    help="stream and prefix-matched metrics instead of the static ones")
    sp.add_argument("--json")
    sp.set_defaults(func=cmd_summarize)

    sp = sub.add_parser("sample", help="extract a small sub-stream for quick tests")
    common(sp)
    sp.add_argument("--out", required=True)
    sp.add_argument("--graphs-per-class", type=int, default=10)
    sp.add_argument("--max-edges", type=int, default=20000, help="keep the first N edges of each graph (0 = all)")
    sp.add_argument("--snapshot-every", type=int, default=1000)
    sp.set_defaults(func=cmd_sample)

    sp = sub.add_parser("synthetic", help="generate a small synthetic stream")
    sp.add_argument("--out", default="data/synthetic.tsv")
    sp.add_argument("--benign", type=int, default=3)
    sp.add_argument("--attack", type=int, default=1)
    sp.add_argument("--graphs-per-class", type=int, default=20)
    sp.add_argument("--seed", type=int, default=0)
    sp.set_defaults(func=cmd_synthetic)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"hadapt: error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
