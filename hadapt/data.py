"""Loading the edge stream.

Input format (StreamSpot), one edge per line, tab separated:
    <src id> <src type> <dst id> <dst type> <edge type> <graph id>

The file is parsed once with pyarrow (multi-threaded, streaming) and the edges
of the requested graphs are kept, grouped by graph in stream order. The parsed
arrays can be cached as a .npz file so that further runs load in seconds.
"""

from __future__ import annotations

import hashlib
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np

COLUMNS = ["src", "src_type", "dst", "dst_type", "e_type", "gid"]


@dataclass
class EdgeStream:
    """Edges of several graphs. Edge i of graph g is row offsets[g] + i."""

    labels: List[str]  # label vocabulary: type code -> label string
    gids: np.ndarray  # (G,) graph ids
    offsets: np.ndarray  # (G + 1,) start of each graph in the edge arrays
    src: np.ndarray  # (E,) int64
    dst: np.ndarray  # (E,) int64
    src_type: np.ndarray  # (E,) int32 index into labels
    dst_type: np.ndarray
    e_type: np.ndarray

    def __post_init__(self):
        self.index = {int(g): i for i, g in enumerate(self.gids)}

    def num_edges(self, gid: int) -> int:
        i = self.index.get(int(gid))
        return 0 if i is None else int(self.offsets[i + 1] - self.offsets[i])

    def graph(self, gid: int) -> Dict[str, np.ndarray]:
        i = self.index[int(gid)]
        sl = slice(self.offsets[i], self.offsets[i + 1])
        return {k: getattr(self, k)[sl] for k in ("src", "dst", "src_type", "dst_type", "e_type")}

    def rows(self, gid: int):
        """Iterates over the edges of a graph as (src, src type, dst, dst type, edge type) tuples."""
        g = self.graph(gid)
        L = self.labels
        for s, st, d, dt, et in zip(g["src"], g["src_type"], g["dst"], g["dst_type"], g["e_type"]):
            yield int(s), L[st], int(d), L[dt], L[et]


def _read(path: Path, wanted: Optional[np.ndarray]) -> EdgeStream:
    import pyarrow as pa
    import pyarrow.csv as pacsv

    dict_type = pa.dictionary(pa.int32(), pa.string())
    reader = pacsv.open_csv(
        str(path),
        read_options=pacsv.ReadOptions(column_names=COLUMNS, block_size=1 << 26),
        parse_options=pacsv.ParseOptions(delimiter="\t"),
        convert_options=pacsv.ConvertOptions(
            column_types={
                "src": pa.int64(),
                "dst": pa.int64(),
                "gid": pa.int64(),
                "src_type": dict_type,
                "dst_type": dict_type,
                "e_type": dict_type,
            }
        ),
    )
    vocab: Dict[str, int] = {}
    parts: Dict[str, List[np.ndarray]] = {c: [] for c in COLUMNS}
    for batch in reader:
        gid = batch.column(5).to_numpy()
        keep = None
        if wanted is not None:
            keep = np.zeros(gid.size, dtype=bool)
            ok = (gid >= 0) & (gid < wanted.size)
            keep[ok] = wanted[gid[ok]]
            if not keep.any():
                continue
        for j, name in enumerate(COLUMNS):
            col = batch.column(j)
            if name.endswith("type"):
                local = np.array([vocab.setdefault(s, len(vocab)) for s in col.dictionary.to_pylist()], dtype=np.int32)
                values = local[col.indices.to_numpy(zero_copy_only=False)]
            else:
                values = col.to_numpy()
            parts[name].append(values if keep is None else values[keep])

    cols = {c: (np.concatenate(parts[c]) if parts[c] else np.zeros(0, dtype=np.int64)) for c in COLUMNS}
    order = np.argsort(cols["gid"], kind="stable")  # group by graph, keep stream order inside a graph
    gid_sorted = cols["gid"][order]
    gids, starts = np.unique(gid_sorted, return_index=True)
    offsets = np.append(starts, gid_sorted.size).astype(np.int64)
    labels = [None] * len(vocab)
    for s, i in vocab.items():
        labels[i] = s
    return EdgeStream(
        labels=labels,
        gids=gids.astype(np.int64),
        offsets=offsets,
        src=cols["src"][order],
        dst=cols["dst"][order],
        src_type=cols["src_type"][order].astype(np.int32),
        dst_type=cols["dst_type"][order].astype(np.int32),
        e_type=cols["e_type"][order].astype(np.int32),
    )


def _cache_key(path: Path) -> str:
    st = os.stat(path)
    return hashlib.sha1(f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:16]


def subset(es: EdgeStream, gids: Iterable[int]) -> EdgeStream:
    """Edges of the graphs `gids` only (graphs absent from `es` are skipped)."""
    keep = [es.index[int(g)] for g in sorted(set(int(x) for x in gids)) if int(g) in es.index]
    if not keep:
        rows = np.zeros(0, dtype=np.int64)
    else:
        rows = np.concatenate([np.arange(es.offsets[i], es.offsets[i + 1]) for i in keep])
    sizes = np.array([es.offsets[i + 1] - es.offsets[i] for i in keep], dtype=np.int64)
    return EdgeStream(labels=es.labels, gids=es.gids[keep], offsets=np.concatenate([[0], np.cumsum(sizes)]),
                      **{k: getattr(es, k)[rows] for k in ("src", "dst", "src_type", "dst_type", "e_type")})


def load_edges(path: Path, gids: Optional[Iterable[int]] = None, cache_dir: Optional[Path] = None,
               verbose: bool = False) -> EdgeStream:
    """Loads the edges of the graphs `gids` (all graphs if None).

    With `cache_dir`, the whole file is parsed once and stored as a .npz file;
    later calls load it from there and keep the requested graphs."""
    path = Path(path)
    t = time.perf_counter()
    if cache_dir is not None:
        cache = Path(cache_dir) / f"edges_{path.stem}_{_cache_key(path)}.npz"
        if cache.exists():
            with np.load(cache, allow_pickle=False) as z:
                es = EdgeStream(labels=[str(x) for x in z["labels"]], **{k: z[k] for k in z.files if k != "labels"})
            source = "cache"
        else:
            es = _read(path, None)
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, labels=np.array(es.labels, dtype=str), gids=es.gids, offsets=es.offsets, src=es.src,
                     dst=es.dst, src_type=es.src_type, dst_type=es.dst_type, e_type=es.e_type)
            source = "file (cached)"
        if gids is not None:
            es = subset(es, gids)
    else:
        wanted = None
        if gids is not None:
            g = np.asarray(sorted(set(int(x) for x in gids)), dtype=np.int64)
            wanted = np.zeros(int(g.max()) + 1 if g.size else 0, dtype=bool)
            wanted[g] = True
        es = _read(path, wanted)
        source = "file"
    if verbose:
        print(f"[data] loaded {es.src.size} edges of {es.gids.size} graphs from {source} in "
              f"{time.perf_counter() - t:.1f} s", flush=True)
    return es


def write_edges(es: EdgeStream, path: Path, gids: Iterable[int], max_edges: int = 0) -> int:
    """Writes the edges of `gids` (optionally truncated to their first `max_edges` edges)."""
    n = 0
    with open(path, "w") as fh:
        for gid in gids:
            for i, (s, st, d, dt, et) in enumerate(es.rows(gid)):
                if max_edges and i >= max_edges:
                    break
                fh.write(f"{s}\t{st}\t{d}\t{dt}\t{et}\t{gid}\n")
                n += 1
    return n
