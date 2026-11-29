# HADAPT

**H**ash-based **A**nomaly **D**etection of **A**dvanced **P**ersistent **T**hreats in streams of heterogeneous
graphs.

[![CI](https://github.com/AbdErrahmaneKIOUCHE/HADAPT/actions/workflows/ci.yml/badge.svg)](https://github.com/AbdErrahmaneKIOUCHE/HADAPT/actions/workflows/ci.yml)
[![Paper](https://img.shields.io/badge/Applied%20Intelligence-10.1007%2Fs10489--024--05475--1-blue)](https://doi.org/10.1007/s10489-024-05475-1)

This repository contains the implementation of

> W. Megherbi, A. E. Kiouche, M. Haddad, H. Seba.
> **Detection of advanced persistent threats using hashing and graph-based learning on streaming data.**
> *Applied Intelligence* 54 (2024) 5879–5890. [doi:10.1007/s10489-024-05475-1](https://doi.org/10.1007/s10489-024-05475-1)

HADAPT monitors a stream of edges `<src, src type, dst, dst type, edge type, graph id>` coming from many graphs that
evolve at the same time (e.g. the system-call graphs of the processes of a host) and flags, in real time, the graphs
whose activity deviates from benign behaviour. Each graph is summarised by an `M`-dimensional histogram of hashed
substrings that is updated in `O(k)` per edge and stored in `O(M + k)` memory, and scored by an Isolation Forest
trained on benign graphs.

---

## Contents

- [Method](#method)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Reproducing the experiments](#reproducing-the-experiments)
- [Configuration](#configuration)
- [Outputs of a run](#outputs-of-a-run)
- [Using HADAPT on a live stream](#using-hadapt-on-a-live-stream)
- [Repository layout](#repository-layout)
- [Changes with respect to the original script](#changes-with-respect-to-the-original-script)
- [Citation](#citation)

---

## Method

```mermaid
flowchart LR
    E((edge of G)) --> W["w_e = code + type(src) + type(dst) + type(e)<br/>code: 0 same edge, 1 same star, 2 new star"]
    W --> B["buffer of G += w_e"]
    B -->|"|buffer| >= k"| H["z_G[h(buffer) mod M] += 1<br/>buffer cleared"]
    H --> F["Isolation Forest<br/>(trained on benign graphs)"]
    F -->|"score >= threshold"| A[APT alert]
    F -->|otherwise| N[normal]
```

1. **Edge encoding** (Section 3.1). Every edge is written as four symbols: a structural/temporal code followed by
   the types of its source, destination and edge. The code compares the edge with the previous edge of the same graph:
   `0` the same edge is repeated (e.g. brute force, read/write loops), `1` one endpoint changed (the activity stays in
   the same star), `2` both endpoints changed (the activity moves to another star).
2. **Hashing** (Section 3.1). The symbols of a graph are appended to a buffer; when it holds at least `k` symbols, it
   is hashed with a universal polynomial string hash `h(s) = sum_i c_i a^(n-i) mod p` (random `a`, `p = 2^31 - 1`)
   into one of `M` buckets, whose counter in the histogram `z_G` is incremented, and the buffer is emptied. A graph
   is thus represented by the histogram of its consecutive `k`-symbol substrings, with constant memory.
3. **Detection** (Section 3.2). An Isolation Forest is trained on the histograms of benign graphs. In the stream,
   each time a histogram changes the graph is re-scored; it is flagged as an APT when its anomaly score reaches the
   decision threshold.

## Installation

Requirements: Python >= 3.10 (NumPy, scikit-learn, PyArrow, PyYAML, Matplotlib).

```bash
git clone https://github.com/AbdErrahmaneKIOUCHE/HADAPT.git
cd HADAPT
python -m pip install -U pip
python -m pip install -e ".[test]"
python -m pytest            # optional: 24 tests, ~3 s
```

## Quick start

**Synthetic data (seconds, no download):**

```bash
hadapt synthetic --out data/synthetic.tsv
hadapt run configs/synthetic.yaml
hadapt run configs/synthetic.yaml --set model.normalize=l2    # see "ML options" below
```

**A small sample of StreamSpot** (after downloading the data, see [data/README.md](data/README.md)):

```bash
# 20 graphs per activity, first 20,000 edges of each graph
hadapt sample configs/streamspot.yaml --out data/samples/streamspot_small.tsv --graphs-per-class 20 --max-edges 20000
hadapt run data/samples/streamspot_small.yaml
```

**The full StreamSpot dataset** (92.5 M edges, ~30 s):

```text
$ hadapt run configs/streamspot.yaml
[data] loaded 92555343 edges of 700 graphs from file in 13.8 s
[split] subset=ALL tau=0.25: 125 training graphs, 375 benign + 200 attack test graphs, 0 tuning graphs
[embed] M=25 k=20 hash=polynomial: 92555343 edges hashed in 3.1 s (29,655,448 edges/s)
[model] Isolation Forest on 100 vectors of 100 graphs, threshold=0.5148 (contamination), validation FPR=0.2
[result] end of stream: AUC=0.929  BACC=0.901  PRECISION=0.730  F1=0.844  FPR=0.197  FNR=0.000  AP=0.729 | mean AUC over the stream 0.851
```

## Reproducing the experiments

1. Download `streamspot-dataset-001.tsv` into `data/` and check its SHA-256 ([data/README.md](data/README.md)).
2. Run one experiment, or all the experiments of the paper (Table 2 / Figure 5 on ALL, YDC and GFC, Table 1 for
   `M` and Figure 4 for `k`, with a 5 % tuning set):

   ```bash
   hadapt run configs/streamspot.yaml --subset YDC
   scripts/reproduce_paper.sh runs/paper
   ```

**Protocol.** 25 % of the benign graphs of each activity are used for training (20 % of them are held out from the
forest, as in the original script); the other benign graphs and the 200 attack graphs are test graphs. All test
graphs evolve simultaneously, edge by edge; metrics are computed every 10,000 edges on the graphs seen so far, and
at the end of the stream on the complete graphs (static evaluation). Attacks are the positive class.

### Results on StreamSpot

Default configuration (`M = 25`, `k = 20`, the settings of the original script) and the ML options, sub-dataset ALL,
mean ± standard deviation over 5 seeds (static evaluation at the end of the stream; each run takes ~20 s once the
stream is cached):

| configuration | AUC | AP | BACC | F1 | FPR | FNR | mean AUC along the stream |
|---|---|---|---|---|---|---|---|
| default (original settings) | 0.909 ± 0.033 | 0.694 ± 0.075 | 0.884 ± 0.020 | 0.822 ± 0.025 | 0.233 ± 0.039 | 0.000 ± 0.000 | 0.843 ± 0.015 |
| `model.normalize: l2` | 0.902 ± 0.062 | 0.743 ± 0.131 | 0.822 ± 0.096 | 0.750 ± 0.116 | 0.222 ± 0.031 | 0.134 ± 0.187 | 0.858 ± 0.037 |
| `model.threshold: validation_quantile` | 0.909 ± 0.033 | 0.694 ± 0.075 | 0.650 ± 0.216 | 0.345 ± 0.422 | 0.099 ± 0.067 | 0.600 ± 0.490 | 0.843 ± 0.015 |
| L2 + `validation_quantile` | 0.902 ± 0.062 | 0.743 ± 0.131 | 0.727 ± 0.175 | 0.541 ± 0.342 | 0.084 ± 0.066 | 0.461 ± 0.399 | 0.858 ± 0.037 |
| `model.train_on_prefixes: true` (seed 0 only) | 0.596 | 0.359 | 0.388 | 0.086 | 0.293 | 0.930 | 0.789 |

Comparison with Table 2 of the paper (seed 0):

| sub-dataset | configuration | AUC | BACC | PR | F1 | FPR | FNR |
|---|---|---|---|---|---|---|---|
| ALL | paper (Table 2) | 0.987 | 0.970 | 0.950 | 0.974 | 0.060 | 0.000 |
| ALL | default | 0.929 | 0.901 | 0.730 | 0.844 | 0.197 | 0.000 |
| ALL | L2 + `validation_quantile` | 0.951 | 0.817 | 0.930 | 0.772 | 0.027 | 0.340 |
| YDC | paper (Table 2) | 1.000 | 0.982 | 0.973 | 0.986 | 0.036 | 0.000 |
| YDC | default | 0.987 | 0.931 | 0.866 | 0.928 | 0.138 | 0.000 |
| YDC | L2 + `validation_quantile` | 0.992 | 0.947 | 0.893 | 0.943 | 0.107 | 0.000 |
| GFC | paper (Table 2) | 1.000 | 0.981 | 0.972 | 0.986 | 0.038 | 0.000 |
| GFC | default | 0.810 | 0.574 | 0.617 | 0.430 | 0.182 | 0.670 |
| GFC | L2 + `validation_quantile` | 0.959 | 0.964 | 0.926 | 0.962 | 0.071 | 0.000 |

What these runs show:

* **No attack is missed** with the default configuration (FNR = 0 on ALL for every seed, on YDC, and as in the paper),
  and the attacks are well ranked (AUC 0.91 ± 0.03 on ALL, 0.99 on YDC).
* **The numbers of Table 2 are not reproduced.** The graph lists of the paper (the training/test id files read by
  the original script) and its datasets (at most 5 % of attacks, about 2.5 M events in Figure 5) are not part of the
  published material, and the decision threshold of the published script flags, by construction, about
  `contamination` = 20 % of benign graphs, whereas the paper reports 3.6-6 % of false positives. The original
  lists can be plugged in with `experiment.train_ids` / `experiment.dataset_ids`, and `experiment.attack_rate=0.05`
  reproduces the 5 % anomaly rate (AUC 0.931 on ALL, seed 0).
* **The ML options are not uniformly better**, so the defaults keep the original settings:
  * L2-normalising the histograms (the paper compares graphs with the cosine similarity) does not change the AUC
    on ALL on average, but rescues GFC (BACC 0.57 -> 0.96), where raw counts miss most attacks;
  * a threshold calibrated on held-out benign graphs (`validation_quantile`) lowers the false-positive rate, but
    with only ~25 held-out graphs a single atypical benign graph can push it above every attack (FNR = 1 for 3
    seeds out of 5): it needs more benign validation data;
  * training the forest on benign graphs at intermediate stages (`train_on_prefixes`, described in the paper)
    hurts on StreamSpot: attack graphs (~28 k edges) are much smaller than benign graphs (37-310 k edges) and look
    like benign prefixes.

  `experiment.tuning_fraction` holds out graphs (benign and attack) to choose such options, `M` and `k` per
  dataset; `hadapt summarize` reports the tuning AUC.

## Configuration

Experiments are described by YAML files ([`configs/`](configs)); any value can be overridden with
`--set section.key=value` (or the shortcuts `--subset`, `--tau`, `--M`, `--k`, `--seed`, `--edges`).

| key | default | meaning |
|---|---|---|
| `dataset.edges` | | edge stream (TSV) |
| `dataset.classes` | | activities: `{name, gids: "0-99", attack: bool}` |
| `dataset.subsets` | | named lists of benign activities (`ALL`, `GFC`, `YDC`, `YDG`) |
| `experiment.subset` | `null` | benign activities monitored (`null` = all); attack graphs are always tested |
| `experiment.tau` | `0.25` | fraction of the benign graphs used for training |
| `experiment.attack_rate` | `null` | subsample the attack graphs to this share of the test set (e.g. `0.05`) |
| `experiment.tuning_fraction` | `0` | graphs (benign and attack) held out to tune `M` and `k` (paper: `0.05`) |
| `experiment.train_ids`, `dataset_ids` | `null` | graph lists in the format of the original script |
| `experiment.seed` | `0` | seed of every random choice (split, hash, forest, stream) |
| `embedding.M` | `25` | size of the histograms |
| `embedding.k` | `20` | length of the hashed substrings, in symbols (an edge adds 4 symbols) |
| `embedding.hash` | `polynomial` | `polynomial` (paper) or `legacy` (hash of the original script) |
| `model.n_estimators` | `100` | trees of the Isolation Forest |
| `model.contamination` | `0.2` | contamination of the forest (sets the `contamination` threshold) |
| `model.validation_fraction` | `0.2` | training graphs held out from the forest (threshold / validation FPR) |
| `model.threshold` | `contamination` | `contamination` (original) or `validation_quantile` (FPR `target_fpr` on held-out benign graphs) |
| `model.target_fpr` | `0.05` | target false-positive rate of `validation_quantile` |
| `model.normalize` | `none` | `none`, `l1` or `l2` normalisation of the histograms |
| `model.train_on_prefixes` | `false` | also train on benign graphs after every `prefix_every` edges |
| `stream.group_size` | `null` | graphs arriving together (`null` = all test graphs at once, as in the paper) |
| `stream.snapshot_every` | `10000` | edges between two evaluation snapshots |

## Outputs of a run

| file | content |
|---|---|
| `config.yaml` | resolved configuration (`hadapt run runs/<name>/config.yaml` re-runs it) |
| `split.tsv` | training, tuning and test graphs |
| `model.pkl` | the detector (Isolation Forest, threshold, normalisation) and the hash function |
| `metrics.csv` | TP/FP/TN/FN, FPR, FNR, precision, recall, F1, BACC, AP, AUC every `snapshot_every` edges |
| `final_scores.csv` | anomaly score and decision of every test graph at the end of the stream |
| `summary.json` | static results (end of the stream), averages over the stream, tuning results, timings |
| `metrics.png` | AUC, BACC and AP along the stream (Figure 5) |
| `log.txt` | log of the run |

`hadapt summarize runs/*` prints a Markdown table of several runs.

## Using HADAPT on a live stream

The experiments are vectorised (the histogram of a graph only depends on its own edges, so the stream is replayed
from per-graph prefix counts), but they compute exactly what the edge-by-edge algorithm computes, which is also
provided:

```python
import pickle
from hadapt.embedding import OnlineEmbedder

saved = pickle.load(open("runs/streamspot_ALL_M25_k20_seed0/model.pkl", "rb"))
detector, embedder = saved["detector"], OnlineEmbedder(saved["hasher"])

for gid, src, src_type, dst, dst_type, e_type in stream:          # your edge source
    z = embedder.add_edge(gid, src, src_type, dst, dst_type, e_type)
    if detector.predict(z[None, :])[0]:
        print("APT alert on graph", gid)
```

`OnlineEmbedder` processes about 1 M edges/s in pure Python; the histogram of a graph only changes every
`ceil(k / 4)` edges, so the detector only needs to be called then.

## Repository layout

```text
hadapt/
  config.py       configuration, dataset description
  data.py         fast loading of the edge stream (PyArrow), cache, sampling
  embedding.py    edge encoding, string hashing, histograms, OnlineEmbedder
  stream.py       simulation of the interleaved stream and of the histograms along it
  model.py        Isolation Forest detector and decision thresholds
  splits.py       training / tuning / test graphs
  evaluation.py   metrics
  pipeline.py     end-to-end experiment
  synthetic.py    synthetic graph-stream generator
configs/          StreamSpot and synthetic configurations
scripts/          reproduce_paper.sh
tests/            pytest suite
data/             datasets (not versioned)
```

## Changes with respect to the original script

The method is unchanged; `HADAPT.py` (still available in the git history) was rewritten into a package to make it
reproducible, fast enough for the full dataset, and to evaluate it like in the paper.

* **Same embedding.** With `embedding.hash: legacy` the histograms are identical, bit for bit, to those of the
  original script (`tests/test_embedding.py` runs the original code); the default `polynomial` hash is the one
  described in the paper. The vectorised embedding is also checked against the edge-by-edge `OnlineEmbedder`.
* **Same streaming protocol.** All test graphs evolve together; the next edge comes from a graph drawn uniformly
  among the graphs that still have edges. The stream is simulated exactly, but without a Python loop per edge.
* **Reproducibility.** The original script used unseeded `random.choice` and an unseeded Isolation Forest; every random
  choice is now derived from `experiment.seed`, and identical runs give identical files (tested).
* **Decision threshold.** The original threshold search had an indentation error (only the last candidate was
  evaluated) and used validation graphs that were all benign, so the threshold was always 0, i.e. the threshold
  implied by `contamination = 0.2`. This behaviour is kept as `model.threshold: contamination` and an explicit
  alternative (`validation_quantile`) is provided.
* **Scale.** The original script converted every edge into a Python dictionary and looked up the position of the
  graph in a list at every edge, which does not scale to the 92.5 M edges of StreamSpot. The stream is now parsed with
  PyArrow (~14 s) and a full experiment takes ~30 s.
* **Evaluation.** Metrics are computed on the graphs that have started to arrive (the original also scored graphs that
  had not received any edge), the end-of-stream (static) evaluation is reported explicitly, F1 and precision were
  added, and the results CSV no longer has 3 column names for 5 columns.
* **Data splits.** Training / tuning / test graphs are drawn from the dataset description (25 % of the benign graphs
  for training, an optional 5 % tuning set, optional attack subsampling) instead of two hand-made id files, which
  are still accepted.

## Citation

```bibtex
@article{megherbi2024hadapt,
  title   = {Detection of advanced persistent threats using hashing and graph-based learning on streaming data},
  author  = {Megherbi, Walid and Kiouche, Abd Errahmane and Haddad, Mohammed and Seba, Hamida},
  journal = {Applied Intelligence},
  volume  = {54},
  number  = {7},
  pages   = {5879--5890},
  year    = {2024},
  doi     = {10.1007/s10489-024-05475-1}
}
```
