# HADAPT

**H**ash-based **A**nomaly **D**etection of **A**dvanced **P**ersistent **T**hreats in streams of heterogeneous
graphs.

[![CI](https://github.com/AbdErrahmaneKIOUCHE/HADAPT/actions/workflows/ci.yml/badge.svg)](https://github.com/AbdErrahmaneKIOUCHE/HADAPT/actions/workflows/ci.yml)
[![Paper](https://img.shields.io/badge/Applied%20Intelligence-10.1007%2Fs10489--024--05475--1-blue)](https://doi.org/10.1007/s10489-024-05475-1)

This repository contains the implementation of HADAPT, introduced in

> W. Megherbi, A. E. Kiouche, M. Haddad, H. Seba.
> **Detection of advanced persistent threats using hashing and graph-based learning on streaming data.**
> *Applied Intelligence* 54 (2024) 5879–5890. [doi:10.1007/s10489-024-05475-1](https://doi.org/10.1007/s10489-024-05475-1)

HADAPT monitors a stream of edges `<src, src type, dst, dst type, edge type, graph id>` coming from many graphs that
evolve at the same time (e.g. the system-call graphs of the processes of a host) and flags, in real time, the graphs
whose activity deviates from benign behaviour. Each graph is summarised by an $M$-dimensional histogram of hashed
substrings that is updated in $O(k)$ per edge and stored in $O(M + k)$ memory, and scored by an Isolation Forest
trained on benign graphs. On the StreamSpot dataset, HADAPT ranks every attack graph above every benign graph
(AUC = 1.000 on the ALL, GFC and YDC sub-datasets over 5 random splits), misses none of them and raises an alarm on
0.1-1.1 % of the benign graphs, while processing about 2 million edges per second. These results are those of
complete graphs: in the stream, the forest trained on complete graphs flags every benign graph while it is still
growing. An optional stage-wise mode compares a growing graph only with training graphs of the same size: before the
first attack graph is complete, it flags on average 1-2 % of the benign graphs at a time (6-13 % of them raise at
least one alarm in that period), at the price of missed or later detections
([details](#stage-wise-detection-of-growing-graphs)).

---

## Contents

- [Method](#method)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Reproducing the experiments](#reproducing-the-experiments) ·
  [stage-wise detection of growing graphs](#stage-wise-detection-of-growing-graphs)
- [Configuration](#configuration)
- [Outputs of a run](#outputs-of-a-run)
- [Using HADAPT on a live stream](#using-hadapt-on-a-live-stream)
- [Repository layout](#repository-layout)
- [Changes with respect to the article and the original script](#changes-with-respect-to-the-article-and-the-original-script)
- [Citation](#citation)

---

## Method

```mermaid
flowchart LR
    E((edge of G)) --> W["w<sub>e</sub> = code + type(src) + type(dst) + type(e)<br/>code: 0 same edge, 1 same star, 2 new star"]
    W --> B["window of the last k/4 edges of G"]
    B --> H["z<sub>G</sub>[h(window) mod M] += 1"]
    H --> T["log(1 + z<sub>G</sub>), L2-normalised"]
    T --> F["Isolation Forest<br/>(trained on benign graphs)"]
    F -->|"score >= threshold"| A[APT alert]
    F -->|otherwise| N[normal]
```

**1. Edge encoding.** The $t$-th edge $`e_t = (u_t, v_t)`$ of a graph is written as four symbols: a
structural/temporal code followed by the types of its source, destination and edge,

```math
w_t = c_t \;\, \mathrm{type}(u_t) \;\, \mathrm{type}(v_t) \;\, \mathrm{type}(e_t),
\qquad
c_t = [\, u_t \neq u_{t-1} \,] + [\, v_t \neq v_{t-1} \,] \in \{0, 1, 2\}.
```

The code compares the edge with the previous edge of the same graph: $0$ the same edge is repeated (e.g. brute
force, read/write loops), $1$ one endpoint changed (the activity stays in the same star), $2$ both endpoints
changed (the activity moves to another star). A graph is thus a string $`w_1 w_2 \cdots w_t`$ that grows by four
symbols per edge.

**2. Hashing.** Each time an edge arrives, the substring $`s = s_1 \cdots s_k`$ made of the last $k$ symbols (the
last $k/4$ edges) is hashed with a universal polynomial string hash and the corresponding counter of the
histogram $`z_G \in \mathbb{N}^M`$ is incremented ($k$-shingling):

```math
h(s) = \Big( \sum_{i=1}^{k} s_i \, a^{k-i} \Big) \bmod p,
\qquad
z_G\big[\, h(s) \bmod M \,\big] \leftarrow z_G\big[\, h(s) \bmod M \,\big] + 1,
```

with a random $`a`$ and $`p = 2^{31} - 1`$. Only the last $k/4$ edges and the histogram are kept: $O(k)$ time
per edge and $O(M + k)$ memory per graph.

**3. Comparison.** Graphs are compared through their damped, normalised histograms

```math
x_G = \frac{\log(1 + z_G)}{\lVert \log(1 + z_G) \rVert_2},
```

i.e. the cosine similarity of $`\log(1 + z_G)`$, which ignores the size of the graphs and the few substrings
repeated thousands of times.

**4. Detection.** An Isolation Forest is trained on the vectors $`x_G`$ of benign graphs. Its decision threshold is
calibrated without attacks: every training graph is scored by a forest that did not see it (5-fold
cross-validation) and, with $\mu$ and $\sigma$ the mean and standard deviation of these benign scores, the threshold
is $`\theta = \mu + 3\sigma`$. By Cantelli's inequality, a benign score exceeds it with probability at most
$`1 / (1 + 3^2) = 10\%`$ (in practice almost never). In the stream, a graph is re-scored each time its histogram
changes and flagged as an APT when its score reaches $\theta$.

**5. Stage-wise detection (optional).** The forest above is trained on complete graphs, but in a stream graphs are
scored while they grow, and the first thousands of edges of a graph look like no complete graph, whatever its
activity: in the replay of StreamSpot, every benign graph is flagged before it is complete (within its first 44
edges), and on average 99.8-100 % of the benign graphs are flagged at a time before the first attack graph is
complete ([results](#stage-wise-detection-of-growing-graphs)). With `stagewise.enabled: true`, a growing graph is only
compared with training graphs of about the same size. The stages are the numbers of edges

```math
q_i = \mathrm{round}\big(2^{\,i/4}\big), \quad i = 0, 1, 2, \dots
\qquad (1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 13, 16, 19, 23, 27, 32, \dots)
```

and the reference set of stage $q$ holds, for every benign training graph $g$, its histogram after
$`\min(q, |E_g|)`$ edges. Every stage gets its own Isolation Forest, trained on its reference set, and its own
threshold $`\theta_q`$, computed as above from out-of-fold scores of that stage. A test graph is scored when its
number of edges reaches a stage $q$: its histogram after exactly $q$ edges is scored by the forest of stage $q$, and
the graph is flagged when the score exceeds $`\theta_q`$ (by more than $`10^{-9}`$: when all the reference
histograms of a stage are identical, as for the first edges of all StreamSpot graphs, every input gets the score
$`\theta_q`$ up to rounding). Between two stages the graph keeps its decision; it is re-scored every ~19 % of growth.
From the first stage above the longest training graph on, all reference graphs are complete and the original forest
is used.

## Installation

Requirements: Python >= 3.10 (NumPy, scikit-learn, PyArrow, PyYAML, Matplotlib).

```bash
git clone https://github.com/AbdErrahmaneKIOUCHE/HADAPT.git
cd HADAPT
python -m pip install -U pip
python -m pip install -e ".[test]"
python -m pytest            # optional: 40 tests, ~25 s
```

## Quick start

**Synthetic data (seconds, no download):**

```bash
hadapt synthetic --out data/synthetic.tsv
hadapt run configs/synthetic.yaml
```

**A small sample of StreamSpot** (after downloading the data, see [data/README.md](data/README.md)):

```bash
# 20 graphs per activity, first 20,000 edges of each graph
hadapt sample configs/streamspot.yaml --out data/samples/streamspot_small.tsv --graphs-per-class 20 --max-edges 20000
hadapt run data/samples/streamspot_small.yaml
```

**The full StreamSpot dataset** (92.5 M edges, about 1 minute; `--cache cache` keeps the parsed stream for later
runs and `--set stream.enabled=false` only runs the static evaluation):

```text
$ hadapt run configs/streamspot.yaml
[data] loaded 92555343 edges of 700 graphs from file in 13.0 s
[split] subset=ALL tau=0.25: 125 training graphs, 375 benign + 200 attack test graphs, 0 tuning graphs
[embed] M=512 k=20 window=sliding hash=polynomial: 92555343 edges hashed in 8.0 s (11,628,049 edges/s)
[model] Isolation Forest on 125 vectors of 125 graphs, normalize=log, threshold=0.5616 (cantelli)
[result] end of stream: AUC=1.000  BACC=0.999  PRECISION=0.995  F1=0.998  FPR=0.003  FNR=0.000  AP=1.000 | mean AUC over the stream 0.930
[time] total 71.9 s (load 13.0, embed 8.0, fit 0.6, detect 50.3); 1,796,474 test edges/s (embedding + scoring)
```

## Reproducing the experiments

1. Download `streamspot-dataset-001.tsv` into `data/` and check its SHA-256 ([data/README.md](data/README.md)).
2. Run one experiment, or every experiment of this section (`scripts/reproduce.sh`, ~15 minutes on a desktop CPU;
   `scripts/reproduce_stagewise.sh` for the [stage-wise experiments](#stage-wise-detection-of-growing-graphs)):

   ```bash
   hadapt run configs/streamspot.yaml --subset YDC --seed 3
   scripts/reproduce.sh runs/reproduce
   JOBS=4 scripts/reproduce_stagewise.sh runs/stagewise
   ```

**Protocol.** For each sub-dataset (ALL: the 5 benign activities; GFC: Gmail, video game, CNN; YDC: YouTube,
download, CNN), 25 % of the benign graphs of each activity are used for training; the other benign graphs and the 200
attack graphs (drive-by download and Java attack) are the test graphs. Results are averaged over 5 random splits
(seeds 0-4). The settings of HADAPT (`configs/streamspot.yaml`) were selected beforehand on three other random
splits (seeds 100-102), using only their held-out tuning graphs (20 % of every activity). In the streaming evaluation, all test
graphs evolve simultaneously, one edge at a time, and the metrics are computed every 10,000 edges on the graphs seen
so far; the static evaluation scores the complete graphs (end of the stream). Attacks are the positive class.

### Results on StreamSpot

Static evaluation, mean ± standard deviation over the 5 splits:

| sub-dataset | settings | AUC | AP | BACC | PR | F1 | FPR | FNR |
|---|---|---|---|---|---|---|---|---|
| ALL | **HADAPT** | **1.000 ± 0.000** | **1.000 ± 0.000** | **1.000 ± 0.001** | **0.999 ± 0.002** | **1.000 ± 0.001** | **0.001 ± 0.001** | **0.000 ± 0.000** |
| ALL | original script | 0.909 ± 0.033 | 0.694 ± 0.075 | 0.884 ± 0.020 | 0.698 ± 0.035 | 0.822 ± 0.025 | 0.233 ± 0.039 | 0.000 ± 0.000 |
| GFC | **HADAPT** | **1.000 ± 0.000** | **1.000 ± 0.000** | **0.999 ± 0.001** | **0.998 ± 0.002** | **0.999 ± 0.001** | **0.002 ± 0.002** | **0.000 ± 0.000** |
| GFC | original script | 0.800 ± 0.059 | 0.635 ± 0.055 | 0.734 ± 0.187 | 0.670 ± 0.178 | 0.658 ± 0.285 | 0.223 ± 0.037 | 0.309 ± 0.373 |
| YDC | **HADAPT** | **1.000 ± 0.000** | **1.000 ± 0.000** | **0.995 ± 0.003** | **0.988 ± 0.007** | **0.994 ± 0.003** | **0.011 ± 0.006** | **0.000 ± 0.000** |
| YDC | original script | 0.971 ± 0.015 | 0.956 ± 0.023 | 0.903 ± 0.016 | 0.821 ± 0.024 | 0.902 ± 0.015 | 0.195 ± 0.031 | 0.000 ± 0.000 |

Every attack graph is ranked above every benign graph (AUC = 1 on every split), no attack is missed, and between
0 and 2 % of the benign test graphs raise an alarm.

Streaming evaluation (split 0):

![AUC along the stream](docs/streaming_auc.png)

| sub-dataset | test edges | mean AUC along the stream | AUC >= 0.99 from | BACC >= 0.95 from | processing rate |
|---|---|---|---|---|---|
| ALL | 71.1 M | 0.930 (original script: 0.851) | 20.3 M edges (29 % of the stream) | 19.5 M edges (27 %) | 1.7 M edges/s |
| GFC | 38.1 M | 0.906 (original script: 0.693) | 14.7 M edges (39 %) | 14.0 M edges (37 %) | 2.3 M edges/s |
| YDC | 58.4 M | 0.910 (original script: 0.847) | 13.1 M edges (22 %) | 20.5 M edges (35 %) | 2.1 M edges/s |

All test graphs (575 on ALL) start together, so at the beginning of the stream every graph is still short and
looks like every other one, and the forest trained on complete graphs flags almost every graph
([below](#stage-wise-detection-of-growing-graphs)). AUC >= 0.99 is reached once (almost) every attack graph is
complete (on ALL, the first attack graph is complete after 13.9 M edges and the last one after 18.6 M edges):
attack graphs (24,018 to 34,154 edges) are then among the shortest graphs of the stream (on ALL and GFC, 22 to 32
Gmail test graphs of 30,183 to 33,856 edges are shorter than the longest attack graph; none on YDC). BACC >= 0.95
also needs the benign graphs, which are still growing, to stop being flagged, which only happens when they approach
the size of complete benign graphs: on ALL, at 19.5 M edges, 341 of the 375 benign graphs are still growing
(median of 37k edges seen) and 37 of them are flagged; on YDC, every benign graph is still flagged when the last
attack graph is complete (13.4 M edges), and BACC >= 0.95 is only reached at 20.5 M edges, when the benign graphs
have about 65k edges. The processing rate
counts the embedding of the test edges and the scoring of the graphs whose histogram changed, every 10,000 edges
(Intel i7-13700).

Sensitivity to the parameters (ALL, split 0, static evaluation): the results are stable for a wide range of $M$ and $k$.

| | AUC | BACC | FPR | FNR |
|---|---|---|---|---|
| $M = 32$ | 0.995 | 0.996 | 0.008 | 0.000 |
| $M = 128$ | 1.000 | 0.995 | 0.011 | 0.000 |
| $M = 512$ (default) | 1.000 | 0.999 | 0.003 | 0.000 |
| $M = 2048$ | 1.000 | 1.000 | 0.000 | 0.000 |
| $k = 4$ (1 edge) | 1.000 | 0.996 | 0.008 | 0.000 |
| $k = 8$ (2 edges) | 0.998 | 0.996 | 0.008 | 0.000 |
| $k = 12$ (3 edges) | 1.000 | 0.997 | 0.005 | 0.000 |
| $k = 20$ (5 edges, default) | 1.000 | 0.999 | 0.003 | 0.000 |
| $k = 40$ (10 edges) | 1.000 | 0.999 | 0.003 | 0.000 |

### Stage-wise detection of growing graphs

`scripts/reproduce_stagewise.sh` (~20 minutes with `JOBS=5`). Same sub-datasets and splits (seeds 0-4) and the same
streaming replay as above (all test graphs evolve together, metrics every 10,000 edges), with three detectors, all
with the settings of `configs/streamspot.yaml` (200 trees, thresholds $`\mu + 3\sigma`$):

* the forest trained on complete graphs (HADAPT);
* the same forest also trained on the prefixes of the training graphs, every 2,000 edges (`model.train_on_prefixes`);
* stage-wise forests (`configs/streamspot_stagewise.yaml`, [Method](#method), step 5).

Metrics, beyond the per-snapshot metrics above:

* **AUC / FPR before the first complete attack graph**: means over the snapshots taken before any attack graph is
  complete (the first 10.1 to 13.9 M edges, depending on the sub-dataset and the split). Afterwards, complete attack
  graphs are among the shortest graphs of the stream and their size alone almost separates them (AUC of the number
  of edges: 0.992 to 0.997 on ALL and GFC, where some Gmail graphs of 30-34k edges overlap the attack range, 1 on
  YDC);
* **growing benign graphs flagged**: mean over the snapshots of the fraction of flagged graphs among the benign graphs
  that have started but are not complete;
* **benign graphs ever flagged** / **attack graphs flagged**: fraction of benign / attack test graphs flagged at
  one snapshot at least; **median delay**: median number of edges of an attack graph seen at its first alarm;
* **AUC@q**: every test graph truncated to its first $q$ edges (4,871, 9,742, 13,777 and 19,484 edges: the stages
  closest to 5k, 10k, 15k and 20k; the shortest test graph has 24,018 edges), scored by the forest of complete
  graphs or by the forest of stage $q$. The size of a graph cannot reveal its class.

Mean ± standard deviation over the 5 splits:

| sub-dataset | detector | splits | mean AUC along the stream | AUC before 1st complete attack | FPR before 1st complete attack | growing benign graphs flagged | benign graphs ever flagged | attack graphs flagged | median delay (edges) | AUC@4.9k | AUC@9.7k | AUC@13.8k | AUC@19.5k |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ALL | complete-graph forest (HADAPT) | 5 | 0.925 ± 0.003 | 0.642 ± 0.016 | 0.999 ± 0.001 | 0.268 ± 0.008 | 1.000 ± 0.000 | 1.000 ± 0.000 | 17 | 0.488 ± 0.192 | 0.576 ± 0.088 | 0.567 ± 0.079 | 0.962 ± 0.015 |
| ALL | complete-graph forest + training prefixes | 5 | 0.947 ± 0.003 | 0.742 ± 0.016 | 0.903 ± 0.045 | 0.187 ± 0.014 | 1.000 ± 0.000 | 1.000 ± 0.000 | 17 | 0.624 ± 0.118 | 0.720 ± 0.028 | 0.730 ± 0.031 | 0.984 ± 0.006 |
| ALL | **stage-wise forests** | 5 | 0.923 ± 0.007 | 0.728 ± 0.006 | 0.010 ± 0.002 | 0.005 ± 0.001 | 0.089 ± 0.020 | 0.677 ± 0.075 | 11,114 | 0.736 ± 0.041 | 0.721 ± 0.011 | 0.728 ± 0.010 | 0.988 ± 0.004 |
| GFC | complete-graph forest (HADAPT) | 5 | 0.901 ± 0.011 | 0.645 ± 0.049 | 0.998 ± 0.003 | 0.340 ± 0.012 | 1.000 ± 0.000 | 1.000 ± 0.000 | 23 | 0.628 ± 0.104 | 0.629 ± 0.064 | 0.516 ± 0.058 | 0.968 ± 0.023 |
| GFC | complete-graph forest + training prefixes | 5 | 0.935 ± 0.006 | 0.770 ± 0.023 | 0.698 ± 0.016 | 0.186 ± 0.005 | 1.000 ± 0.000 | 1.000 ± 0.000 | 23 | 0.790 ± 0.208 | 0.692 ± 0.042 | 0.744 ± 0.031 | 0.993 ± 0.006 |
| GFC | **stage-wise forests** | 5 | 0.931 ± 0.001 | 0.769 ± 0.006 | 0.019 ± 0.005 | 0.010 ± 0.003 | 0.170 ± 0.037 | 1.000 ± 0.000 | 4,968 | 0.818 ± 0.077 | 0.753 ± 0.023 | 0.760 ± 0.012 | 0.997 ± 0.004 |
| YDC | complete-graph forest (HADAPT) | 5 | 0.915 ± 0.010 | 0.545 ± 0.037 | 1.000 ± 0.000 | 0.304 ± 0.014 | 1.000 ± 0.000 | 1.000 ± 0.000 | 23 | 0.582 ± 0.066 | 0.527 ± 0.059 | 0.433 ± 0.084 | 0.740 ± 0.110 |
| YDC | complete-graph forest + training prefixes | 5 | 0.951 ± 0.003 | 0.725 ± 0.012 | 0.997 ± 0.005 | 0.199 ± 0.011 | 1.000 ± 0.000 | 1.000 ± 0.000 | 23 | 0.687 ± 0.093 | 0.680 ± 0.027 | 0.717 ± 0.012 | 0.979 ± 0.008 |
| YDC | **stage-wise forests** | 5 | 0.891 ± 0.015 | 0.717 ± 0.007 | 0.014 ± 0.007 | 0.011 ± 0.003 | 0.134 ± 0.043 | 0.585 ± 0.062 | 8,823 | 0.635 ± 0.072 | 0.692 ± 0.007 | 0.694 ± 0.012 | 0.963 ± 0.023 |

* **The forest of complete graphs** flags on average 99.8-100 % of the benign graphs at a time before the first
  attack graph is complete, and every benign graph within its first 44 edges. It "detects" every attack graph within
  its first 4-41 edges (median 17-23 edges), before the attack has done
  anything: its decisions on growing graphs carry no information, and its mean AUC along the stream comes from the
  end of the stream, when complete attack graphs are much smaller than benign graphs. Training it also on prefixes
  improves the ranking of growing graphs, not the decisions (before the first complete attack graph, 70-100 % of the
  benign graphs are flagged at a time on average, and every benign graph raises an alarm).
* **Stage-wise forests** flag on average 1.0-1.9 % of the benign graphs at a time before the first complete attack
  graph (6-13 % of the benign graphs raise at least one alarm in that period), 0.5-1.1 % of the growing benign
  graphs at a time over the whole stream, and 9-17 % of the benign graphs at least once during their life. They also
  rank graphs of the same size better than the forest of complete graphs (AUC@q).
* **The price**: with the default threshold, they flag every attack graph on GFC but only 68 % on ALL and 59 % on
  YDC while it arrives (median delay: 4,968 to 11,114 edges). At its last stage, an attack graph is compared with
  benign graphs of the same size, which are partial, and 45-53 % of the attack graphs end below the threshold. Their
  complete graphs are all flagged by the forest of complete graphs (static results above, unchanged), which is the
  decision to use when the end of a graph is known (e.g. when the process exits). A lower threshold trades alarms on
  benign graphs for detections (ALL, `model.num_devs`):

| sub-dataset | detector | splits | mean AUC along the stream | AUC before 1st complete attack | FPR before 1st complete attack | growing benign graphs flagged | benign graphs ever flagged | attack graphs flagged | median delay (edges) |
|---|---|---|---|---|---|---|---|---|---|
| ALL | stage-wise, num_devs = 1.5 | 5 | 0.923 ± 0.007 | 0.728 ± 0.006 | 0.042 ± 0.002 | 0.024 ± 0.006 | 0.306 ± 0.012 | 0.980 ± 0.018 | 7,941 |
| ALL | stage-wise, num_devs = 2.0 | 5 | 0.923 ± 0.007 | 0.728 ± 0.006 | 0.026 ± 0.003 | 0.013 ± 0.003 | 0.200 ± 0.046 | 0.911 ± 0.050 | 8,884 |
| ALL | stage-wise, num_devs = 2.5 | 5 | 0.923 ± 0.007 | 0.728 ± 0.006 | 0.017 ± 0.002 | 0.008 ± 0.001 | 0.140 ± 0.046 | 0.804 ± 0.071 | 9,565 |
| ALL | stage-wise, num_devs = 3 (default) | 5 | 0.923 ± 0.007 | 0.728 ± 0.006 | 0.010 ± 0.002 | 0.005 ± 0.001 | 0.089 ± 0.020 | 0.677 ± 0.075 | 11,114 |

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
| `experiment.tuning_fraction` | `0` | graphs (benign and attack) held out to tune the settings |
| `experiment.train_ids`, `dataset_ids` | `null` | graph lists in the format of the original script |
| `experiment.seed` | `0` | seed of every random choice (split, hash, forest, stream) |
| `embedding.M` | `512` | size of the histograms |
| `embedding.k` | `20` | length of the hashed substrings, in symbols (an edge adds 4 symbols: `k = 20` is 5 edges) |
| `embedding.window` | `sliding` | `sliding` (one substring per edge) or `tumbling` (consecutive, non-overlapping substrings) |
| `embedding.hash` | `polynomial` | `polynomial` or `legacy` (hash of the original script) |
| `model.n_estimators` | `200` | trees of the Isolation Forest |
| `model.normalize` | `log` | `log` ($`\log(1 + z)`$, L2-normalised), `l2`, `l1` or `none` (raw counts) |
| `model.threshold` | `cantelli` | `cantelli` (mean + `num_devs` std of out-of-fold benign scores), `contamination` (threshold of the forest) or `validation_quantile` |
| `model.num_devs` | `3.0` | `cantelli`: number of standard deviations |
| `model.cv_folds` | `5` | `cantelli`: folds used to score the training graphs out-of-fold |
| `model.contamination` | `auto` | contamination of the forest (used by `threshold: contamination`) |
| `model.validation_fraction` | `0` | training graphs held out from the forest (`validation_quantile`) |
| `model.target_fpr` | `0.05` | `validation_quantile`: false-positive rate on the held-out graphs |
| `model.train_on_prefixes` | `false` | also train on benign graphs after every `prefix_every` edges |
| `stagewise.enabled` | `false` | stage-wise detection: one forest and one threshold per stage ([Method](#method), step 5) |
| `stagewise.per_doubling` | `4` | stages per doubling of the number of edges |
| `stagewise.workers` | `0` | processes fitting the forests of the stages (`0`: one per CPU) |
| `stagewise.save` | `true` | write the forests of the stages to `stage_models.pkl` (~100 MB on StreamSpot) |
| `evaluation.prefix` | `true` | metrics of the test graphs truncated to the same number of edges (`AUC@q`) |
| `stream.enabled` | `true` | replay the stream; `false` only evaluates the complete test graphs (static evaluation, faster) |
| `stream.group_size` | `null` | graphs arriving together (`null` = all test graphs at once) |
| `stream.snapshot_every` | `10000` | edges between two evaluation snapshots |

`configs/streamspot_stagewise.yaml` enables stage-wise detection. `configs/streamspot_original.yaml` holds the settings of the original script (tumbling windows, $M = 25$, raw
counts, 100 trees, threshold of the forest with `contamination = 0.2`). A configuration can inherit from another
one with `extends: other.yaml`.

## Outputs of a run

| file | content |
|---|---|
| `config.yaml` | resolved configuration (`hadapt run runs/<name>/config.yaml` re-runs it) |
| `split.tsv` | training, tuning and test graphs |
| `model.pkl` | the detector (Isolation Forest, threshold, normalisation) and the hash function |
| `stage_models.pkl` | stage-wise detection: the forests and thresholds of every stage (`hadapt.stages.StagewiseDetector`) |
| `metrics.csv` | TP/FP/TN/FN, FPR, FNR, precision, recall, F1, BACC, AP, AUC every `snapshot_every` edges |
| `final_scores.csv` | anomaly score and decision of every test graph at the end of the stream, and the number of its edges seen at the first snapshot where it was flagged (`-1`: never; its number of edges if flagged with `stream.enabled: false`) |
| `summary.json` | `static`: complete test graphs scored by the forest of complete graphs; `end_of_stream`: last snapshot (the same in the original mode); `mean_over_stream`; `stream`: metrics before the first complete attack graph, alarms on growing benign graphs, graphs ever flagged, detection delays; `prefix` / `prefix_auc` / `prefix_auc_stages`: graphs truncated to the same size (AUC at the stages closest to 5k, 10k, 15k and 20k edges, and these stages); tuning results, timings |
| `metrics.png` | AUC, BACC and AP along the stream |
| `log.txt` | log of the run |

`hadapt summarize runs/*` prints a Markdown table of several runs (`--aggregate`: mean ± std over seeds; `--stream`:
the stream and prefix-matched metrics instead of the static ones).

## Using HADAPT on a live stream

The experiments are vectorised (the histogram of a graph only depends on its own edges, so the stream is replayed
from per-graph prefix counts), but they compute exactly what the edge-by-edge algorithm computes, which is also
provided:

```python
import pickle
from hadapt.embedding import OnlineEmbedder

saved = pickle.load(open("runs/streamspot_ALL_M512_k20_seed0/model.pkl", "rb"))
detector, embedder = saved["detector"], OnlineEmbedder(saved["hasher"])

for gid, src, src_type, dst, dst_type, e_type in stream:          # your edge source
    z = embedder.add_edge(gid, src, src_type, dst, dst_type, e_type)
    if detector.predict(z[None, :])[0]:
        print("APT alert on graph", gid)
```

`OnlineEmbedder` keeps, for each graph, its last $k/4$ edges and its histogram, and updates the histogram in
$O(k)$ per edge. With stage-wise detection, a graph is scored only when its number of edges is a stage:

```python
from collections import Counter

saved = pickle.load(open("runs/streamspot_ALL_M512_k20_stagewise_seed0/stage_models.pkl", "rb"))
stagewise, embedder = saved["stagewise"], OnlineEmbedder(saved["hasher"])
stage_set, n_edges = set(stagewise.grid(2**40).tolist()), Counter()

for gid, src, src_type, dst, dst_type, e_type in stream:
    z = embedder.add_edge(gid, src, src_type, dst, dst_type, e_type)
    n_edges[gid] += 1
    n = n_edges[gid]
    if n in stage_set and stagewise.predict(n, z[None, :])[0]:
        print("APT alert on graph", gid, "after", n, "edges")
```

## Repository layout

```text
hadapt/
  config.py       configuration, dataset description
  data.py         fast loading of the edge stream (PyArrow), cache, sampling
  embedding.py    edge encoding, string hashing, histograms, OnlineEmbedder
  stream.py       simulation of the interleaved stream and of the histograms along it
  model.py        Isolation Forest detector and decision thresholds
  stages.py       stage-wise detection (one detector per graph size)
  splits.py       training / tuning / test graphs
  evaluation.py   metrics
  pipeline.py     end-to-end experiment
  synthetic.py    synthetic graph-stream generator
configs/          StreamSpot and synthetic configurations
scripts/          reproduce.sh, reproduce_stagewise.sh (every experiment of this README)
tests/            pytest suite
data/             datasets (not versioned)
```

## Changes with respect to the article and the original script

This implementation keeps the principle of HADAPT (edge encoding with structural/temporal codes, hashing of
$k$-symbol substrings into a constant-size histogram, Isolation Forest trained on benign graphs) and changes the
following points, which were chosen on development splits (see the protocol above):

* **Sliding substrings.** A substring is hashed for every edge (the last $k/4$ edges) instead of cutting the string
  into consecutive, non-overlapping substrings: the histogram no longer depends on where the cuts fall, and it gets
  one count per edge. The cost per edge, $`O(k)`$, and the memory per graph, $`O(M + k)`$, are unchanged.
* **Larger histograms**: $M = 512$ instead of 25, i.e. fewer collisions between substrings.
* **Damped, normalised histograms**: $`\log(1 + z_G)`$ normalised to unit length, i.e. graphs are compared with the
  cosine similarity of their damped histograms; with raw counts the size of a graph dominates its histogram.
* **Calibrated threshold**: $`\mu + 3\sigma`$ of the out-of-fold scores of the benign training graphs, instead of the threshold implied by `contamination = 0.2` (which, by construction, flags about 20 % of benign
  graphs).
* **200 trees** instead of 100, trained on all the training graphs.

* **Stage-wise detection** (optional, new): one forest per graph size for growing graphs
  ([Method](#method), step 5), and metrics of the stream beyond the per-snapshot ones (before the first complete
  attack graph, graphs ever flagged, detection delays, graphs truncated to the same size).

The settings of the original script remain available (`configs/streamspot_original.yaml`). The rest of the
original `HADAPT.py` (still in the git history) was rewritten into a package:

* **Same embedding.** With `window: tumbling` and `hash: legacy`, the histograms are identical, bit for bit, to those
  of the original script (`tests/test_embedding.py` runs the original code). The vectorised embedding is checked
  against the edge-by-edge `OnlineEmbedder`.
* **Same streaming protocol.** All test graphs evolve together; the next edge comes from a graph drawn uniformly
  among the graphs that still have edges. The stream is simulated exactly, but without a Python loop per edge.
* **Reproducibility.** The original script used unseeded `random.choice` and an unseeded Isolation Forest; every
  random choice is now derived from `experiment.seed`, and identical runs give identical files (tested).
* **Decision threshold of the original script.** Its threshold search had an indentation error (only the last
  candidate was evaluated) and used validation graphs that were all benign, so the threshold was always the one
  implied by `contamination = 0.2`; this is `threshold: contamination` here.
* **Scale.** The original script converted every edge into a Python dictionary and looked up the position of the
  graph in a list at every edge, which does not scale to the 92.5 M edges of StreamSpot. The stream is now parsed
  with PyArrow in ~14 s (~4 s from the cache).
* **Evaluation.** Metrics are computed on the graphs that have started to arrive (the original also scored graphs
  that had not received any edge), the end-of-stream (static) evaluation is reported explicitly, F1 and precision
  were added, and the results CSV no longer has 3 column names for 5 columns.
* **Data splits.** Training / tuning / test graphs are drawn from the dataset description (25 % of the benign
  graphs for training, optional tuning set and attack subsampling) instead of two hand-made id files, which are
  still accepted.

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
