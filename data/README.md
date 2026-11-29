# Data

The edge streams are too large for the repository; put them in this directory
(or point `dataset.edges` / `--edges` to them).

## StreamSpot (`streamspot-dataset-001.tsv`)

Provenance graphs of 7 activities, 100 graphs each (graph `g` belongs to activity `g // 100`):

| gids    | activity              | type   |
|---------|-----------------------|--------|
| 0-99    | watching YouTube      | benign |
| 100-199 | checking Gmail        | benign |
| 200-299 | playing a video game  | benign |
| 300-399 | drive-by download     | attack |
| 400-499 | downloading files     | benign |
| 500-599 | browsing CNN news     | benign |
| 600-699 | Java attack           | attack |

* Download: <https://drive.google.com/drive/folders/1Kp3JQsZz2X61efHU4mTEWHdF-ZSun8ad>
  (original StreamSpot data: <https://github.com/sbustreamspot/sbustreamspot-data>)
* Expected file: `data/streamspot-dataset-001.tsv`, 92,555,343 edges, 2.35 GB
* SHA-256: `973bdb452b55763dda15b96a02eae586783c016bae58060c509842c4373d071a`

## Format

One directed labeled edge per line, tab separated:

```
<source id> <source type> <destination id> <destination type> <edge type> <graph id>
```

Edges with the same graph id belong to the same graph, in temporal order; edges
of different graphs may be interleaved.

## Original split files

The original script read the training graphs and all the graphs of a dataset
from two files with one graph id per line. They can still be used with
`--set experiment.train_ids=FILE --set experiment.dataset_ids=FILE`.

## Synthetic data

`hadapt synthetic --out data/synthetic.tsv` generates a small synthetic stream
(80 graphs, ~170k edges) used by `configs/synthetic.yaml` and the tests.
