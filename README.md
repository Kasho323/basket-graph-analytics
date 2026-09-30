# Basket Graph Analytics

[![CI](https://github.com/Kasho323/basket-graph-analytics/actions/workflows/ci.yml/badge.svg)](https://github.com/Kasho323/basket-graph-analytics/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Graph-based market-basket analysis on supermarket transaction data: build an undirected weighted co-occurrence graph, mine frequent pairs, recommend companion items, find indirect (two-hop) associations, and visualise the strongest edges.

A standalone graph-analytics project extracted from archived coursework.

[Quick start](#quick-start) · [Components](#components) · [Benchmark](#benchmark) · [Tests](#tests)

## Quick start

Use Python 3.11 or 3.12, as configured in CI. From the repository root:

```sh
python -m pip install -r requirements.txt
python -m basket_graph.main --data basket_graph/data/Supermarket_dataset_PAI.csv --item "whole milk" --top-k 3 --min-support 5
```

The CLI groups the bundled transaction data into baskets and reports co-purchase associations. Results are association counts, not personalised purchase probabilities.

```mermaid
flowchart LR
    Rows[Transaction rows] --> Baskets[Baskets by member and date]
    Baskets --> Pairs[Co-occurrence counts]
    Pairs --> Graph[Weighted item graph]
    Graph --> Related[Neighbours and two-hop associations]
    Pairs --> Ranked[Ranked companion items]
```

---

## Why graphs (and not Apriori)

Classical association-rule mining (Apriori, FP-Growth) operates on itemset support thresholds. A weighted co-occurrence graph gives the same frequent-pair information *plus*:

- **Direct adjacency access** — a graph dictionary can locate an item’s neighbour map without rescanning the original transactions. Filtering and ranking its neighbours still take work.
- **Cheap two-hop traversal** — "what's two steps from X" is a depth-2 BFS, useful for cross-category recommendations the pure pairwise view misses.
- **Visualisable** — the strongest edges form an interpretable network rather than a flat list of pairs.

The trade-off: the graph holds only pairwise edges, so triple-or-larger frequent itemsets are lost. For grocery-style basket data where most signal is pairwise, this is a worthwhile simplification — and the included [`benchmark.py`](basket_graph/benchmark.py) measures it concretely against a naive scan baseline.

---

## What it does

```bash
# Top-3 items frequently bought with whole milk
python -m basket_graph.main --data basket_graph/data/Supermarket_dataset_PAI.csv \
  --item "whole milk" --top-k 3 --min-support 5

# Top-5 most frequent pairs in the dataset
python -m basket_graph.main --data basket_graph/data/Supermarket_dataset_PAI.csv \
  --top-k 5 --min-support 3

# Co-occurrence count for two specific items
python -m basket_graph.main --data basket_graph/data/Supermarket_dataset_PAI.csv \
  --pair "whole milk" "yogurt" --min-support 1

# Indirect associations (distance-2 neighbours) and visualisation
python -m basket_graph.main --data basket_graph/data/Supermarket_dataset_PAI.csv \
  --two-hop "whole milk" --viz-top-edges 20 --viz-output basket_top_edges.png
```

---

## Components

| File | Role |
|---|---|
| [`basket_graph/basket.py`](basket_graph/basket.py) | Graph construction, BFS/DFS, frequent pair mining, recommendation |
| [`basket_graph/main.py`](basket_graph/main.py) | CLI entry that answers the assignment questions on the real dataset |
| [`basket_graph/benchmark.py`](basket_graph/benchmark.py) | Performance comparison: graph-based recommendation vs naive linear scan |
| [`basket_graph/test_basket.py`](basket_graph/test_basket.py) | pytest suite (TDD-style) covering graph construction, traversal, mining, and recommendation |

---

## Data

`basket_graph/data/Supermarket_dataset_PAI.csv` — one item per row with `Member_number`, `Date`, `itemDescription`. Loader groups rows into baskets by `(member, date)` before building the graph.

---

## Benchmark

```bash
python -m basket_graph.benchmark --data basket_graph/data/Supermarket_dataset_PAI.csv \
  --item "whole milk" --trials 500 --top-k 5 --min-support 2
```

Compares repeated graph-based queries with the list-scan baseline on the bundled dataset. Run the command to obtain measurements for your environment; no fixed speedup is claimed here.

Complexity depends on the entry point. `basket.py::recommend` scans pair counts and sorts candidates: O(P + R log R), where P is the number of input pairs and R the number of candidate companions. Dictionary adjacency access is not the complexity of the entire recommendation operation.

---

## Tests

The automated suite covers graph construction, traversal, pair mining, and recommendation. The CI badge reports the latest workflow result.

```bash
pytest -q
```

CI runs lint (ruff) and tests on Python 3.11 and 3.12.

---

## Project layout

```
basket-graph-analytics/
├── basket_graph/
│   ├── __init__.py
│   ├── basket.py          # graph + traversal + mining
│   ├── main.py            # CLI
│   ├── benchmark.py       # performance comparison
│   ├── test_basket.py     # pytest suite
│   └── data/
│       └── Supermarket_dataset_PAI.csv
├── .github/workflows/ci.yml
├── requirements.txt
└── LICENSE
```

---

## License

MIT — see [LICENSE](LICENSE).
