"""Benchmark graph-based vs naive co-occurrence lookup for Task 2.

This script is for report evidence (Evaluation/Scalability). It compares:
- Graph-based recommendations (precompute graph once, then query repeatedly)
- Naive scan: for each query, scan all baskets to compute co-occurrence counts on the fly

Run from repo root:
    ./.venv/Scripts/python -m basket_graph.benchmark --data basket_graph/data/Supermarket_dataset_PAI.csv --item "whole milk" --trials 500
"""

from __future__ import annotations

import argparse
import time
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from basket_graph import basket
from basket_graph.main import load_supermarket_baskets


def naive_recommend(baskets: Iterable[Iterable[str]], item: str, top_k: int = 5, min_support: int = 1):
    counts: Counter[str] = Counter()
    for basket_items in baskets:
        if item not in basket_items:
            continue
        for other in basket_items:
            if other == item:
                continue
            counts[other] += 1
    results = [(k, v) for k, v in counts.items() if v >= min_support]
    results.sort(key=lambda x: (-x[1], x[0]))
    if top_k > 0:
        results = results[:top_k]
    return results


def run_benchmark(data_path: Path, item: str, trials: int, top_k: int, min_support: int) -> None:
    baskets: list[list[str]] = load_supermarket_baskets(data_path)

    # Graph-based: build once, then query repeatedly
    t0 = time.perf_counter()
    pairs_all = basket.mine_pairs(baskets, top_k=0, min_support=min_support)
    graph_build_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(trials):
        basket.recommend(item, pairs_all, top_k=top_k, min_support=min_support)
    graph_query_time = time.perf_counter() - t1

    # Naive scan per query
    t2 = time.perf_counter()
    for _ in range(trials):
        naive_recommend(baskets, item, top_k=top_k, min_support=min_support)
    naive_query_time = time.perf_counter() - t2

    print(f"Baskets: {len(baskets)}; Trials: {trials}; Item: {item}")
    print(f"Graph build time: {graph_build_time:.4f}s")
    print(f"Graph recommend total for {trials} queries: {graph_query_time:.4f}s")
    print(f"Naive recommend total for {trials} queries: {naive_query_time:.4f}s")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark graph vs naive recommendations")
    parser.add_argument("--data", type=Path, default=Path("basket_graph/data/Supermarket_dataset_PAI.csv"), help="Path to data CSV")
    parser.add_argument("--item", type=str, default="whole milk", help="Item to query")
    parser.add_argument("--trials", type=int, default=500, help="Number of repeated queries")
    parser.add_argument("--top-k", type=int, default=5, help="Top-K for recommendations")
    parser.add_argument("--min-support", type=int, default=2, help="Minimum support")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    run_benchmark(
        data_path=args.data,
        item=args.item,
        trials=args.trials,
        top_k=args.top_k,
        min_support=args.min_support,
    )


if __name__ == "__main__":
    main()
