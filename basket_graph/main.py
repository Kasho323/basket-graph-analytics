"""CLI for Task 2 market-basket analysis on the supermarket dataset.

Features: graph-based co-occurrence, BFS/DFS traversal, frequent pair mining, and item recommendations.
Extensions: two-hop association lookup and top-edge visualization.

Usage examples (run from repo root):
    ./.venv/Scripts/python -m basket_graph.main --data basket_graph/data/Supermarket_dataset_PAI.csv --item "whole milk"
    ./.venv/Scripts/python -m basket_graph.main --data basket_graph/data/Supermarket_dataset_PAI.csv --top-k 5 --min-support 3
    ./.venv/Scripts/python -m basket_graph.main --data basket_graph/data/Supermarket_dataset_PAI.csv --pair "whole milk" "yogurt"
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from math import tau
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from basket_graph import basket

BasketList = List[List[str]]


def _normalize_item(text: str) -> str:
    return text.strip().lower()


def load_supermarket_baskets(path: Path) -> BasketList:
    """Load the supermarket CSV and group rows into baskets by (member_number, date)."""

    baskets_by_key: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8", errors="ignore") as fh:
        reader = csv.DictReader(fh)
        required = {"member_number", "date", "itemdescription"}
        headers = {h.lower() for h in reader.fieldnames or []}
        missing = required - headers
        if missing:
            raise ValueError(
                f"CSV missing columns: {sorted(missing)}; required: Member_number, Date, itemDescription"
            )
        for row in reader:
            member = _normalize_item(row.get("Member_number", ""))
            date = row.get("Date", "").strip()
            item = _normalize_item(row.get("itemDescription", ""))
            if not member or not date or not item:
                continue
            baskets_by_key[(member, date)].append(item)
    return list(baskets_by_key.values())


def analyze(
    data_path: Path,
    top_k: int = 3,
    min_support: int = 2,
    query_item: str | None = None,
    pair_check: Tuple[str, str] | None = None,
    two_hop_item: str | None = None,
    visualize_top_edges: int | None = None,
    visualize_output: Path | None = None,
) -> None:
    baskets = load_supermarket_baskets(data_path)
    print(f"Loaded basket count: {len(baskets)}")

    graph = basket.build_graph(baskets)
    pairs_all = basket.mine_pairs(baskets, top_k=0, min_support=min_support)  # 0 = no truncation, keep order

    # Top-K pairs
    print("Question 1: What are the top product bundles?")
    top_pairs = pairs_all[:top_k] if top_k > 0 else pairs_all
    print(f"Top {top_k} frequent pairs (support >= {min_support}):")
    for (a, b), cnt in top_pairs:
        print(f"  ({a}, {b}) -> {cnt}")
    print("\n\n\n")

    # Recommendations
    if query_item:
        q_norm = _normalize_item(query_item)
        print(f"Question 2: Which items are frequently bought with '{query_item}'?")
        recs = basket.recommend(q_norm, pairs_all, top_k=top_k, min_support=min_support)
        print(f"Recommendations for '{query_item}' (Top {top_k}, support >= {min_support}):")
        for item, cnt in recs:
            print(f"  {item} -> {cnt}")
        if not recs:
            print("  No recommendations (item missing or support too high)")
        print("\n\n\n")

    # Pair co-occurrence lookup
    if pair_check:
        x, y = (_normalize_item(pair_check[0]), _normalize_item(pair_check[1]))
        count_lookup = {(a, b): cnt for (a, b), cnt in pairs_all}
        key = tuple(sorted((x, y)))
        print(f"Question 3: Do '{pair_check[0]}' and '{pair_check[1]}' co-occur often?")
        cnt = count_lookup.get(key, 0)
        print(f"Co-occurrence: ({pair_check[0]}, {pair_check[1]}) count = {cnt}")
        print("\n\n\n")

    # Two-hop associations (distance-2 via BFS)
    if two_hop_item:
        start = _normalize_item(two_hop_item)
        depth2 = basket.neighbors_at_depth(graph, start, depth=2)
        print(f"Two-hop associations from '{two_hop_item}' (distance=2): {depth2}")

    # Show BFS/DFS (start from query item if present, else first node)
    start_node = None
    if query_item and _normalize_item(query_item) in graph:
        start_node = _normalize_item(query_item)
    elif graph:
        start_node = next(iter(graph.keys()))
    if start_node:
        print(f"BFS from {start_node}: {basket.bfs(graph, start_node)[:10]} ...")
        print(f"DFS from {start_node}: {basket.dfs(graph, start_node)[:10]} ...")
        print("\n\n\n")

    # Visualization: top edges by weight
    if visualize_top_edges and visualize_top_edges > 0:
        output = visualize_output or Path("basket_top_edges.png")
        render_top_edges(graph, top_n=visualize_top_edges, output_path=output)
        print(f"Saved top-{visualize_top_edges} edge visualization to {output}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Supermarket basket analysis (Task 2)")
    parser.add_argument("--data", type=Path, default=Path("basket_graph/data/Supermarket_dataset_PAI.csv"), help="Path to data CSV")
    parser.add_argument("--top-k", type=int, default=3, help="Top-K for pairs and recommendations; 0 means all")
    parser.add_argument("--min-support", type=int, default=2, help="Minimum support threshold")
    parser.add_argument("--item", type=str, default=None, help="Item to get recommendations for")
    parser.add_argument("--pair", nargs=2, metavar=("ITEM_A", "ITEM_B"), help="Check co-occurrence count of two items")
    parser.add_argument("--two-hop", type=str, default=None, help="Find distance-2 associations for this item")
    parser.add_argument("--viz-top-edges", type=int, default=0, help="If >0, plot top-N strongest edges to PNG")
    parser.add_argument("--viz-output", type=Path, default=None, help="Optional output path for visualization PNG")
    return parser.parse_args()


def render_top_edges(graph: basket.Graph, top_n: int, output_path: Path) -> None:
    """Render the top-N strongest edges to a PNG using a simple circular layout."""

    import matplotlib.pyplot as plt

    # Collect unique edges (a < b) with weights
    edges: List[Tuple[str, str, int]] = []
    for a, nbrs in graph.items():
        for b, w in nbrs.items():
            if a < b:
                edges.append((a, b, w))
    edges.sort(key=lambda e: -e[2])
    edges = edges[:top_n]
    if not edges:
        print("No edges to visualize.")
        return

    nodes = sorted({n for e in edges for n in e[:2]})
    n = len(nodes)
    # Simple circular layout
    positions = {}
    for idx, node in enumerate(nodes):
        angle = (idx / n) * tau
        positions[node] = (1.5 * (1 + 0.8 * float(__import__('math').cos(angle))), 1.5 * (1 + 0.8 * float(__import__('math').sin(angle))))

    plt.figure(figsize=(8, 8))
    for a, b, w in edges:
        x0, y0 = positions[a]
        x1, y1 = positions[b]
        plt.plot([x0, x1], [y0, y1], linewidth=1 + w / edges[0][2], alpha=0.7, color="steelblue")
        plt.text((x0 + x1) / 2, (y0 + y1) / 2, str(w), fontsize=8, ha="center", va="center", color="darkred")
    plt.scatter([positions[n][0] for n in nodes], [positions[n][1] for n in nodes], s=120, color="orange")
    for node in nodes:
        x, y = positions[node]
        plt.text(x, y, node, fontsize=9, ha="center", va="center", color="black")
    plt.axis("off")
    plt.title(f"Top {top_n} strongest edges")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def main() -> None:
    args = _parse_args()
    analyze(
        data_path=args.data,
        top_k=args.top_k,
        min_support=args.min_support,
        query_item=args.item,
        pair_check=tuple(args.pair) if args.pair else None,
        two_hop_item=args.two_hop,
        visualize_top_edges=args.viz_top_edges,
        visualize_output=args.viz_output,
    )


if __name__ == "__main__":
    main()
