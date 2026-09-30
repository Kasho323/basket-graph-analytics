"""Task 2: Market Basket Analysis utilities (graph-based, no external ML).

Each function documents time complexity to support the assignment's design justification.
"""

from __future__ import annotations

import csv
import logging
from collections import Counter, deque
from collections.abc import Iterable
from itertools import combinations
from pathlib import Path

Graph = dict[str, dict[str, int]]
LOGGER = logging.getLogger(__name__)


def load_transactions(file_path: str | Path) -> list[list[str]]:
    """Parse CSV rows into baskets.

    Handles comma/semicolon separated cells, trims whitespace, and skips empty items.
    Robustness: silently skips malformed rows instead of failing the entire load.
    Time Complexity: O(N * M) where N is rows and M is cells per row.
    """

    path = Path(file_path)
    baskets: list[list[str]] = []
    with path.open(newline="", encoding="utf-8", errors="ignore") as fh:
        reader = csv.reader(fh)
        for row in reader:
            try:
                items: list[str] = []
                for cell in row:
                    if ";" in cell:
                        parts = [p.strip() for p in cell.split(";") if p.strip()]
                        items.extend(parts)
                    else:
                        cell_strip = cell.strip()
                        if cell_strip:
                            items.append(cell_strip)
                if items:
                    baskets.append(items)
            except Exception:
                # Skip malformed row to keep processing large files robustly.
                LOGGER.exception("Skipping a malformed CSV row.")
                continue
    return baskets


def build_graph(baskets: Iterable[Iterable[str]]) -> Graph:
    """Build an undirected weighted co-occurrence graph.

    Nodes are items; edges store co-purchase counts. Duplicate items in a basket are
    de-duplicated before counting to avoid inflating support.
    Time Complexity: O(T * L^2) where T is baskets and L is unique items per basket.
    """

    graph: Graph = {}
    for basket in baskets:
        unique_items = list(dict.fromkeys(basket))
        for a, b in combinations(unique_items, 2):
            graph.setdefault(a, {}).setdefault(b, 0)
            graph.setdefault(b, {}).setdefault(a, 0)
            graph[a][b] += 1
            graph[b][a] += 1
        for item in unique_items:
            graph.setdefault(item, {})
    return graph


def bfs(graph: Graph, start: str) -> list[str]:
    """Breadth-first traversal with deterministic neighbor order.

    Returns empty list if start is missing.
    Time Complexity: O(V + E) where V is nodes, E is edges.
    """

    if start not in graph:
        return []
    visited = {start}
    order: list[str] = []
    q: deque[str] = deque([start])
    while q:
        node = q.popleft()
        order.append(node)
        for nbr in sorted(graph[node].keys()):
            if nbr not in visited:
                visited.add(nbr)
                q.append(nbr)
    return order


def dfs(graph: Graph, start: str) -> list[str]:
    """Depth-first traversal with deterministic neighbor order.

    Returns empty list if start is missing.
    Time Complexity: O(V + E) where V is nodes, E is edges.
    """

    if start not in graph:
        return []
    visited = set()
    order: list[str] = []

    def _visit(node: str) -> None:
        visited.add(node)
        order.append(node)
        for nbr in sorted(graph[node].keys()):
            if nbr not in visited:
                _visit(nbr)

    _visit(start)
    return order


def mine_pairs(
    baskets: Iterable[Iterable[str]], top_k: int = 5, min_support: int = 1
) -> list[tuple[tuple[str, str], int]]:
    """Mine frequent item pairs with optional top-K truncation.

    Time Complexity: O(T * L^2) to count pairs (T baskets, L unique items per basket)
    plus O(P log P) to sort P surviving pairs.
    """

    counts: Counter[tuple[str, str]] = Counter()
    for basket in baskets:
        unique_items = list(dict.fromkeys(basket))
        for a, b in combinations(sorted(unique_items), 2):
            counts[(a, b)] += 1
    results = [(pair, cnt) for pair, cnt in counts.items() if cnt >= min_support]
    results.sort(key=lambda x: (-x[1], x[0]))
    if top_k > 0:
        results = results[:top_k]
    return results


def recommend(
    item: str, pair_counts: Iterable[tuple[tuple[str, str], int]], top_k: int = 5, min_support: int = 1
) -> list[tuple[str, int]]:
    """Recommend companion items using mined pair counts.

    Time Complexity: O(P) to scan P pairs, plus O(R log R) to sort R candidates.
    """

    candidates: list[tuple[str, int]] = []
    for (a, b), cnt in pair_counts:
        if cnt < min_support:
            continue
        if a == item:
            candidates.append((b, cnt))
        elif b == item:
            candidates.append((a, cnt))
    candidates.sort(key=lambda x: (-x[1], x[0]))
    if top_k > 0:
        candidates = candidates[:top_k]
    return candidates


def neighbors_at_depth(graph: Graph, start: str, depth: int) -> list[str]:
    """Return nodes exactly at a given BFS depth from start.

    Useful for "indirect association" queries (e.g., 2-hop related items).
    Time Complexity: O(V + E) up to the requested depth.
    """

    if start not in graph or depth < 1:
        return []
    q: deque[tuple[str, int]] = deque([(start, 0)])
    visited = {start}
    result: list[str] = []
    while q:
        node, dist = q.popleft()
        if dist == depth:
            result.append(node)
            continue
        if dist > depth:
            break
        for nbr in sorted(graph[node].keys()):
            if nbr not in visited:
                visited.add(nbr)
                q.append((nbr, dist + 1))
    return [n for n in result if n != start]
