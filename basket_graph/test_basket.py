import tempfile
from pathlib import Path

import pytest

from basket_graph import basket


def test_load_transactions_parses_csv_rows():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "tx.csv"
        p.write_text("milk,bread\nmilk;butter\n", encoding="utf-8")
        baskets = basket.load_transactions(p)
    assert baskets == [["milk", "bread"], ["milk", "butter"]]


def test_build_graph_and_traversals():
    baskets = [["a", "b", "c"], ["a", "c"], ["b", "c"]]
    g = basket.build_graph(baskets)
    # weights
    assert g["a"]["c"] == 2
    assert g["b"]["c"] == 2
    # traversals (deterministic sorted neighbors)
    assert basket.bfs(g, "a") == ["a", "b", "c"]
    assert basket.dfs(g, "a") == ["a", "b", "c"]


def test_mine_pairs_and_recommend():
    baskets = [["milk", "bread"], ["milk", "butter"], ["milk", "bread"], ["bread", "butter"]]
    pairs = basket.mine_pairs(baskets, top_k=3, min_support=1)
    assert pairs[0][0] == ("bread", "milk") and pairs[0][1] == 2
    recs = basket.recommend("milk", pairs, top_k=2, min_support=1)
    assert recs == [("bread", 2), ("butter", 1)]


def test_mine_pairs_respects_min_support_and_sorting():
    baskets = [["a", "b"], ["a", "b"], ["a", "c"]]
    pairs = basket.mine_pairs(baskets, top_k=5, min_support=2)
    assert pairs == [(("a", "b"), 2)]
    recs = basket.recommend("a", pairs, top_k=5, min_support=2)
    assert recs == [("b", 2)]


def test_bfs_dfs_missing_node_returns_empty():
    g = {"x": {}}
    assert basket.bfs(g, "y") == []
    assert basket.dfs(g, "y") == []
