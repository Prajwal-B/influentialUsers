"""Tests for diffusion functions."""
import networkx as nx

from src.diffusion import independent_cascade, evaluate_seed_strategies


def line_graph():
    return nx.path_graph(4)  # nodes 0-1-2-3


def test_independent_cascade_deterministic():
    G = line_graph()
    activated = independent_cascade(G, seeds=[0], propagation_prob=1.0, max_steps=10)
    assert activated == {0, 1, 2, 3}

    activated2 = independent_cascade(G, seeds=[3], propagation_prob=1.0, max_steps=10)
    assert activated2 == {0, 1, 2, 3}


def test_evaluate_seed_strategies_runs():
    G = line_graph()
    rankings = {
        "degree": {n: d for n, d in G.degree()},
        "pagerank": {n: 1 / G.number_of_nodes() for n in G.nodes()},
    }
    df = evaluate_seed_strategies(G, rankings, k=1, trials=5, p=1.0, max_steps=10, n_jobs=1)
    assert set(df["strategy"]) == {"degree", "pagerank"}
    assert all("mean_spread" in df.columns for _ in df.itertuples())
    assert all(df["mean_spread"] > 0)
