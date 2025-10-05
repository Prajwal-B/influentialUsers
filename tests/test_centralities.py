"""Tests for centrality functions."""
import networkx as nx

from src.centralities import (
    compute_degree,
    compute_pagerank,
    compute_closeness,
    compute_betweenness,
)


def small_graph():
    # Triangle plus extra leaf
    G = nx.Graph()
    edges = [("A", "B"), ("B", "C"), ("C", "A"), ("C", "D")]
    G.add_edges_from(edges)
    return G


def test_compute_degree():
    G = small_graph()
    degrees = compute_degree(G)
    assert degrees["A"] == 2
    assert degrees["B"] == 2
    assert degrees["C"] == 3
    assert degrees["D"] == 1


def test_compute_pagerank_sum_to_one():
    G = small_graph()
    pr = compute_pagerank(G, alpha=0.85)
    s = sum(pr.values())
    assert abs(s - 1.0) < 1e-6
    assert set(pr.keys()) == set(G.nodes())


def test_compute_closeness_nonnegative():
    G = small_graph()
    cl = compute_closeness(G)
    assert all(v >= 0 for v in cl.values())


def test_compute_betweenness_exact_vs_approx():
    G = small_graph()
    exact = compute_betweenness(G)
    approx = compute_betweenness(G, k=2, seed=42)
    assert set(exact.keys()) == set(approx.keys())
    # Values should be floats
    assert all(isinstance(v, float) for v in exact.values())
