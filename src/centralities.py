"""Centrality computations.

Provides simple wrappers around NetworkX centrality functions with
consistent signatures used by the rest of the project.

Functions
---------
- compute_degree(G)
- compute_pagerank(G, **kwargs)
- compute_closeness(G)
- compute_betweenness(G, k=None, seed=None)

Example
-------
>>> import networkx as nx
>>> from src.centralities import compute_degree, compute_pagerank
>>> G = nx.path_graph(4)
>>> compute_degree(G)
{0: 1, 1: 2, 2: 2, 3: 1}
>>> compute_pagerank(G, alpha=0.85)
{0: 0.203..., 1: 0.296..., 2: 0.296..., 3: 0.203...}
"""
from typing import Dict, Optional, Iterable, Any
import logging
import random

import networkx as nx

logger = logging.getLogger(__name__)


def compute_degree(G: nx.Graph) -> Dict[Any, int]:
    """Compute (simple) degree for every node in G.

    Parameters
    ----------
    G : networkx.Graph
        Input graph (undirected or directed). For directed graphs this returns
        the sum of in_degree + out_degree via NetworkX's degree view.

    Returns
    -------
    dict
        Mapping node -> degree (integer).

    """
    logger.debug("Computing degree centrality (raw degree counts).")
    # networkx.degree returns a DegreeView mapping node->degree
    return dict(G.degree())


def compute_pagerank(G: nx.Graph, **kwargs) -> Dict[Any, float]:
    """Compute PageRank scores.

    Parameters
    ----------
    G : networkx.Graph
        Input graph.
    **kwargs :
        Passed to networkx.pagerank (e.g., alpha=0.85, max_iter=100, tol=1e-06).

    Returns
    -------
    dict
        Mapping node -> pagerank score (float).

    Notes
    -----
    Uses NetworkX implementation. For large graphs consider using sparse
    implementations or external libraries.
    """
    logger.debug("Computing PageRank with kwargs=%s", kwargs)
    # default damping factor commonly used is 0.85
    if "alpha" not in kwargs:
        kwargs["alpha"] = 0.85
    return nx.pagerank(G, **kwargs)


def compute_closeness(G: nx.Graph) -> Dict[Any, float]:
    """Compute closeness centrality.

    Parameters
    ----------
    G : networkx.Graph
        Input graph.

    Returns
    -------
    dict
        Mapping node -> closeness centrality (float).

    Notes
    -----
    For disconnected graphs, NetworkX computes normalized closeness per
    connected component; see networkx.closeness_centrality behavior.
    """
    logger.debug("Computing closeness centrality.")
    return nx.closeness_centrality(G)


def compute_betweenness(G: nx.Graph, k: Optional[int] = None, seed: Optional[int] = None) -> Dict[Any, float]:
    """Compute betweenness centrality.

    Parameters
    ----------
    G : networkx.Graph
        Input graph.
    k : int or None
        If k is specified, use k node samples to approximate betweenness
        (faster for large graphs). If None, exact betweenness is computed.
    seed : int or None
        If provided, used to seed the random sampling for reproducibility
        when k is set.

    Returns
    -------
    dict
        Mapping node -> betweenness centrality (float).

    Implementation notes
    --------------------
    NetworkX provides an approximation when k is passed to
    `nx.betweenness_centrality`. We wrap that for a consistent interface.
    """
    if k is not None:
        # Ensure reproducibility when seed provided.
        if seed is not None:
            logger.debug("Seeding randomness for betweenness sampling with seed=%s", seed)
            random.seed(seed)
        logger.debug("Computing approximate betweenness with k=%s", k)
        # networkx.betweenness_centrality accepts k and seed in newer versions.
        try:
            # prefer passing seed through networkx if available
            return nx.betweenness_centrality(G, k=k, seed=seed)
        except TypeError:
            # older networkx may not accept seed parameter; pick k nodes manually
            logger.debug("networkx.betweenness_centrality does not accept 'seed' param; sampling manually.")
            nodes = list(G.nodes())
            if k >= len(nodes):
                return nx.betweenness_centrality(G)
            sample = random.sample(nodes, k)
            return nx.betweenness_centrality(G, k=sample)
    else:
        logger.debug("Computing exact betweenness centrality (k=None).")
        return nx.betweenness_centrality(G)
