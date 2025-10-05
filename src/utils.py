"""Utility functions for evaluation and correlation.

Includes:
- jaccard_topk
- spearman_corr_dicts / spearman_correlation

Example
-------
>>> from src.utils import jaccard_topk, spearman_corr_dicts
>>> d1 = {1: 0.9, 2: 0.5, 3: 0.1}
>>> d2 = {1: 0.8, 2: 0.6, 3: 0.2}
>>> jaccard_topk(d1, d2, k=2)
1.0
>>> spearman_corr_dicts(d1, d2)
1.0
"""
from typing import Dict, Any
import logging

import numpy as np
from scipy.stats import spearmanr

logger = logging.getLogger(__name__)


def jaccard_topk(scores1: Dict[Any, float], scores2: Dict[Any, float], k: int = 10) -> float:
    """Compute Jaccard similarity between top-k nodes of two rankings.

    Parameters
    ----------
    scores1, scores2 : dict
        Node -> score dictionaries.
    k : int
        Top-k cutoff.

    Returns
    -------
    float
        Jaccard similarity (|A ∩ B| / |A ∪ B|).
    """
    top1 = {n for n, _ in sorted(scores1.items(), key=lambda x: x[1], reverse=True)[:k]}
    top2 = {n for n, _ in sorted(scores2.items(), key=lambda x: x[1], reverse=True)[:k]}
    if not top1 and not top2:
        return 0.0
    return len(top1 & top2) / len(top1 | top2)


def spearman_corr_dicts(scores1: Dict[Any, float], scores2: Dict[Any, float]) -> float:
    """Compute Spearman correlation between two node-score dicts.

    Parameters
    ----------
    scores1, scores2 : dict
        Node -> score dictionaries. Nodes not in both will be dropped.

    Returns
    -------
    float
        Spearman correlation coefficient.
    """
    common = list(set(scores1.keys()) & set(scores2.keys()))
    if len(common) < 2:
        logger.warning("Not enough overlap between dicts for Spearman correlation.")
        return np.nan
    v1 = [scores1[n] for n in common]
    v2 = [scores2[n] for n in common]
    corr, _ = spearmanr(v1, v2)
    return float(corr)


def load_graph_auto(path):
    """
    Load an edge list into a NetworkX graph, automatically detecting node type.

    - Tries integers first (for datasets like SNAP Facebook).
    - Falls back to strings if parsing as int fails.
    """
    import networkx as nx
    try:
        return nx.read_edgelist(path, nodetype=int)
    except ValueError:
        return nx.read_edgelist(path, nodetype=str)


# Alias for convenience
spearman_correlation = spearman_corr_dicts
