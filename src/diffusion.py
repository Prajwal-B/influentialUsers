"""Diffusion and evaluation utilities.

Implements Independent Cascade (IC) diffusion model and evaluation
harness for seed strategies.

Functions
---------
- independent_cascade(G, seeds, propagation_prob, max_steps)
- evaluate_seed_strategies(G, rankings, k, trials, p)

Example
-------
>>> import networkx as nx
>>> from src.diffusion import independent_cascade
>>> G = nx.path_graph(4)
>>> independent_cascade(G, seeds=[0], propagation_prob=1.0, max_steps=5)
{0, 1, 2, 3}
"""
from typing import List, Dict, Any, Set, Optional
import logging
import random
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import networkx as nx

logger = logging.getLogger(__name__)


def independent_cascade(
    G: nx.Graph,
    seeds: List[Any],
    propagation_prob: float = 0.1,
    max_steps: Optional[int] = None,
    rng: Optional[random.Random] = None,
) -> Set[Any]:
    """Run Independent Cascade (IC) model from seed nodes.

    Parameters
    ----------
    G : networkx.Graph
        Graph on which to simulate diffusion.
    seeds : list
        List of initial active seed nodes.
    propagation_prob : float
        Probability that an activation succeeds along an edge.
    max_steps : int or None
        Maximum number of steps. If None, run until no new activations.
    rng : random.Random or None
        Optional random generator to control randomness.

    Returns
    -------
    set
        Set of activated nodes at end of diffusion.
    """
    if rng is None:
        rng = random.Random()

    activated = set(seeds)
    newly_activated = set(seeds)
    steps = 0

    logger.debug(
        "Starting IC with seeds=%s, p=%.3f, max_steps=%s", seeds, propagation_prob, max_steps
    )

    while newly_activated and (max_steps is None or steps < max_steps):
        next_activated = set()
        for u in newly_activated:
            for v in G.neighbors(u):
                if v not in activated:
                    if rng.random() <= propagation_prob:
                        next_activated.add(v)
        newly_activated = next_activated
        activated |= newly_activated
        steps += 1

    return activated


def _single_trial(
    G: nx.Graph,
    seeds: List[Any],
    p: float,
    max_steps: Optional[int],
    seed: Optional[int],
) -> int:
    """Helper for running a single IC trial and returning final spread size."""
    rng = random.Random(seed)
    activated = independent_cascade(G, seeds, propagation_prob=p, max_steps=max_steps, rng=rng)
    return len(activated)


def evaluate_seed_strategies(
    G: nx.Graph,
    rankings: Dict[str, Dict[Any, float]],
    k: int = 5,
    trials: int = 50,
    p: float = 0.1,
    max_steps: Optional[int] = None,
    n_jobs: Optional[int] = None,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Evaluate seed strategies under the IC model.

    Parameters
    ----------
    G : networkx.Graph
        Graph to simulate on.
    rankings : dict
        Mapping strategy_name -> {node: score}.
    k : int
        Number of top-k nodes to use as seeds.
    trials : int
        Number of Monte Carlo trials per strategy.
    p : float
        Propagation probability.
    max_steps : int or None
        Max steps for diffusion.
    n_jobs : int or None
        Number of parallel processes (defaults to None = use all).
    random_seed : int
        Base seed for reproducibility.

    Returns
    -------
    pandas.DataFrame
        Columns: [strategy, mean_spread, std_spread]
    """
    results = []
    strategies = {}

    # Choose top-k seeds per strategy
    for strat, scores in rankings.items():
        topk = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]
        strategies[strat] = [node for node, _ in topk]

    logger.info("Evaluating %d strategies with k=%d, trials=%d", len(strategies), k, trials)

    # Parallel execution
    with ProcessPoolExecutor(max_workers=n_jobs) as executor:
        futures = []
        for strat, seeds in strategies.items():
            for t in range(trials):
                trial_seed = random_seed + hash((strat, t)) % (2**32)
                futures.append(
                    (strat, executor.submit(_single_trial, G, seeds, p, max_steps, trial_seed))
                )

        strat_spreads: Dict[str, List[int]] = {s: [] for s in strategies}
        for strat, fut in futures:
            spread = fut.result()
            strat_spreads[strat].append(spread)

    # Aggregate
    for strat, spreads in strat_spreads.items():
        mean_spread = float(np.mean(spreads))
        std_spread = float(np.std(spreads))
        results.append({"strategy": strat, "mean_spread": mean_spread, "std_spread": std_spread})

    return pd.DataFrame(results)
