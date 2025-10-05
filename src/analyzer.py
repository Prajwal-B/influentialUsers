"""SocialNetworkAnalyzer orchestrator.

High-level interface for loading a graph, computing centralities,
running diffusion experiments, and generating reports.

Example
-------
>>> from src.analyzer import SocialNetworkAnalyzer
>>> sna = SocialNetworkAnalyzer("data/sample_edges.txt")
>>> sna.compute_all_centralities()
>>> sna.run_diffusion_evaluations(k=3, trials=10, p=0.1)
"""
import logging
import os
from typing import Dict, Any, Optional

import networkx as nx
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.centralities import (
    compute_degree,
    compute_pagerank,
    compute_closeness,
    compute_betweenness,
)
from src.diffusion import evaluate_seed_strategies
from src.utils import jaccard_topk, spearman_corr_dicts

logger = logging.getLogger(__name__)


class SocialNetworkAnalyzer:
    """High-level orchestrator for influential user analysis."""

    def __init__(self, edgelist_path: str):
        self.edgelist_path = edgelist_path
        self.G: Optional[nx.Graph] = None
        self.centrality_scores: Dict[str, Dict[Any, float]] = {}
        self.diffusion_results: Optional[pd.DataFrame] = None

    def load_graph(self) -> nx.Graph:
        """Load graph from whitespace-separated edge list file."""
        logger.info("Loading graph from %s", self.edgelist_path)
        from src.utils import load_graph_auto
        self.G = load_graph_auto(self.edgelist_path)
        return self.G

    def compute_all_centralities(self, approx_k: Optional[int] = None) -> Dict[str, Dict[Any, float]]:
        """Compute and store multiple centrality measures."""
        if self.G is None:
            self.load_graph()
        G = self.G
        logger.info("Computing centralities.")
        self.centrality_scores = {
            "degree": compute_degree(G),
            "pagerank": compute_pagerank(G),
            "closeness": compute_closeness(G),
            "betweenness": compute_betweenness(G, k=approx_k, seed=42 if approx_k else None),
        }
        return self.centrality_scores

    def save_centralities(self, out_path: str):
        """Save centrality scores as CSV."""
        if not self.centrality_scores:
            raise ValueError("No centralities computed yet.")
        logger.info("Saving centralities to %s", out_path)
        df = pd.DataFrame(self.centrality_scores)
        df.index.name = "node"
        df.to_csv(out_path)

    def run_diffusion_evaluations(self, k: int = 5, trials: int = 50, p: float = 0.1) -> pd.DataFrame:
        """Run Independent Cascade diffusion evaluation for all centralities."""
        if self.G is None or not self.centrality_scores:
            raise ValueError("Graph and centrality scores must be available.")
        logger.info("Running diffusion evaluations.")
        self.diffusion_results = evaluate_seed_strategies(
            self.G, self.centrality_scores, k=k, trials=trials, p=p
        )
        return self.diffusion_results

    def save_diffusion_results(self, out_path: str):
        """Save diffusion evaluation results to CSV."""
        if self.diffusion_results is None:
            raise ValueError("No diffusion results available.")
        logger.info("Saving diffusion results to %s", out_path)
        self.diffusion_results.to_csv(out_path, index=False)

    def generate_report(self, out_dir: str):
        """Generate plots and correlation analysis report."""
        if not self.centrality_scores or self.diffusion_results is None:
            raise ValueError("Must compute centralities and diffusion results before reporting.")

        os.makedirs(out_dir, exist_ok=True)
        logger.info("Generating report in %s", out_dir)

        # Save centralities CSV
        centrality_csv = os.path.join(out_dir, "centralities.csv")
        self.save_centralities(centrality_csv)

        # Save diffusion CSV
        diffusion_csv = os.path.join(out_dir, "diffusion_results.csv")
        self.save_diffusion_results(diffusion_csv)

        # Plot diffusion barplot
        plt.figure(figsize=(6, 4))
        plt.bar(
            self.diffusion_results["strategy"],
            self.diffusion_results["mean_spread"],
            yerr=self.diffusion_results["std_spread"],
            capsize=5,
        )
        plt.title("Mean diffusion spread per strategy")
        plt.xlabel("Strategy")
        plt.ylabel("Mean spread")
        plt.tight_layout()
        plot_path = os.path.join(out_dir, "diffusion_barplot.png")
        plt.savefig(plot_path)
        plt.close()

        # Compute correlations
        methods = list(self.centrality_scores.keys())
        corr_records = []
        for i, m1 in enumerate(methods):
            for m2 in methods[i + 1 :]:
                jac = jaccard_topk(self.centrality_scores[m1], self.centrality_scores[m2], k=10)
                spear = spearman_corr_dicts(self.centrality_scores[m1], self.centrality_scores[m2])
                corr_records.append(
                    {"method1": m1, "method2": m2, "jaccard@10": jac, "spearman": spear}
                )
        corr_df = pd.DataFrame(corr_records)
        corr_csv = os.path.join(out_dir, "correlations.csv")
        corr_df.to_csv(corr_csv, index=False)

        logger.info("Report generated: %s", out_dir)
