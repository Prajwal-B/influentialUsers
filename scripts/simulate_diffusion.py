"""CLI script to run diffusion simulations.

Usage
-----
python scripts/simulate_diffusion.py --edgelist data/sample_edges.txt --scores results/centralities.csv --out results/diffusion_results.csv
"""
import argparse
import logging
import os
import pandas as pd
import networkx as nx

from src.diffusion import evaluate_seed_strategies


def main():
    parser = argparse.ArgumentParser(description="Run diffusion simulation experiments.")
    parser.add_argument("--edgelist", required=True, help="Path to edge list file.")
    parser.add_argument("--scores", required=True, help="CSV file with centrality scores.")
    parser.add_argument("--out", required=True, help="Output CSV for diffusion results.")
    parser.add_argument("--k", type=int, default=5, help="Number of top-k seeds.")
    parser.add_argument("--trials", type=int, default=50, help="Number of trials per strategy.")
    parser.add_argument("--p", type=float, default=0.1, help="Propagation probability.")
    parser.add_argument("--log-level", default="INFO", help="Logging level.")
    args = parser.parse_args()

    logging.basicConfig(level=args.log_level, format="%(levelname)s:%(name)s:%(message)s")

    from src.utils import load_graph_auto

    # Load graph with auto-detected node type
    G = load_graph_auto(args.edgelist)

    # Load centrality scores
    df = pd.read_csv(args.scores, index_col=0)
    rankings = {col: df[col].to_dict() for col in df.columns}

    results = evaluate_seed_strategies(G, rankings, k=args.k, trials=args.trials, p=args.p)

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    results.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
