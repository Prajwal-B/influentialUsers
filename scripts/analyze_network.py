"""CLI script to run the full analysis pipeline.

Usage
-----
python scripts/analyze_network.py --edgelist data/sample_edges.txt --out results/report/
"""
import argparse
import logging
import os

from src.analyzer import SocialNetworkAnalyzer


def main():
    parser = argparse.ArgumentParser(description="Run full influential user analysis pipeline.")
    parser.add_argument("--edgelist", required=True, help="Path to edge list file.")
    parser.add_argument("--out", required=True, help="Output directory for report files.")
    parser.add_argument(
        "--approx-k",
        type=int,
        default=None,
        help="If set, approximate betweenness centrality with k node samples.",
    )
    parser.add_argument("--k", type=int, default=5, help="Number of top-k seeds.")
    parser.add_argument("--trials", type=int, default=50, help="Number of diffusion trials.")
    parser.add_argument("--p", type=float, default=0.1, help="Propagation probability.")
    parser.add_argument("--log-level", default="INFO", help="Logging level.")
    args = parser.parse_args()

    logging.basicConfig(level=args.log_level, format="%(levelname)s:%(name)s:%(message)s")

    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)

    sna = SocialNetworkAnalyzer(args.edgelist)
    sna.load_graph()
    sna.compute_all_centralities(approx_k=args.approx_k)
    sna.run_diffusion_evaluations(k=args.k, trials=args.trials, p=args.p)
    sna.generate_report(out_dir)


if __name__ == "__main__":
    main()
