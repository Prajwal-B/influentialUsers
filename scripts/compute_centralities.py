"""CLI script to compute centralities from an edge list.

Usage
-----
python scripts/compute_centralities.py --edgelist data/sample_edges.txt --out results/centralities.csv
"""
import argparse
import logging
import os

from src.analyzer import SocialNetworkAnalyzer


def main():
    parser = argparse.ArgumentParser(description="Compute centralities for a graph.")
    parser.add_argument("--edgelist", required=True, help="Path to edge list file.")
    parser.add_argument("--out", required=True, help="Output CSV file path.")
    parser.add_argument(
        "--approx-k",
        type=int,
        default=None,
        help="If set, approximate betweenness centrality with k node samples.",
    )
    parser.add_argument("--log-level", default="INFO", help="Logging level (default=INFO).")
    args = parser.parse_args()

    logging.basicConfig(level=args.log_level, format="%(levelname)s:%(name)s:%(message)s")

    sna = SocialNetworkAnalyzer(args.edgelist)
    sna.load_graph()
    sna.compute_all_centralities(approx_k=args.approx_k)

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    sna.save_centralities(args.out)


if __name__ == "__main__":
    main()
