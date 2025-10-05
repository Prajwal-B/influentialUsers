# Identifying Influential Users in Social Media

This project provides a Python framework to identify influential users in a social network using centrality measures and diffusion simulations.

---

## Features

- **Centralities**: Degree, PageRank, Closeness, Betweenness (with approximation).
- **Diffusion simulation**: Independent Cascade (IC) model.
- **Evaluation**: Compare seed strategies by average diffusion spread.
- **Visualization**: Optional plots and reports.
- **Orchestration**: `SocialNetworkAnalyzer` class to run the full pipeline.
- **CLI tools**: Compute centralities, run diffusion simulations, or the full analysis.
- **PySpark support**: Degree centrality for large graphs.

---

## Installation

```bash
git clone <this-repo>
cd influential-users-project
python -m venv venv
.\venv\Scripts\Activate.bat
pip install -r requirements.txt
```

---

## Example usage (with toy graph)

A small toy graph is included in `data/sample_edges.txt`.

### Compute centralities

```bash
python scripts/compute_centralities.py --edgelist data/sample_edges.txt --out results/centralities.csv
```

### Simulate diffusion

```bash
python scripts/simulate_diffusion.py --edgelist data/sample_edges.txt --scores results/centralities.csv --out results/diffusion_results.csv
```

### Full pipeline

```bash
python scripts/analyze_network.py --edgelist data/sample_edges.txt --out results/report/
```

---

## Using the SNAP Facebook dataset

You can also run the analysis on the **Stanford SNAP ego-Facebook dataset**.

1. Download [`facebook_combined.txt.gz`](https://snap.stanford.edu/data/facebook_combined.txt.gz).
2. Unzip it and place the file in `data/`:

   ```
   influential-users-project/data/facebook_combined.txt
   ```

3. Run centrality computation (use `--approx-k` to approximate betweenness faster):

   ```bash
   python -m scripts.compute_centralities --edgelist data/facebook_combined.txt --out results/facebook_centralities.csv --approx-k 500
   ```

4. Run diffusion evaluation:

   ```bash
   python -m scripts.simulate_diffusion --edgelist data/facebook_combined.txt --scores results/facebook_centralities.csv --out results/facebook_diffusion.csv
   ```

5. Run full pipeline:

   ```bash
   python -m scripts.analyze_network --edgelist data/facebook_combined.txt --out results/facebook_report/ --approx-k 500
   ```

⚠️ The SNAP dataset has ~4,000 nodes and ~88,000 edges. PageRank and Closeness run quickly, but **Betweenness is slow** without approximation. Use `--approx-k` to speed it up.

---

## Running tests

```bash
pytest -q
```

---

## Project structure

```
influential-users-project/
├─ src/                # Core modules
├─ scripts/            # CLI scripts
├─ notebooks/          # Demo walkthrough
├─ data/               # Sample + external data
├─ tests/              # Unit tests
```

---

## Methods

- **Centrality measures**:

  - Degree: counts connections.
  - PageRank: importance via link analysis.
  - Closeness: inverse of distance to all nodes.
  - Betweenness: frequency on shortest paths.

- **Independent Cascade diffusion**:
  - Simulates information spreading with probability _p_ per edge.
  - Evaluates seed strategies by average spread.

---

## References

- Kempe, Kleinberg, and Tardos (2003). _Maximizing the Spread of Influence through a Social Network._
- NetworkX documentation: <https://networkx.org/>
- SNAP Datasets: <https://snap.stanford.edu/data/ego-Facebook.html>
