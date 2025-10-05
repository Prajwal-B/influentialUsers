# Influential Users Demo

This notebook (in Markdown form) demonstrates how to use the project.

---

## 1. Load data

We start with the small sample graph in `data/sample_edges.txt`.

```python
import networkx as nx

G = nx.read_edgelist("data/sample_edges.txt", nodetype=str)
print("Nodes:", G.nodes())
print("Edges:", G.edges())
```

---

## 2. Compute centralities

```python
from src.centralities import compute_degree, compute_pagerank, compute_closeness, compute_betweenness

degree = compute_degree(G)
pagerank = compute_pagerank(G)
closeness = compute_closeness(G)
betweenness = compute_betweenness(G, k=3, seed=42)
```

---

## 3. Run diffusion evaluation

```python
from src.diffusion import evaluate_seed_strategies

rankings = {
    "degree": degree,
    "pagerank": pagerank,
    "closeness": closeness,
    "betweenness": betweenness,
}
df = evaluate_seed_strategies(G, rankings, k=2, trials=20, p=0.2, n_jobs=1, random_seed=42)
print(df)
```

---

## 4. Plot results

```python
import seaborn as sns
import matplotlib.pyplot as plt

sns.barplot(data=df, x="strategy", y="mean_spread", yerr=df["std_spread"])
plt.title("Mean diffusion spread per strategy")
plt.show()
```

---

## 5. Correlations

```python
from src.utils import jaccard_topk, spearman_corr_dicts

print("Jaccard@2 (degree vs pagerank):", jaccard_topk(degree, pagerank, k=2))
print("Spearman (degree vs closeness):", spearman_corr_dicts(degree, closeness))
```

---

# Running on the SNAP Facebook dataset

You can also run this pipeline on the **Stanford SNAP Facebook combined graph** (`facebook_combined.txt`).

1. Download and unzip [facebook_combined.txt.gz](https://snap.stanford.edu/data/facebook_combined.txt.gz).
2. Place it in the `data/` folder of the project.

```python
G_fb = nx.read_edgelist("data/facebook_combined.txt", nodetype=int)
print("Nodes:", G_fb.number_of_nodes())
print("Edges:", G_fb.number_of_edges())
```

### Compute centralities (approximate betweenness for speed)

```python
degree_fb = compute_degree(G_fb)
pagerank_fb = compute_pagerank(G_fb)
closeness_fb = compute_closeness(G_fb)
betweenness_fb = compute_betweenness(G_fb, k=500, seed=42)  # approximation
```

### Diffusion evaluation

```python
rankings_fb = {
    "degree": degree_fb,
    "pagerank": pagerank_fb,
    "closeness": closeness_fb,
    "betweenness": betweenness_fb,
}
df_fb = evaluate_seed_strategies(G_fb, rankings_fb, k=5, trials=30, p=0.05, n_jobs=2, random_seed=42)
print(df_fb)
```

---

## References

- NetworkX documentation: https://networkx.org/
- Kempe, Kleinberg, and Tardos (2003). "Maximizing the Spread of Influence through a Social Network."
- SNAP Facebook dataset: https://snap.stanford.edu/data/ego-Facebook.html
