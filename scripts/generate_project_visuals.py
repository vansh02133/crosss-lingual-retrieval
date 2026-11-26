from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
GRAPHS = ROOT / "results/graphs"
TABLES = ROOT / "results/tables"

GRAPHS.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 1. EMBEDDING MODEL COMPARISON
# --------------------------------------------------

df = pd.read_csv(ROOT / "results/exact_baseline_validation.csv")

models = ["minilm", "labse", "multilingual_e5", "bge_m3"]
labels = ["MiniLM", "LaBSE", "Multilingual E5", "BGE-M3"]

fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(models))
width = 0.35

for offset, language, label in [
    (-width / 2, "hi", "Hindi"),
    (width / 2, "pa", "Punjabi"),
]:
    values = [
        df[(df.model == model) & (df.language == language)]["recall@1"].iloc[0]
        for model in models
    ]
    ax.bar(x + offset, values, width, label=label)

ax.set_title("Embedding Model Comparison - Recall@1")
ax.set_ylabel("Recall@1")
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylim(0, 1.05)
ax.legend()
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(GRAPHS / "embedding_model_comparison.png", dpi=300)
plt.close(fig)

# --------------------------------------------------
# 2. LSH CANDIDATE RECALL AND REDUCTION
# Use LaBSE, 24 tables, 8 bits
# --------------------------------------------------

df = pd.read_csv(ROOT / "results/lsh_validation.csv")

selected = df[
    (df.model == "labse") &
    (df.n_tables == 24) &
    (df.n_bits == 8)
].copy()

selected.to_csv(TABLES / "lsh_selected_configuration.csv", index=False)

fig, ax = plt.subplots(figsize=(8, 5))
x = np.arange(2)
width = 0.35

recall = [
    selected[selected.language == lang]["candidate_recall"].iloc[0]
    for lang in ["hi", "pa"]
]
reduction = [
    selected[selected.language == lang]["candidate_reduction"].iloc[0]
    for lang in ["hi", "pa"]
]

ax.bar(x - width/2, recall, width, label="Candidate Recall")
ax.bar(x + width/2, reduction, width, label="Candidate Reduction")

ax.set_xticks(x)
ax.set_xticklabels(["Hindi", "Punjabi"])
ax.set_ylim(0, 1.05)
ax.set_ylabel("Proportion")
ax.set_title("LSH Candidate Generation Performance")
ax.legend()
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(GRAPHS / "lsh_performance.png", dpi=300)
plt.close(fig)

# --------------------------------------------------
# 3. COSINE VS SVM TEST PERFORMANCE
# Random negative strategy
# --------------------------------------------------

df = pd.read_csv(
    ROOT / "data/reranking/labse/svm_results/test_metrics.csv"
)

df = df[df.strategy == "random"].copy()

metrics = ["Recall@1", "Recall@5", "MRR", "nDCG@10"]
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

for ax, language, title in zip(
    axes, ["hi", "pa"], ["Hindi Test Results", "Punjabi Test Results"]
):
    subset = df[df.language == language]
    cosine = [
        subset[subset.score_type == "cosine_similarity"][m].iloc[0]
        for m in metrics
    ]
    svm = [
        subset[subset.score_type == "svm_score"][m].iloc[0]
        for m in metrics
    ]

    x = np.arange(len(metrics))
    width = 0.35

    ax.bar(x - width/2, cosine, width, label="Cosine Similarity")
    ax.bar(x + width/2, svm, width, label="SVM Reranking")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, rotation=20)
    ax.set_title(title)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.25)

axes[0].set_ylabel("Score")
axes[1].legend()
fig.suptitle("Cosine Similarity vs SVM Reranking - Test Set")
fig.tight_layout()
fig.savefig(GRAPHS / "svm_reranking_comparison.png", dpi=300)
plt.close(fig)

# --------------------------------------------------
# 4. SMALL BIPARTITE GRAPH VISUALIZATION
# Illustrative structure from actual training edges
# --------------------------------------------------

edge_file = ROOT / "data/graphs/labse/hi_train_edges.csv"
edges = pd.read_csv(edge_file)

print("Graph edge columns:", edges.columns.tolist())

# Identify source and target node columns
possible_pairs = [
    ("query_pair_id", "target_pair_id"),
    ("english_index", "target_index"),
    ("source", "target"),
    ("query_index", "target_index"),
    ("english_node", "target_node"),
]

pair = next(
    ((a, b) for a, b in possible_pairs if a in edges.columns and b in edges.columns),
    None
)

if pair is None:
    raise ValueError(
        "Could not identify edge columns. Inspect hi_train_edges.csv columns."
    )

left_col, right_col = pair
sample = edges.head(35)

G = nx.Graph()

left_nodes = list(dict.fromkeys(sample[left_col].astype(str)))
right_nodes = list(dict.fromkeys(sample[right_col].astype(str)))

for node in left_nodes:
    G.add_node("EN_" + node, side="English")

for node in right_nodes:
    G.add_node("HI_" + node, side="Hindi")

for _, row in sample.iterrows():
    G.add_edge(
        "EN_" + str(row[left_col]),
        "HI_" + str(row[right_col])
    )

pos = {}
pos.update({
    "EN_" + node: (0, i)
    for i, node in enumerate(left_nodes)
})
pos.update({
    "HI_" + node: (1, i)
    for i, node in enumerate(right_nodes)
})

fig, ax = plt.subplots(figsize=(11, 8))

nx.draw_networkx(
    G,
    pos=pos,
    ax=ax,
    with_labels=False,
    node_size=100,
    width=0.8
)

ax.text(0, -1, "English Nodes", ha="center", fontsize=11)
ax.text(1, -1, "Hindi Nodes", ha="center", fontsize=11)
ax.set_title("Sample Bipartite Graph - English to Hindi")
ax.axis("off")

fig.tight_layout()
fig.savefig(GRAPHS / "bipartite_graph_sample.png", dpi=300)
plt.close(fig)

# --------------------------------------------------
# 5. COPY MAIN RESULT TABLES
# --------------------------------------------------

pd.read_csv(
    ROOT / "results/exact_baseline_validation.csv"
).to_csv(TABLES / "embedding_model_results.csv", index=False)

pd.read_csv(
    ROOT / "data/reranking/labse/svm_results/test_metrics.csv"
).to_csv(TABLES / "svm_test_results.csv", index=False)

print("\nAll visualizations and result tables generated.")
print("Graphs:")
for file in sorted(GRAPHS.glob("*.png")):
    print(" -", file.name)
