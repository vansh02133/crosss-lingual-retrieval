
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import load_npz

PROJECT_ROOT = Path(__file__).resolve().parents[2]
GRAPH_DIR = PROJECT_ROOT / "data" / "graphs" / "labse"

LANGUAGES = ["hi", "pa"]


def analyze_language(language):

    graph_path = GRAPH_DIR / f"{language}_train_graph.npz"
    edges_path = GRAPH_DIR / f"{language}_train_edges.csv"

    adjacency = load_npz(graph_path).tocsr()
    edges = pd.read_csv(edges_path)

    n = adjacency.shape[0] // 2

    # Extract the English-to-target block
    B = adjacency[:n, n:]

    # Number of connections per node
    english_degrees = np.diff(B.indptr)
    target_degrees = np.diff(B.tocsc().indptr)

    # Check graph properties
    symmetry_error = (adjacency - adjacency.T).nnz
    diagonal_nonzero = np.count_nonzero(adjacency.diagonal())

    weights = edges["edge_weight"].to_numpy()

    density = B.nnz / (n * n)

    positive_count = int(edges["is_positive"].sum())
    positive_rate = positive_count / len(edges)

    print(f"\n{'=' * 45}")
    print(f"LANGUAGE: {language.upper()}")
    print(f"{'=' * 45}")

    print(f"Graph dimensions: {adjacency.shape}")
    print(f"Candidate edges: {B.nnz}")
    print(f"Graph density: {density:.4f}")
    print(f"Candidate reduction: {(1 - density) * 100:.2f}%")

    print("\nEnglish node degrees:")
    print(f"Minimum: {english_degrees.min()}")
    print(f"Maximum: {english_degrees.max()}")
    print(f"Mean: {english_degrees.mean():.2f}")
    print(f"Isolated nodes: {(english_degrees == 0).sum()}")

    print("\nTarget node degrees:")
    print(f"Minimum: {target_degrees.min()}")
    print(f"Maximum: {target_degrees.max()}")
    print(f"Mean: {target_degrees.mean():.2f}")
    print(f"Isolated nodes: {(target_degrees == 0).sum()}")

    print("\nEdge weights:")
    print(f"Minimum: {weights.min():.4f}")
    print(f"Maximum: {weights.max():.4f}")
    print(f"Mean: {weights.mean():.4f}")
    print(f"Median: {np.median(weights):.4f}")

    print("\nTraining labels:")
    print(f"Positive edges: {positive_count}")
    print(f"Positive edge rate: {positive_rate:.4%}")

    print("\nStructural checks:")
    print(f"Symmetry error (should be 0): {symmetry_error}")
    print(f"Diagonal nonzeros (should be 0): {diagonal_nonzero}")


def main():

    for language in LANGUAGES:
        analyze_language(language)


if __name__ == "__main__":
    main()
