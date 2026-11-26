import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, save_npz

from src.lsh.random_hyperplane import RandomHyperplaneLSH


# --------------------------------------------------
# 1. Project paths and experiment settings
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

EMBEDDING_DIR = PROJECT_ROOT / "data" / "embeddings" / "labse"
OUTPUT_DIR = PROJECT_ROOT / "data" / "graphs" / "labse"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LANGUAGES = ["hi", "pa"]

N_TABLES = 24
N_BITS = 8
RANDOM_STATE = 42


# --------------------------------------------------
# 2. Build a graph for one language
# --------------------------------------------------

def build_language_graph(data, language):

    # Select only the requested language
    mask = data["languages"] == language

    pair_ids = data["pair_ids"][mask]
    english_embeddings = data["english_embeddings"][mask]
    target_embeddings = data["target_embeddings"][mask]

    number_of_pairs = len(pair_ids)

    print(f"\nBuilding graph for: {language}")
    print(f"Number of English nodes: {number_of_pairs}")
    print(f"Number of target nodes: {number_of_pairs}")

    # --------------------------------------------------
    # 3. Build the LSH index over target embeddings
    # --------------------------------------------------

    lsh = RandomHyperplaneLSH(
        n_tables=N_TABLES,
        n_bits=N_BITS,
        random_state=RANDOM_STATE
    )

    lsh.fit(target_embeddings)

    # --------------------------------------------------
    # 4. Generate candidate edges
    # --------------------------------------------------

    edge_rows = []
    edge_cols = []
    edge_weights = []

    edge_records = []

    total_candidates = 0
    queries_with_gold = 0

    for query_index, query_embedding in enumerate(english_embeddings):

        candidate_indices = lsh.query(query_embedding)

        total_candidates += len(candidate_indices)

        query_pair_id = str(pair_ids[query_index])

        if any(
            str(pair_ids[index]) == query_pair_id
            for index in candidate_indices
        ):
            queries_with_gold += 1

        for candidate_index in candidate_indices:

            # Cosine similarity because embeddings are normalized
            similarity = float(
                np.dot(
                    query_embedding,
                    target_embeddings[candidate_index]
                )
            )

            # Keep non-negative similarity as graph edge weight
            weight = max(similarity, 0.0)

            if weight == 0:
                continue

            query_pair_id = str(pair_ids[query_index])
            target_pair_id = str(pair_ids[candidate_index])

            # A positive edge connects the known translation pair
            is_positive = (
                query_pair_id == target_pair_id
            )

            # Left nodes: 0 to N-1
            # Right nodes: N to 2N-1
            left_node = query_index
            right_node = candidate_index

            edge_rows.append(left_node)
            edge_cols.append(right_node)
            edge_weights.append(weight)

            edge_records.append({
                "query_pair_id": query_pair_id,
                "target_pair_id": target_pair_id,
                "cosine_similarity": similarity,
                "edge_weight": weight,
                "is_positive": int(is_positive)
            })

    # --------------------------------------------------
    # 5. Create the weighted bipartite adjacency matrix
    # --------------------------------------------------

    # B contains connections from English nodes to target nodes
    B = coo_matrix(
        (
            edge_weights,
            (edge_rows, edge_cols)
        ),
        shape=(number_of_pairs, number_of_pairs)
    ).tocsr()

    # Make the full adjacency matrix symmetric:
    #
    #       0    B
    #       B.T  0
    #
    # This represents an undirected bipartite graph.

    zero_block = coo_matrix(
        (number_of_pairs, number_of_pairs)
    ).tocsr()

    from scipy.sparse import bmat

    adjacency = bmat(
        [
            [zero_block, B],
            [B.T, zero_block]
        ],
        format="csr"
    )

    # --------------------------------------------------
    # 6. Save graph and edge information
    # --------------------------------------------------

    graph_path = OUTPUT_DIR / f"{language}_train_graph.npz"

    save_npz(graph_path, adjacency)

    edges_df = pd.DataFrame(edge_records)

    edges_path = OUTPUT_DIR / f"{language}_train_edges.csv"

    edges_df.to_csv(edges_path, index=False)

    # --------------------------------------------------
    # 7. Save graph statistics
    # --------------------------------------------------

    candidate_recall = (
        queries_with_gold / number_of_pairs
        if number_of_pairs > 0 else 0
    )

    average_candidates = (
        total_candidates / number_of_pairs
        if number_of_pairs > 0 else 0
    )

    statistics = {
        "language": language,
        "model": "LaBSE",
        "n_tables": N_TABLES,
        "n_bits": N_BITS,
        "english_nodes": number_of_pairs,
        "target_nodes": number_of_pairs,
        "total_nodes": 2 * number_of_pairs,
        "directed_candidate_edges": len(edge_records),
        "undirected_edges": len(edge_records),
        "positive_edges": int(edges_df["is_positive"].sum()),
        "candidate_recall_before_zero_weight_filter": candidate_recall,
        "average_lsh_candidates_per_query": average_candidates,
        "adjacency_shape": list(adjacency.shape),
        "adjacency_nonzero_entries": int(adjacency.nnz)
    }

    stats_path = OUTPUT_DIR / f"{language}_train_graph_stats.json"

    with open(stats_path, "w") as file:
        json.dump(statistics, file, indent=4)

    print("\nGraph construction completed.")
    print(f"Adjacency shape: {adjacency.shape}")
    print(f"Undirected edges: {len(edge_records)}")
    print(f"Positive edges: {statistics['positive_edges']}")
    print(f"Candidate recall: {candidate_recall:.4f}")
    print(f"Average candidates: {average_candidates:.2f}")
    print(f"Saved graph: {graph_path}")

    return statistics


# --------------------------------------------------
# 8. Run graph construction for both languages
# --------------------------------------------------

def main():

    train_path = PROJECT_ROOT / "data" / "embeddings" / "labse" / "train.npz"

    print("Loading LaBSE training embeddings...")

    data = np.load(train_path, allow_pickle=True)

    print("Available arrays:", data.files)

    all_statistics = []

    for language in LANGUAGES:

        statistics = build_language_graph(
            data,
            language
        )

        all_statistics.append(statistics)

    summary_path = OUTPUT_DIR / "graph_construction_summary.json"

    with open(summary_path, "w") as file:
        json.dump(all_statistics, file, indent=4)

    print("\n===================================")
    print("ALL TRAINING GRAPHS CONSTRUCTED")
    print("===================================")


if __name__ == "__main__":
    main()