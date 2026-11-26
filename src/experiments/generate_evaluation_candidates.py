import json
import time
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL = "labse"
N_TABLES = 24
N_BITS = 8

RANDOM_SEED = 42

LANGUAGES = ["hi", "pa"]
SPLITS = ["validation", "test"]

EMBEDDING_DIR = PROJECT_ROOT / "data" / "embeddings" / MODEL

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "reranking"
    / MODEL
    / "candidates"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LSH IMPLEMENTATION: RANDOM HYPERPLANE / SIMHASH
# ============================================================

def build_lsh_index(target_embeddings, n_tables, n_bits, seed):
    """
    Build multiple random-hyperplane hash tables
    over target-language document embeddings.
    """

    rng = np.random.default_rng(seed)

    n_documents, dimension = target_embeddings.shape

    # Generate random hyperplanes.
    planes = rng.standard_normal(
        size=(n_tables, dimension, n_bits)
    ).astype(np.float32)

    hash_tables = []

    for table_id in range(n_tables):

        projections = target_embeddings @ planes[table_id]

        signatures = projections >= 0

        # Convert binary signatures into integer hash keys.
        powers = (1 << np.arange(n_bits)).astype(np.int32)

        hash_values = signatures.astype(np.int32) @ powers

        buckets = {}

        for document_index, hash_value in enumerate(hash_values):

            key = int(hash_value)

            if key not in buckets:
                buckets[key] = []

            buckets[key].append(document_index)

        hash_tables.append(buckets)

    return planes, hash_tables


def retrieve_candidates(
    query_embedding,
    planes,
    hash_tables
):
    """
    Retrieve the union of candidates matching the query's
    hash bucket in at least one table.
    """

    n_tables = len(hash_tables)

    candidates = set()

    n_bits = planes.shape[2]

    powers = (1 << np.arange(n_bits)).astype(np.int32)

    for table_id in range(n_tables):

        projection = query_embedding @ planes[table_id]

        signature = projection >= 0

        hash_value = int(
            signature.astype(np.int32) @ powers
        )

        matching_documents = hash_tables[table_id].get(
            hash_value, []
        )

        candidates.update(matching_documents)

    return sorted(candidates)


# ============================================================
# GENERATE CANDIDATE PAIRS FOR ONE LANGUAGE AND SPLIT
# ============================================================

def generate_candidates(language, split):

    print("\n" + "=" * 60)
    print(f"LANGUAGE: {language.upper()} | SPLIT: {split.upper()}")
    print("=" * 60)

    start_time = time.time()

    file_path = EMBEDDING_DIR / f"{split}.npz"

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    data = np.load(file_path, allow_pickle=True)

    required_fields = [
        "pair_ids",
        "languages",
        "english_embeddings",
        "target_embeddings",
    ]

    for field in required_fields:
        if field not in data.files:
            raise KeyError(
                f"Missing field '{field}' in {file_path}. "
                f"Available fields: {data.files}"
            )

    # --------------------------------------------------------
    # FILTER THE REQUIRED LANGUAGE
    # --------------------------------------------------------

    language_mask = data["languages"] == language

    pair_ids = data["pair_ids"][language_mask]

    english_embeddings = data[
        "english_embeddings"
    ][language_mask].astype(np.float32)

    target_embeddings = data[
        "target_embeddings"
    ][language_mask].astype(np.float32)

    n_queries = len(pair_ids)
    n_documents = len(pair_ids)

    if n_queries == 0:
        raise ValueError(f"No data found for {language}")

    if english_embeddings.shape != target_embeddings.shape:
        raise ValueError("English and target embedding shapes differ.")

    if not np.isfinite(english_embeddings).all():
        raise ValueError("Invalid English embeddings.")

    if not np.isfinite(target_embeddings).all():
        raise ValueError("Invalid target embeddings.")

    print(f"Number of queries: {n_queries}")
    print(f"Number of target documents: {n_documents}")
    print(f"Embedding dimension: {english_embeddings.shape[1]}")

    # --------------------------------------------------------
    # BUILD LSH INDEX ON TARGET DOCUMENTS
    # --------------------------------------------------------

    planes, hash_tables = build_lsh_index(
        target_embeddings,
        n_tables=N_TABLES,
        n_bits=N_BITS,
        seed=RANDOM_SEED,
    )

    # --------------------------------------------------------
    # QUERY THE INDEX
    # --------------------------------------------------------

    candidate_rows = []

    queries_with_gold = 0
    queries_without_candidates = 0

    total_candidates = 0

    for query_index in range(n_queries):

        query_vector = english_embeddings[query_index]

        candidate_indices = retrieve_candidates(
            query_vector,
            planes,
            hash_tables,
        )

        if len(candidate_indices) == 0:
            queries_without_candidates += 1
            continue

        total_candidates += len(candidate_indices)

        candidate_indices = np.asarray(
            candidate_indices,
            dtype=np.int32
        )

        candidate_vectors = target_embeddings[
            candidate_indices
        ]

        # Embeddings are already normalized.
        # Dot product therefore gives cosine similarity.
        similarities = candidate_vectors @ query_vector

        query_id = str(pair_ids[query_index])

        gold_found = False

        for document_index, similarity in zip(
            candidate_indices,
            similarities
        ):

            document_id = str(pair_ids[document_index])

            is_positive = int(query_id == document_id)

            if is_positive:
                gold_found = True

            candidate_rows.append({
                "language": language,
                "query_index": int(query_index),
                "target_index": int(document_index),
                "query_pair_id": query_id,
                "target_pair_id": document_id,
                "cosine_similarity": float(similarity),
                "is_positive": is_positive,
            })

        if gold_found:
            queries_with_gold += 1

        if (query_index + 1) % 100 == 0:
            print(
                f"Processed {query_index + 1}/{n_queries} queries"
            )

    # --------------------------------------------------------
    # SAVE CANDIDATE DATASET
    # --------------------------------------------------------

    candidates_df = pd.DataFrame(candidate_rows)

    output_file = (
        OUTPUT_DIR
        / f"{language}_{split}_candidates.csv"
    )

    candidates_df.to_csv(output_file, index=False)

    # --------------------------------------------------------
    # CALCULATE STATISTICS
    # --------------------------------------------------------

    total_possible_pairs = n_queries * n_documents

    candidate_recall = queries_with_gold / n_queries

    average_candidates = total_candidates / n_queries

    candidate_reduction = (
        1 - total_candidates / total_possible_pairs
    )

    elapsed = time.time() - start_time

    stats = {
        "language": language,
        "split": split,
        "model": MODEL,
        "n_tables": N_TABLES,
        "n_bits": N_BITS,
        "number_of_queries": n_queries,
        "number_of_documents": n_documents,
        "total_candidate_pairs": len(candidates_df),
        "queries_with_gold_candidate": queries_with_gold,
        "candidate_recall": candidate_recall,
        "average_candidates_per_query": average_candidates,
        "candidate_reduction": candidate_reduction,
        "queries_without_candidates": queries_without_candidates,
        "elapsed_seconds": elapsed,
    }

    stats_file = (
        OUTPUT_DIR
        / f"{language}_{split}_candidate_stats.json"
    )

    with open(stats_file, "w") as f:
        json.dump(stats, f, indent=4)

    # --------------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------------

    print("\nCandidate generation completed.")

    print(f"Total candidate pairs: {len(candidates_df):,}")

    print(
        f"Queries with gold candidate: "
        f"{queries_with_gold}/{n_queries}"
    )

    print(f"Candidate Recall: {candidate_recall:.4f}")

    print(
        f"Average candidates per query: "
        f"{average_candidates:.2f}"
    )

    print(
        f"Candidate reduction: "
        f"{candidate_reduction:.2%}"
    )

    print(
        f"Queries without candidates: "
        f"{queries_without_candidates}"
    )

    print(f"Time: {elapsed:.2f} seconds")

    print(f"Saved: {output_file}")

    return stats


# ============================================================
# MAIN
# ============================================================

def main():

    all_stats = []

    for language in LANGUAGES:

        for split in SPLITS:

            stats = generate_candidates(
                language,
                split
            )

            all_stats.append(stats)

    summary_file = OUTPUT_DIR / "candidate_generation_summary.json"

    with open(summary_file, "w") as f:
        json.dump(all_stats, f, indent=4)

    print("\n" + "=" * 60)
    print("ALL VALIDATION AND TEST CANDIDATES GENERATED")
    print("=" * 60)

    print(f"Summary saved to: {summary_file}")


if __name__ == "__main__":
    main()