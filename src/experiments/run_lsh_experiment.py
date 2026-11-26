
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from lsh.random_hyperplane import RandomHyperplaneLSH


EMBEDDING_DIR = PROJECT_ROOT / "data" / "embeddings"
RESULTS_DIR = PROJECT_ROOT / "results"

MODELS = [
    "minilm",
    "labse",
    "multilingual_e5",
    "bge_m3"
]

LANGUAGES = ["hi", "pa"]

N_TABLES_OPTIONS = [8, 16, 24]
N_BITS_OPTIONS = [8, 10, 12]


def evaluate_lsh(
    query_embeddings,
    candidate_embeddings,
    query_pair_ids,
    candidate_pair_ids,
    lsh
):
    """
    Evaluate LSH candidate generation and retrieval.

    Gold translations are matched using pair IDs,
    rather than assuming that row positions match.
    """

    candidate_id_to_index = {
        pair_id: index
        for index, pair_id in enumerate(candidate_pair_ids)
    }

    if len(candidate_id_to_index) != len(candidate_pair_ids):
        raise ValueError("Duplicate candidate pair IDs found.")

    missing_ids = [
        pair_id for pair_id in query_pair_ids
        if pair_id not in candidate_id_to_index
    ]

    if missing_ids:
        raise ValueError(
            f"{len(missing_ids)} query IDs have no matching candidate."
        )

    candidate_counts = []
    correct_candidate_found = []
    reciprocal_ranks = []
    recall_at_1 = []
    recall_at_5 = []
    recall_at_10 = []
    ndcg_scores = []

    candidate_generation_time = 0.0
    ranking_time = 0.0

    for query_index, query in enumerate(query_embeddings):

        # Step 1: Generate a smaller candidate set using LSH.
        start = time.perf_counter()

        candidate_indices = lsh.query(query)

        candidate_generation_time += (
            time.perf_counter() - start
        )

        candidate_counts.append(len(candidate_indices))

        gold_id = query_pair_ids[query_index]
        gold_index = candidate_id_to_index[gold_id]

        # Check whether the correct translation was retrieved.
        if gold_index not in candidate_indices:
            correct_candidate_found.append(0)
            reciprocal_ranks.append(0.0)
            recall_at_1.append(0)
            recall_at_5.append(0)
            recall_at_10.append(0)
            ndcg_scores.append(0.0)
            continue

        correct_candidate_found.append(1)

        # Step 2: Rank only the candidates returned by LSH.
        start = time.perf_counter()

        candidate_indices = np.asarray(
            candidate_indices,
            dtype=int
        )

        scores = (
            candidate_embeddings[candidate_indices] @ query
        )

        rankings = np.argsort(-scores)

        ranked_candidate_indices = candidate_indices[rankings]

        correct_rank = (
            np.where(ranked_candidate_indices == gold_index)[0][0] + 1
        )

        ranking_time += time.perf_counter() - start

        reciprocal_ranks.append(1.0 / correct_rank)

        recall_at_1.append(int(correct_rank <= 1))
        recall_at_5.append(int(correct_rank <= 5))
        recall_at_10.append(int(correct_rank <= 10))

        if correct_rank <= 10:
            ndcg_scores.append(
                1.0 / np.log2(correct_rank + 1)
            )
        else:
            ndcg_scores.append(0.0)

    total_candidates = len(candidate_embeddings)

    average_candidates = float(np.mean(candidate_counts))

    candidate_recall = float(
        np.mean(correct_candidate_found)
    )

    candidate_reduction = (
        1.0 - average_candidates / total_candidates
    )

    return {
        "candidate_recall": candidate_recall,
        "average_candidates": average_candidates,
        "candidate_reduction": candidate_reduction,
        "recall@1": float(np.mean(recall_at_1)),
        "recall@5": float(np.mean(recall_at_5)),
        "recall@10": float(np.mean(recall_at_10)),
        "mrr": float(np.mean(reciprocal_ranks)),
        "ndcg@10": float(np.mean(ndcg_scores)),
        "candidate_generation_time_seconds": candidate_generation_time,
        "ranking_time_seconds": ranking_time
    }


def run_experiment(model, language, n_tables, n_bits):

    print(
        f"\nMODEL: {model.upper()} | "
        f"LANGUAGE: {language.upper()} | "
        f"TABLES: {n_tables} | BITS: {n_bits}"
    )

    path = EMBEDDING_DIR / model / "validation.npz"

    with np.load(path, allow_pickle=True) as data:
        english = data["english_embeddings"]
        target = data["target_embeddings"]
        languages = data["languages"].astype(str)
        pair_ids = data["pair_ids"].astype(str)

    indices = np.where(languages == language)[0]

    queries = english[indices]
    candidates = target[indices]

    query_pair_ids = pair_ids[indices]
    candidate_pair_ids = pair_ids[indices]

    if len(set(query_pair_ids)) != len(query_pair_ids):
        raise ValueError("Duplicate query pair IDs found.")

    print("Number of queries:", len(queries))
    print("Number of target candidates:", len(candidates))

    # Build the LSH index using target embeddings.
    lsh = RandomHyperplaneLSH(
        n_tables=n_tables,
        n_bits=n_bits,
        random_state=42
    )

    start = time.perf_counter()

    lsh.fit(candidates)

    index_build_time = time.perf_counter() - start

    # Evaluate candidate generation and ranking.
    metrics = evaluate_lsh(
        queries,
        candidates,
        query_pair_ids,
        candidate_pair_ids,
        lsh
    )

    metrics["model"] = model
    metrics["language"] = language
    metrics["n_tables"] = n_tables
    metrics["n_bits"] = n_bits
    metrics["index_build_time_seconds"] = index_build_time

    metrics["average_candidate_generation_ms"] = (
        metrics["candidate_generation_time_seconds"]
        / len(queries) * 1000
    )

    metrics["average_ranking_ms"] = (
        metrics["ranking_time_seconds"]
        / len(queries) * 1000
    )

    print(
        f"Candidate Recall: {metrics['candidate_recall']:.4f}"
    )
    print(
        f"Average Candidates: {metrics['average_candidates']:.2f}"
    )
    print(
        f"Candidate Reduction: {metrics['candidate_reduction']:.2%}"
    )
    print(
        f"Recall@1: {metrics['recall@1']:.4f}"
    )
    print(
        f"MRR: {metrics['mrr']:.4f}"
    )

    return metrics


if __name__ == "__main__":

    all_results = []

    total_experiments = (
        len(MODELS)
        * len(LANGUAGES)
        * len(N_TABLES_OPTIONS)
        * len(N_BITS_OPTIONS)
    )

    experiment_number = 0

    for model in MODELS:

        for language in LANGUAGES:

            for n_tables in N_TABLES_OPTIONS:

                for n_bits in N_BITS_OPTIONS:

                    experiment_number += 1

                    print(
                        f"\nEXPERIMENT {experiment_number}/{total_experiments}"
                    )

                    result = run_experiment(
                        model,
                        language,
                        n_tables,
                        n_bits
                    )

                    all_results.append(result)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    results_df = pd.DataFrame(all_results)

    output_path = RESULTS_DIR / "lsh_validation.csv"

    results_df.to_csv(output_path, index=False)

    print("\n========== LSH EXPERIMENT SUMMARY ==========")

    print(
        results_df[
            [
                "model",
                "language",
                "n_tables",
                "n_bits",
                "candidate_recall",
                "average_candidates",
                "candidate_reduction",
                "recall@1",
                "recall@5",
                "recall@10",
                "mrr"
            ]
        ].to_string(index=False)
    )

    print("\nResults saved to:", output_path)
