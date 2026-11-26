
import json
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# 1. Project settings
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

GRAPH_DIR = PROJECT_ROOT / "data" / "graphs" / "labse"

OUTPUT_DIR = PROJECT_ROOT / "data" / "reranking" / "labse"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LANGUAGES = ["hi", "pa"]

NEGATIVES_PER_POSITIVE = 3
RANDOM_SEED = 42


# --------------------------------------------------
# 2. Prepare pairs for one language
# --------------------------------------------------

def prepare_language_pairs(language):

    print(f"\n{'=' * 45}")
    print(f"LANGUAGE: {language.upper()}")
    print(f"{'=' * 45}")

    input_path = (
        GRAPH_DIR / f"{language}_train_edges.csv"
    )

    edges = pd.read_csv(input_path)

    required_columns = [
        "query_pair_id",
        "target_pair_id",
        "cosine_similarity",
        "edge_weight",
        "is_positive"
    ]

    if not all(col in edges.columns for col in required_columns):
        raise ValueError("Required columns are missing.")

    # --------------------------------------------------
    # 3. Verify labels
    # --------------------------------------------------

    expected_labels = (
        edges["query_pair_id"].astype(str)
        == edges["target_pair_id"].astype(str)
    ).astype(int)

    if not (expected_labels == edges["is_positive"]).all():
        raise ValueError("Pair labels do not match pair IDs.")

    edges["is_positive"] = edges["is_positive"].astype(int)

    positives = edges[edges["is_positive"] == 1]

    negatives = edges[edges["is_positive"] == 0]

    print(f"Total candidate edges: {len(edges)}")
    print(f"Available positive edges: {len(positives)}")
    print(f"Available negative edges: {len(negatives)}")

    # --------------------------------------------------
    # 4. Sample negative edges per query
    # --------------------------------------------------

    selected_groups = []

    skipped_queries = 0

    positive_queries = 0

    for query_index, (query_id, group) in enumerate(
        edges.groupby("query_pair_id", sort=True)
    ):

        positive_group = group[
            group["is_positive"] == 1
        ]

        negative_group = group[
            group["is_positive"] == 0
        ]

        # Skip queries without a retrieved gold candidate
        if len(positive_group) == 0:
            skipped_queries += 1
            continue

        positive_queries += 1

        # Keep all positive examples
        selected_groups.append(positive_group)

        # Sample negatives from this same query
        number_of_negatives = min(
            NEGATIVES_PER_POSITIVE * len(positive_group),
            len(negative_group)
        )

        if number_of_negatives > 0:

            sampled_negatives = negative_group.sample(
                n=number_of_negatives,
                random_state=RANDOM_SEED + query_index
            )

            selected_groups.append(sampled_negatives)

    if not selected_groups:
        raise ValueError("No training pairs were selected.")

    # --------------------------------------------------
    # 5. Combine and shuffle
    # --------------------------------------------------

    training_pairs = pd.concat(
        selected_groups,
        ignore_index=True
    )

    training_pairs = training_pairs.sample(
        frac=1,
        random_state=RANDOM_SEED
    ).reset_index(drop=True)

    # Add language information
    training_pairs["language"] = language

    # --------------------------------------------------
    # 6. Verify training dataset
    # --------------------------------------------------

    positive_count = int(
        training_pairs["is_positive"].sum()
    )

    negative_count = (
        len(training_pairs) - positive_count
    )

    positive_rate = (
        positive_count / len(training_pairs)
    )

    # --------------------------------------------------
    # 7. Save training pairs
    # --------------------------------------------------

    output_path = (
        OUTPUT_DIR / f"{language}_train_pairs.csv"
    )

    training_pairs.to_csv(
        output_path,
        index=False
    )

    statistics = {
        "language": language,
        "original_candidate_edges": len(edges),
        "available_positive_edges": len(positives),
        "available_negative_edges": len(negatives),
        "selected_positive_edges": positive_count,
        "selected_negative_edges": negative_count,
        "total_selected_pairs": len(training_pairs),
        "positive_queries": positive_queries,
        "queries_without_retrieved_positive": skipped_queries,
        "negative_sampling_ratio": NEGATIVES_PER_POSITIVE,
        "positive_rate": positive_rate
    }

    stats_path = (
        OUTPUT_DIR / f"{language}_pair_stats.json"
    )

    with open(stats_path, "w") as file:
        json.dump(statistics, file, indent=4)

    print("\nTraining pair preparation completed.")
    print(f"Positive pairs: {positive_count}")
    print(f"Negative pairs: {negative_count}")
    print(f"Total training pairs: {len(training_pairs)}")
    print(f"Positive rate: {positive_rate:.4%}")
    print(f"Queries skipped: {skipped_queries}")
    print(f"Saved to: {output_path}")

    return statistics


# --------------------------------------------------
# 8. Process both languages
# --------------------------------------------------

def main():

    all_statistics = []

    for language in LANGUAGES:

        statistics = prepare_language_pairs(language)

        all_statistics.append(statistics)

    summary_path = (
        OUTPUT_DIR / "pair_preparation_summary.json"
    )

    with open(summary_path, "w") as file:
        json.dump(all_statistics, file, indent=4)

    print("\n===================================")
    print("ALL TRAINING PAIRS PREPARED")
    print("===================================")


if __name__ == "__main__":
    main()
