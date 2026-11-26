
import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

GRAPH_DIR = PROJECT_ROOT / "data" / "graphs" / "labse"
OUTPUT_DIR = PROJECT_ROOT / "data" / "reranking" / "labse"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LANGUAGES = ["hi", "pa"]
RANDOM_NEGATIVES_PER_POSITIVE = 2
RANDOM_SEED = 42


def prepare_language_pairs(language):

    print(f"\n{'=' * 45}")
    print(f"LANGUAGE: {language.upper()}")
    print(f"{'=' * 45}")

    input_path = GRAPH_DIR / f"{language}_train_edges.csv"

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

    expected_labels = (
        edges["query_pair_id"].astype(str)
        == edges["target_pair_id"].astype(str)
    ).astype(int)

    if not (expected_labels == edges["is_positive"]).all():
        raise ValueError("Pair labels do not match pair IDs.")

    edges["is_positive"] = edges["is_positive"].astype(int)

    selected_groups = []

    skipped_queries = 0
    positive_queries = 0

    hard_negative_count = 0
    random_negative_count = 0

    for query_index, (query_id, group) in enumerate(
        edges.groupby("query_pair_id", sort=True)
    ):

        positive_group = group[group["is_positive"] == 1]

        negative_group = group[group["is_positive"] == 0]

        # Skip queries whose correct candidate was not retrieved.
        if positive_group.empty:
            skipped_queries += 1
            continue

        positive_queries += 1

        # Keep all known positive candidates.
        positive_group = positive_group.copy()
        positive_group["sampling_type"] = "positive"

        selected_groups.append(positive_group)

        # Select the highest-similarity incorrect candidate.
        if negative_group.empty:
            continue

        hard_negative = negative_group.nlargest(
            len(positive_group),
            "cosine_similarity"
        ).copy()

        hard_negative["sampling_type"] = "hard_negative"

        selected_groups.append(hard_negative)

        hard_negative_count += len(hard_negative)

        # Exclude selected hard negatives before random sampling.
        remaining_negatives = negative_group.drop(
            index=hard_negative.index
        )

        number_of_random_negatives = min(
            RANDOM_NEGATIVES_PER_POSITIVE * len(positive_group),
            len(remaining_negatives)
        )

        if number_of_random_negatives > 0:

            random_negatives = remaining_negatives.sample(
                n=number_of_random_negatives,
                random_state=RANDOM_SEED + query_index
            ).copy()

            random_negatives["sampling_type"] = "random_negative"

            selected_groups.append(random_negatives)

            random_negative_count += len(random_negatives)

    if not selected_groups:
        raise ValueError("No training pairs were selected.")

    training_pairs = pd.concat(
        selected_groups,
        ignore_index=True
    )

    training_pairs = training_pairs.sample(
        frac=1,
        random_state=RANDOM_SEED
    ).reset_index(drop=True)

    training_pairs["language"] = language

    positive_count = int(training_pairs["is_positive"].sum())

    negative_count = len(training_pairs) - positive_count

    positive_rate = positive_count / len(training_pairs)

    output_path = OUTPUT_DIR / f"{language}_train_pairs_hard_mixed.csv"

    training_pairs.to_csv(output_path, index=False)

    statistics = {
        "language": language,
        "total_candidate_edges": len(edges),
        "positive_queries": positive_queries,
        "queries_skipped": skipped_queries,
        "positive_pairs": positive_count,
        "hard_negative_pairs": hard_negative_count,
        "random_negative_pairs": random_negative_count,
        "total_negative_pairs": negative_count,
        "total_training_pairs": len(training_pairs),
        "positive_rate": positive_rate,
        "hard_negatives_per_positive": 1,
        "random_negatives_per_positive": RANDOM_NEGATIVES_PER_POSITIVE
    }

    stats_path = OUTPUT_DIR / f"{language}_hard_mixed_stats.json"

    with open(stats_path, "w") as file:
        json.dump(statistics, file, indent=4)

    print("\nTraining dataset created.")
    print(f"Positive pairs: {positive_count}")
    print(f"Hard negatives: {hard_negative_count}")
    print(f"Random negatives: {random_negative_count}")
    print(f"Total pairs: {len(training_pairs)}")
    print(f"Positive rate: {positive_rate:.2%}")
    print(f"Queries skipped: {skipped_queries}")
    print(f"Saved to: {output_path}")

    return statistics


def main():

    all_statistics = []

    for language in LANGUAGES:

        statistics = prepare_language_pairs(language)

        all_statistics.append(statistics)

    summary_path = OUTPUT_DIR / "hard_mixed_summary.json"

    with open(summary_path, "w") as file:
        json.dump(all_statistics, file, indent=4)

    print("\n===================================")
    print("ALL HARD-MIXED DATASETS CREATED")
    print("===================================")


if __name__ == "__main__":
    main()
