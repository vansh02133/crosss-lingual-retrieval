
import json
import time
from pathlib import Path

import numpy as np

from src.lsh.random_hyperplane import RandomHyperplaneLSH


# --------------------------------------------------
# 1. Paths and configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

EMBEDDING_DIR = PROJECT_ROOT / "data" / "embeddings" / "labse"

GRAPH_DIR = PROJECT_ROOT / "data" / "graphs" / "labse"

NYSTROM_DIR = GRAPH_DIR / "nystrom"

OUTPUT_DIR = NYSTROM_DIR / "extended"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LANGUAGES = ["hi", "pa"]

SPLITS = ["validation", "test"]

ALPHA = 0.8

N_TABLES = 24

N_BITS = 8

RANDOM_SEED = 42


# --------------------------------------------------
# 2. Extend new nodes into training feature space
# --------------------------------------------------

def extend_nodes(
    new_embeddings,
    training_embeddings,
    training_node_features,
    training_degrees,
    lsh_random_state
):

    number_of_new_nodes = len(new_embeddings)

    feature_dimension = training_node_features.shape[1]

    extended_features = np.zeros(
        (number_of_new_nodes, feature_dimension),
        dtype=np.float32
    )

    candidate_counts = []

    # Build an LSH index over training nodes.
    lsh = RandomHyperplaneLSH(
        n_tables=N_TABLES,
        n_bits=N_BITS,
        random_state=lsh_random_state
    )

    lsh.fit(training_embeddings)

    for node_index, embedding in enumerate(new_embeddings):

        candidate_indices = lsh.query(embedding)

        candidate_counts.append(len(candidate_indices))

        if not candidate_indices:
            continue

        candidate_indices = np.asarray(
            candidate_indices,
            dtype=np.int64
        )

        # Cosine similarity because embeddings are normalized.
        similarities = (
            training_embeddings[candidate_indices] @ embedding
        )

        # Use non-negative similarities as edge weights.
        weights = np.maximum(similarities, 0.0)

        valid = weights > 0

        candidate_indices = candidate_indices[valid]

        weights = weights[valid]

        if len(candidate_indices) == 0:
            continue

        new_node_degree = weights.sum()

        if new_node_degree <= 0:
            continue

        selected_degrees = training_degrees[candidate_indices]

        if np.any(selected_degrees <= 0):
            raise ValueError(
                "Training node has a non-positive degree."
            )

        # Symmetric degree normalization.
        normalized_weights = weights / np.sqrt(
            new_node_degree * selected_degrees
        )

        # Map the new node into the existing feature space.
        extended_features[node_index] = (
            ALPHA
            * normalized_weights
            @ training_node_features[candidate_indices]
        )

    if not np.isfinite(extended_features).all():
        raise ValueError("Non-finite extended features detected.")

    return extended_features, candidate_counts


# --------------------------------------------------
# 3. Process one language and split
# --------------------------------------------------

def process_language_split(language, split):

    print("\n" + "=" * 50)
    print(f"LANGUAGE: {language.upper()} | SPLIT: {split.upper()}")
    print("=" * 50)

    start_time = time.time()

    # Load training embeddings.
    train_path = EMBEDDING_DIR / "train.npz"

    with np.load(train_path, allow_pickle=True) as data:

        train_mask = data["languages"] == language

        train_pair_ids = data["pair_ids"][train_mask].astype(str)

        train_english = data["english_embeddings"][train_mask]

        train_target = data["target_embeddings"][train_mask]

    # Load new split embeddings.
    split_path = EMBEDDING_DIR / f"{split}.npz"

    with np.load(split_path, allow_pickle=True) as data:

        split_mask = data["languages"] == language

        pair_ids = data["pair_ids"][split_mask].astype(str)

        english_embeddings = data["english_embeddings"][split_mask]

        target_embeddings = data["target_embeddings"][split_mask]

    # Load training Nyström representation.
    nystrom_path = NYSTROM_DIR / f"{language}_train_nystrom.npz"

    with np.load(nystrom_path, allow_pickle=True) as data:

        train_node_features = data["node_features"]

        training_degrees = data["training_degrees"]

        saved_pair_ids = data["pair_ids"].astype(str)

        number_of_pairs = int(data["number_of_pairs"])

    # Verify training row alignment.
    if not np.array_equal(train_pair_ids, saved_pair_ids):
        raise ValueError("Training pair ID order does not match.")

    if len(train_pair_ids) != number_of_pairs:
        raise ValueError("Training pair count mismatch.")

    if len(training_degrees) != 2 * number_of_pairs:
        raise ValueError("Training degree dimensions are incorrect.")

    if train_node_features.shape[0] != 2 * number_of_pairs:
        raise ValueError("Training feature dimensions are incorrect.")

    print("Training pairs:", number_of_pairs)
    print("New split pairs:", len(pair_ids))

    # --------------------------------------------------
    # English nodes connect to training target nodes.
    # --------------------------------------------------

    target_node_features = train_node_features[
        number_of_pairs:
    ]

    target_training_degrees = training_degrees[
        number_of_pairs:
    ]

    english_features, english_candidate_counts = extend_nodes(
        new_embeddings=english_embeddings,
        training_embeddings=train_target,
        training_node_features=target_node_features,
        training_degrees=target_training_degrees,
        lsh_random_state=RANDOM_SEED
    )

    # --------------------------------------------------
    # Target nodes connect to training English nodes.
    # --------------------------------------------------

    english_node_features = train_node_features[
        :number_of_pairs
    ]

    english_training_degrees = training_degrees[
        :number_of_pairs
    ]

    target_features, target_candidate_counts = extend_nodes(
        new_embeddings=target_embeddings,
        training_embeddings=train_english,
        training_node_features=english_node_features,
        training_degrees=english_training_degrees,
        lsh_random_state=RANDOM_SEED + 1
    )

    # --------------------------------------------------
    # Save extended features.
    # --------------------------------------------------

    output_path = (
        OUTPUT_DIR / f"{language}_{split}_nystrom.npz"
    )

    np.savez_compressed(
        output_path,
        pair_ids=pair_ids,
        english_features=english_features,
        target_features=target_features,
        english_candidate_counts=np.asarray(
            english_candidate_counts,
            dtype=np.int32
        ),
        target_candidate_counts=np.asarray(
            target_candidate_counts,
            dtype=np.int32
        )
    )

    statistics = {
        "language": language,
        "split": split,
        "number_of_pairs": len(pair_ids),
        "feature_dimension": int(english_features.shape[1]),
        "english_mean_candidates": float(
            np.mean(english_candidate_counts)
        ),
        "target_mean_candidates": float(
            np.mean(target_candidate_counts)
        ),
        "english_zero_candidate_nodes": int(
            np.sum(np.asarray(english_candidate_counts) == 0)
        ),
        "target_zero_candidate_nodes": int(
            np.sum(np.asarray(target_candidate_counts) == 0)
        ),
        "english_finite": bool(
            np.isfinite(english_features).all()
        ),
        "target_finite": bool(
            np.isfinite(target_features).all()
        ),
        "elapsed_seconds": time.time() - start_time,
        "output_path": str(output_path)
    }

    stats_path = (
        OUTPUT_DIR / f"{language}_{split}_stats.json"
    )

    with open(stats_path, "w") as file:
        json.dump(statistics, file, indent=4)

    print("\nExtension completed.")
    print("English feature shape:", english_features.shape)
    print("Target feature shape:", target_features.shape)

    print(
        "Mean English candidates:",
        round(statistics["english_mean_candidates"], 2)
    )

    print(
        "Mean target candidates:",
        round(statistics["target_mean_candidates"], 2)
    )

    print(
        "English nodes without candidates:",
        statistics["english_zero_candidate_nodes"]
    )

    print(
        "Target nodes without candidates:",
        statistics["target_zero_candidate_nodes"]
    )

    print("Elapsed time:", round(statistics["elapsed_seconds"], 2))

    return statistics


# --------------------------------------------------
# 4. Run validation and test extensions
# --------------------------------------------------

def main():

    all_statistics = []

    for language in LANGUAGES:

        for split in SPLITS:

            statistics = process_language_split(
                language,
                split
            )

            all_statistics.append(statistics)

    summary_path = OUTPUT_DIR / "extension_summary.json"

    with open(summary_path, "w") as file:
        json.dump(all_statistics, file, indent=4)

    print("\n" + "=" * 50)
    print("ALL OUT-OF-SAMPLE FEATURES GENERATED")
    print("=" * 50)


if __name__ == "__main__":
    main()
