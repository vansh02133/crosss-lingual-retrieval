
import json
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = ROOT / "data" / "graphs" / "labse" / "nystrom"
PAIR_DIR = ROOT / "data" / "reranking" / "labse"

OUTPUT_DIR = PAIR_DIR / "features" / "train"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LANGUAGES = ["hi", "pa"]

DATASET_TYPES = {
    "random": "_train_pairs.csv",
    "hard_mixed": "_train_pairs_hard_mixed.csv",
}


# ============================================================
# LOAD TRAINING NODE FEATURES
# ============================================================

def load_node_features(language):

    path = MODEL_DIR / f"{language}_train_nystrom.npz"

    data = np.load(path, allow_pickle=True)

    node_features = data["node_features"].astype(np.float32)
    pair_ids = data["pair_ids"].astype(str)

    number_of_pairs = int(data["number_of_pairs"])

    if node_features.shape[0] != 2 * number_of_pairs:
        raise ValueError("Unexpected number of graph nodes.")

    if node_features.shape[1] != 32:
        raise ValueError("Expected 32-dimensional node features.")

    if len(pair_ids) != number_of_pairs:
        raise ValueError("Pair ID count does not match pair count.")

    if len(set(pair_ids)) != len(pair_ids):
        raise ValueError("Duplicate training pair IDs found.")

    english_features = node_features[:number_of_pairs]
    target_features = node_features[number_of_pairs:]

    feature_map = {
        pair_id: index
        for index, pair_id in enumerate(pair_ids)
    }

    return (
        english_features,
        target_features,
        feature_map,
    )


# ============================================================
# CONSTRUCT PAIR FEATURES
# ============================================================

def build_features(
    language,
    dataset_type,
    english_features,
    target_features,
    feature_map,
):

    suffix = DATASET_TYPES[dataset_type]

    csv_path = PAIR_DIR / f"{language}{suffix}"

    df = pd.read_csv(csv_path)

    required_columns = [
        "query_pair_id",
        "target_pair_id",
        "cosine_similarity",
        "is_positive",
        "language",
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Missing column: {column}")

    if not (df["language"] == language).all():
        raise ValueError("Language mismatch in training CSV.")

    query_ids = df["query_pair_id"].astype(str).to_numpy()
    target_ids = df["target_pair_id"].astype(str).to_numpy()

    # Map IDs to their corresponding training feature rows.
    missing_queries = sorted(set(query_ids) - set(feature_map))
    missing_targets = sorted(set(target_ids) - set(feature_map))

    if missing_queries or missing_targets:
        raise ValueError(
            f"Unknown pair IDs. "
            f"Missing queries: {len(missing_queries)}, "
            f"missing targets: {len(missing_targets)}"
        )

    query_indices = np.array(
        [feature_map[pair_id] for pair_id in query_ids],
        dtype=np.int32,
    )

    target_indices = np.array(
        [feature_map[pair_id] for pair_id in target_ids],
        dtype=np.int32,
    )

    q = english_features[query_indices]
    d = target_features[target_indices]

    # --------------------------------------------------------
    # TENSOR PRODUCT
    # --------------------------------------------------------

    # Each pair gets a 32 x 32 matrix.
    # Flattening produces 1024 graph-kernel features.

    tensor_features = (
        q[:, :, np.newaxis] *
        d[:, np.newaxis, :]
    ).reshape(len(df), -1)

    # Add cosine similarity as one additional feature.
    cosine = df["cosine_similarity"].to_numpy(
        dtype=np.float32
    ).reshape(-1, 1)

    X = np.concatenate(
        [tensor_features, cosine],
        axis=1,
    ).astype(np.float32)

    y = df["is_positive"].to_numpy(dtype=np.int8)

    # --------------------------------------------------------
    # LABEL VERIFICATION
    # --------------------------------------------------------

    expected_labels = (
        query_ids == target_ids
    ).astype(np.int8)

    if not np.array_equal(y, expected_labels):
        raise ValueError(
            "Labels do not match pair ID equality."
        )

    if not np.isfinite(X).all():
        raise ValueError("Non-finite values found in features.")

    if X.shape[1] != 1025:
        raise ValueError(
            f"Expected 1025 features, got {X.shape[1]}"
        )

    return X, y, df


# ============================================================
# MAIN
# ============================================================

def main():

    summary = []

    for language in LANGUAGES:

        print("\n" + "=" * 65)
        print(f"LANGUAGE: {language.upper()}")
        print("=" * 65)

        (
            english_features,
            target_features,
            feature_map,
        ) = load_node_features(language)

        print("English node features:", english_features.shape)
        print("Target node features:", target_features.shape)

        for dataset_type in DATASET_TYPES:

            print("\nDataset:", dataset_type)

            X, y, df = build_features(
                language,
                dataset_type,
                english_features,
                target_features,
                feature_map,
            )

            output_file = (
                OUTPUT_DIR
                / f"{language}_{dataset_type}_train_features.npz"
            )

            np.savez_compressed(
                output_file,
                X=X,
                y=y,
                query_pair_ids=df["query_pair_id"].astype(str).to_numpy(),
                target_pair_ids=df["target_pair_id"].astype(str).to_numpy(),
                cosine_similarity=df["cosine_similarity"].to_numpy(
                    dtype=np.float32
                ),
            )

            positives = int(y.sum())
            negatives = int(len(y) - positives)

            stats = {
                "language": language,
                "dataset_type": dataset_type,
                "number_of_pairs": int(len(y)),
                "feature_dimension": int(X.shape[1]),
                "positive_samples": positives,
                "negative_samples": negatives,
                "positive_rate": float(y.mean()),
                "all_features_finite": bool(np.isfinite(X).all()),
                "output_file": str(output_file),
            }

            summary.append(stats)

            print("Feature matrix:", X.shape)
            print("Positive samples:", positives)
            print("Negative samples:", negatives)
            print("Positive rate:", f"{y.mean():.4f}")
            print("All values finite:", np.isfinite(X).all())
            print("Saved:", output_file)

            del X, y, df

    summary_path = OUTPUT_DIR / "training_feature_summary.json"

    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=4)

    print("\n" + "=" * 65)
    print("ALL TRAINING PAIR FEATURES GENERATED")
    print("=" * 65)
    print("Summary:", summary_path)


if __name__ == "__main__":
    main()
