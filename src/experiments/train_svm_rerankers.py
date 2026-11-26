
import json
import gc
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

PAIR_DIR = ROOT / "data" / "reranking" / "labse"
TRAIN_FEATURE_DIR = PAIR_DIR / "features" / "train"

NYSTROM_DIR = (
    ROOT / "data" / "graphs" / "labse" / "nystrom"
)

EXTENDED_DIR = NYSTROM_DIR / "extended"

CANDIDATE_DIR = PAIR_DIR / "candidates"

OUTPUT_DIR = PAIR_DIR / "svm_results"
MODEL_DIR = OUTPUT_DIR / "models"
PREDICTION_DIR = OUTPUT_DIR / "validation_predictions"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
PREDICTION_DIR.mkdir(parents=True, exist_ok=True)

LANGUAGES = ["hi", "pa"]
DATASET_TYPES = ["random", "hard_mixed"]

BATCH_SIZE = 4096

SVM_C = 1.0
MAX_ITERATIONS = 100000
SVM_TOLERANCE = 1e-3


# ============================================================
# METRICS
# ============================================================

def calculate_ranking_metrics(
    df,
    score_column,
    language,
    strategy,
):

    reciprocal_ranks = []
    recall_at_1 = []
    recall_at_5 = []
    recall_at_10 = []
    ndcg_at_10 = []

    candidate_recall = 0

    for query_index, group in df.groupby("query_index"):

        ranked = group.sort_values(
            score_column,
            ascending=False,
            kind="stable",
        )

        positive_positions = np.flatnonzero(
            ranked["is_positive"].to_numpy() == 1
        )

        if len(positive_positions) == 0:
            reciprocal_ranks.append(0.0)
            recall_at_1.append(0)
            recall_at_5.append(0)
            recall_at_10.append(0)
            ndcg_at_10.append(0.0)
            continue

        candidate_recall += 1

        if len(positive_positions) != 1:
            raise ValueError(
                f"Expected one positive for query {query_index}"
            )

        rank = int(positive_positions[0]) + 1

        reciprocal_ranks.append(1.0 / rank)

        recall_at_1.append(int(rank <= 1))
        recall_at_5.append(int(rank <= 5))
        recall_at_10.append(int(rank <= 10))

        if rank <= 10:
            ndcg_at_10.append(
                1.0 / np.log2(rank + 1)
            )
        else:
            ndcg_at_10.append(0.0)

    number_of_queries = df["query_index"].nunique()

    return {
        "language": language,
        "strategy": strategy,
        "score_type": score_column,
        "queries": int(number_of_queries),
        "candidate_recall": candidate_recall / number_of_queries,
        "Recall@1": float(np.mean(recall_at_1)),
        "Recall@5": float(np.mean(recall_at_5)),
        "Recall@10": float(np.mean(recall_at_10)),
        "MRR": float(np.mean(reciprocal_ranks)),
        "nDCG@10": float(np.mean(ndcg_at_10)),
    }


# ============================================================
# VERIFY VALIDATION FEATURE ALIGNMENT
# ============================================================

def load_validation_data(language):

    feature_path = (
        EXTENDED_DIR
        / f"{language}_validation_nystrom.npz"
    )

    candidate_path = (
        CANDIDATE_DIR
        / f"{language}_validation_candidates.csv"
    )

    feature_data = np.load(
        feature_path,
        allow_pickle=True,
    )

    pair_ids = feature_data["pair_ids"].astype(str)

    english_features = feature_data[
        "english_features"
    ].astype(np.float32)

    target_features = feature_data[
        "target_features"
    ].astype(np.float32)

    candidates = pd.read_csv(candidate_path)

    if english_features.shape != (750, 32):
        raise ValueError("Unexpected English feature shape.")

    if target_features.shape != (750, 32):
        raise ValueError("Unexpected target feature shape.")

    if len(pair_ids) != 750:
        raise ValueError("Unexpected validation pair ID count.")

    if not np.isfinite(english_features).all():
        raise ValueError("Invalid English validation features.")

    if not np.isfinite(target_features).all():
        raise ValueError("Invalid target validation features.")

    query_indices = candidates["query_index"].to_numpy(
        dtype=np.int32
    )

    target_indices = candidates["target_index"].to_numpy(
        dtype=np.int32
    )

    if (
        np.any(query_indices < 0)
        or np.any(query_indices >= len(pair_ids))
    ):
        raise ValueError("Invalid query indices in candidates.")

    if (
        np.any(target_indices < 0)
        or np.any(target_indices >= len(pair_ids))
    ):
        raise ValueError("Invalid target indices in candidates.")

    if not np.array_equal(
        pair_ids[query_indices],
        candidates["query_pair_id"].astype(str).to_numpy(),
    ):
        raise ValueError("English query ID alignment failed.")

    if not np.array_equal(
        pair_ids[target_indices],
        candidates["target_pair_id"].astype(str).to_numpy(),
    ):
        raise ValueError("Target document ID alignment failed.")

    expected_labels = (
        candidates["query_pair_id"].astype(str).to_numpy()
        == candidates["target_pair_id"].astype(str).to_numpy()
    ).astype(np.int8)

    actual_labels = candidates["is_positive"].to_numpy(
        dtype=np.int8
    )

    if not np.array_equal(expected_labels, actual_labels):
        raise ValueError("Validation labels are incorrect.")

    return (
        english_features,
        target_features,
        candidates,
    )


# ============================================================
# SCORE VALIDATION CANDIDATES IN BATCHES
# ============================================================

def score_validation_candidates(
    model,
    scaler,
    english_features,
    target_features,
    candidates,
):

    query_indices = candidates["query_index"].to_numpy(
        dtype=np.int32
    )

    target_indices = candidates["target_index"].to_numpy(
        dtype=np.int32
    )

    cosine_values = candidates[
        "cosine_similarity"
    ].to_numpy(dtype=np.float32)

    scores = np.empty(
        len(candidates),
        dtype=np.float32,
    )

    for start in range(0, len(candidates), BATCH_SIZE):

        end = min(start + BATCH_SIZE, len(candidates))

        q = english_features[
            query_indices[start:end]
        ]

        d = target_features[
            target_indices[start:end]
        ]

        cosine = cosine_values[
            start:end
        ].reshape(-1, 1)

        # Construct the 1024-dimensional tensor product.
        tensor_features = (
            q[:, :, np.newaxis]
            * d[:, np.newaxis, :]
        ).reshape(len(q), -1)

        # Add cosine similarity as feature 1025.
        X_batch = np.concatenate(
            [tensor_features, cosine],
            axis=1,
        )

        X_batch = X_batch.astype(
            np.float32,
            copy=False,
        )

        X_scaled = scaler.transform(X_batch)

        scores[start:end] = model.decision_function(
            X_scaled
        ).astype(np.float32)

        if end % 20000 < BATCH_SIZE:
            print(
                f"Scored {end:,}/{len(candidates):,} candidates"
            )

        del q, d, cosine
        del tensor_features, X_batch, X_scaled

    return scores


# ============================================================
# TRAIN ONE SVM
# ============================================================

def train_one_model(language, strategy):

    print("\n" + "=" * 65)
    print(f"LANGUAGE: {language.upper()}")
    print(f"STRATEGY: {strategy.upper()}")
    print("=" * 65)

    # --------------------------------------------------------
    # LOAD TRAINING FEATURES
    # --------------------------------------------------------

    train_path = (
        TRAIN_FEATURE_DIR
        / f"{language}_{strategy}_train_features.npz"
    )

    train_data = np.load(
        train_path,
        allow_pickle=True,
    )

    X_train = train_data["X"].astype(np.float32)
    y_train = train_data["y"].astype(np.int8)

    if X_train.shape[1] != 1025:
        raise ValueError("Unexpected training feature dimension.")

    if not np.isfinite(X_train).all():
        raise ValueError("Training features contain invalid values.")

    if len(np.unique(y_train)) != 2:
        raise ValueError("Training data must contain both classes.")

    print("Training shape:", X_train.shape)
    print("Positive samples:", int(y_train.sum()))
    print("Negative samples:", int(len(y_train) - y_train.sum()))

    # --------------------------------------------------------
    # FIT SCALER ON TRAINING DATA ONLY
    # --------------------------------------------------------

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(
        X_train
    ).astype(np.float32)

    # --------------------------------------------------------
    # TRAIN LINEAR SVM
    # --------------------------------------------------------

    model = LinearSVC(
        C=SVM_C,
        class_weight=None,
        max_iter=MAX_ITERATIONS,
        dual=False,
        random_state=42,
        tol=SVM_TOLERANCE,
    )

    model.fit(
        X_train_scaled,
        y_train,
    )

    print("SVM training completed.")
    print("Iterations:", model.n_iter_)

    if model.n_iter_ >= MAX_ITERATIONS:
        raise RuntimeError(
            "SVM may not have converged. "
            "Investigate feature scaling and optimization "
            "before proceeding."
        )

    # --------------------------------------------------------
    # SAVE TRAINED MODEL
    # --------------------------------------------------------

    model_path = (
        MODEL_DIR
        / f"{language}_{strategy}_linear_svm.joblib"
    )

    joblib.dump(
        {
            "scaler": scaler,
            "model": model,
            "feature_dimension": 1025,
            "C": SVM_C,
            "tolerance": SVM_TOLERANCE,
            "max_iterations": MAX_ITERATIONS,
            "strategy": strategy,
            "language": language,
        },
        model_path,
    )

    print("Model saved:", model_path)

    # --------------------------------------------------------
    # LOAD VALIDATION CANDIDATES
    # --------------------------------------------------------

    (
        english_features,
        target_features,
        candidates,
    ) = load_validation_data(language)

    print("Validation candidates:", len(candidates))

    # --------------------------------------------------------
    # SCORE CANDIDATES
    # --------------------------------------------------------

    svm_scores = score_validation_candidates(
        model,
        scaler,
        english_features,
        target_features,
        candidates,
    )

    evaluation_df = candidates.copy()

    evaluation_df["svm_score"] = svm_scores

    # --------------------------------------------------------
    # BASELINE AND SVM RANKING METRICS
    # --------------------------------------------------------

    baseline_metrics = calculate_ranking_metrics(
        evaluation_df,
        "cosine_similarity",
        language,
        strategy,
    )

    svm_metrics = calculate_ranking_metrics(
        evaluation_df,
        "svm_score",
        language,
        strategy,
    )

    prediction_path = (
        PREDICTION_DIR
        / f"{language}_{strategy}_validation_scores.csv"
    )

    evaluation_df.to_csv(
        prediction_path,
        index=False,
    )

    print("\nCOSINE BASELINE")
    for key, value in baseline_metrics.items():
        print(f"{key}: {value}")

    print("\nGRAPH-KERNEL + SVM")
    for key, value in svm_metrics.items():
        print(f"{key}: {value}")

    print("\nPredictions saved:", prediction_path)

    del X_train, X_train_scaled, train_data
    del evaluation_df, candidates
    del english_features, target_features
    del scaler, model

    gc.collect()

    return baseline_metrics, svm_metrics


# ============================================================
# MAIN
# ============================================================

def main():

    all_metrics = []

    for language in LANGUAGES:

        for strategy in DATASET_TYPES:

            baseline, svm = train_one_model(
                language,
                strategy,
            )

            all_metrics.append(baseline)
            all_metrics.append(svm)

    metrics_df = pd.DataFrame(all_metrics)

    metrics_path = OUTPUT_DIR / "validation_metrics.csv"

    metrics_df.to_csv(
        metrics_path,
        index=False,
    )

    summary_path = OUTPUT_DIR / "validation_metrics.json"

    with open(summary_path, "w") as f:
        json.dump(
            all_metrics,
            f,
            indent=4,
        )

    print("\n" + "=" * 65)
    print("ALL SVM EXPERIMENTS COMPLETED")
    print("=" * 65)

    print(
        metrics_df[
            [
                "language",
                "strategy",
                "score_type",
                "Recall@1",
                "Recall@5",
                "Recall@10",
                "MRR",
                "nDCG@10",
            ]
        ].to_string(index=False)
    )

    print("\nMetrics saved:", metrics_path)
    print("JSON saved:", summary_path)


if __name__ == "__main__":
    main()
