
import json
import gc
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

PAIR_DIR = ROOT / "data" / "reranking" / "labse"

NYSTROM_DIR = (
    ROOT / "data" / "graphs" / "labse" / "nystrom"
)

EXTENDED_DIR = NYSTROM_DIR / "extended"

CANDIDATE_DIR = PAIR_DIR / "candidates"

SVM_OUTPUT_DIR = PAIR_DIR / "svm_results"
MODEL_DIR = SVM_OUTPUT_DIR / "models"

TEST_PREDICTION_DIR = (
    SVM_OUTPUT_DIR / "test_predictions"
)

TEST_PREDICTION_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

LANGUAGES = ["hi", "pa"]
STRATEGIES = ["random", "hard_mixed"]

BATCH_SIZE = 4096
EXPECTED_QUERIES = 750
EXPECTED_FEATURE_DIM = 32


# ============================================================
# LOAD AND VERIFY TEST DATA
# ============================================================

def load_test_data(language):

    print("\nLoading test data...")

    feature_path = (
        EXTENDED_DIR
        / f"{language}_test_nystrom.npz"
    )

    candidate_path = (
        CANDIDATE_DIR
        / f"{language}_test_candidates.csv"
    )

    if not feature_path.exists():
        raise FileNotFoundError(feature_path)

    if not candidate_path.exists():
        raise FileNotFoundError(candidate_path)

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

    # --------------------------------------------------------
    # DIMENSION CHECKS
    # --------------------------------------------------------

    expected_shape = (
        EXPECTED_QUERIES,
        EXPECTED_FEATURE_DIM,
    )

    if english_features.shape != expected_shape:
        raise ValueError(
            f"Unexpected English feature shape: "
            f"{english_features.shape}"
        )

    if target_features.shape != expected_shape:
        raise ValueError(
            f"Unexpected target feature shape: "
            f"{target_features.shape}"
        )

    if len(pair_ids) != EXPECTED_QUERIES:
        raise ValueError("Unexpected number of test pair IDs.")

    if not np.isfinite(english_features).all():
        raise ValueError("Invalid English test features.")

    if not np.isfinite(target_features).all():
        raise ValueError("Invalid target test features.")

    # --------------------------------------------------------
    # REQUIRED COLUMNS
    # --------------------------------------------------------

    required_columns = [
        "query_index",
        "target_index",
        "query_pair_id",
        "target_pair_id",
        "cosine_similarity",
        "is_positive",
    ]

    missing = [
        column
        for column in required_columns
        if column not in candidates.columns
    ]

    if missing:
        raise ValueError(
            f"Missing candidate columns: {missing}"
        )

    if candidates.empty:
        raise ValueError("Test candidate file is empty.")

    # --------------------------------------------------------
    # INDEX VALIDATION
    # --------------------------------------------------------

    query_indices = candidates[
        "query_index"
    ].to_numpy(dtype=np.int32)

    target_indices = candidates[
        "target_index"
    ].to_numpy(dtype=np.int32)

    if (
        np.any(query_indices < 0)
        or np.any(query_indices >= EXPECTED_QUERIES)
    ):
        raise ValueError("Invalid test query indices.")

    if (
        np.any(target_indices < 0)
        or np.any(target_indices >= EXPECTED_QUERIES)
    ):
        raise ValueError("Invalid test target indices.")

    # --------------------------------------------------------
    # PAIR ID ALIGNMENT
    # --------------------------------------------------------

    expected_query_ids = pair_ids[query_indices]

    actual_query_ids = (
        candidates["query_pair_id"]
        .astype(str)
        .to_numpy()
    )

    if not np.array_equal(
        expected_query_ids,
        actual_query_ids,
    ):
        raise ValueError(
            "Test English query ID alignment failed."
        )

    expected_target_ids = pair_ids[target_indices]

    actual_target_ids = (
        candidates["target_pair_id"]
        .astype(str)
        .to_numpy()
    )

    if not np.array_equal(
        expected_target_ids,
        actual_target_ids,
    ):
        raise ValueError(
            "Test target document ID alignment failed."
        )

    # --------------------------------------------------------
    # LABEL VALIDATION
    # --------------------------------------------------------

    expected_labels = (
        actual_query_ids == actual_target_ids
    ).astype(np.int8)

    actual_labels = candidates[
        "is_positive"
    ].to_numpy(dtype=np.int8)

    if not np.array_equal(
        expected_labels,
        actual_labels,
    ):
        raise ValueError(
            "Test candidate labels are incorrect."
        )

    # --------------------------------------------------------
    # QUERY COVERAGE
    # --------------------------------------------------------

    present_queries = set(query_indices.tolist())

    missing_queries = (
        set(range(EXPECTED_QUERIES))
        - present_queries
    )

    print("Test feature shape:", english_features.shape)
    print("Test candidates:", len(candidates))
    print("Queries with candidates:", len(present_queries))
    print("Queries without candidates:", len(missing_queries))

    if missing_queries:
        print(
            "Warning: Some test queries have no candidates. "
            "They will count as retrieval failures."
        )

    return (
        english_features,
        target_features,
        candidates,
    )


# ============================================================
# SCORE TEST CANDIDATES
# ============================================================

def score_test_candidates(
    model,
    scaler,
    english_features,
    target_features,
    candidates,
):

    query_indices = candidates[
        "query_index"
    ].to_numpy(dtype=np.int32)

    target_indices = candidates[
        "target_index"
    ].to_numpy(dtype=np.int32)

    cosine_values = candidates[
        "cosine_similarity"
    ].to_numpy(dtype=np.float32)

    scores = np.empty(
        len(candidates),
        dtype=np.float32,
    )

    total = len(candidates)

    for start in range(0, total, BATCH_SIZE):

        end = min(start + BATCH_SIZE, total)

        q = english_features[
            query_indices[start:end]
        ]

        d = target_features[
            target_indices[start:end]
        ]

        cosine = cosine_values[
            start:end
        ].reshape(-1, 1)

        # 32 x 32 tensor product = 1024 features.
        tensor_features = (
            q[:, :, np.newaxis]
            * d[:, np.newaxis, :]
        ).reshape(len(q), -1)

        # Add cosine similarity = 1025 total features.
        X_batch = np.concatenate(
            [tensor_features, cosine],
            axis=1,
        ).astype(np.float32, copy=False)

        X_scaled = scaler.transform(X_batch)

        scores[start:end] = (
            model.decision_function(X_scaled)
            .astype(np.float32)
        )

        print(
            f"Scored {end:,}/{total:,} test candidates"
        )

        del q, d, cosine
        del tensor_features, X_batch, X_scaled

    return scores


# ============================================================
# RANKING METRICS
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

    candidate_recall_count = 0

    grouped = {
        int(query_index): group
        for query_index, group
        in df.groupby("query_index")
    }

    # Evaluate all 750 queries, including queries
    # that might have no retrieved candidates.
    for query_index in range(EXPECTED_QUERIES):

        group = grouped.get(query_index)

        if group is None or group.empty:

            reciprocal_ranks.append(0.0)
            recall_at_1.append(0)
            recall_at_5.append(0)
            recall_at_10.append(0)
            ndcg_at_10.append(0.0)

            continue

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

        if len(positive_positions) != 1:
            raise ValueError(
                f"Expected exactly one positive for "
                f"query {query_index}, found "
                f"{len(positive_positions)}"
            )

        candidate_recall_count += 1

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

    return {
        "language": language,
        "strategy": strategy,
        "score_type": score_column,
        "queries": EXPECTED_QUERIES,
        "candidate_recall": (
            candidate_recall_count / EXPECTED_QUERIES
        ),
        "Recall@1": float(np.mean(recall_at_1)),
        "Recall@5": float(np.mean(recall_at_5)),
        "Recall@10": float(np.mean(recall_at_10)),
        "MRR": float(np.mean(reciprocal_ranks)),
        "nDCG@10": float(np.mean(ndcg_at_10)),
    }


# ============================================================
# EVALUATE ONE SAVED MODEL
# ============================================================

def evaluate_one_model(
    language,
    strategy,
    english_features,
    target_features,
    candidates,
):

    print("\n" + "=" * 65)
    print(f"LANGUAGE: {language.upper()}")
    print(f"STRATEGY: {strategy.upper()}")
    print("=" * 65)

    model_path = (
        MODEL_DIR
        / f"{language}_{strategy}_linear_svm.joblib"
    )

    if not model_path.exists():
        raise FileNotFoundError(model_path)

    # --------------------------------------------------------
    # LOAD SAVED MODEL AND SCALER
    # --------------------------------------------------------

    saved_model = joblib.load(model_path)

    model = saved_model["model"]
    scaler = saved_model["scaler"]

    if saved_model["language"] != language:
        raise ValueError("Loaded model language mismatch.")

    if saved_model["strategy"] != strategy:
        raise ValueError("Loaded model strategy mismatch.")

    if saved_model["feature_dimension"] != 1025:
        raise ValueError("Unexpected saved feature dimension.")

    print("Loaded model:", model_path)
    print("Model iterations:", model.n_iter_)

    # --------------------------------------------------------
    # SCORE TEST CANDIDATES
    # --------------------------------------------------------

    svm_scores = score_test_candidates(
        model,
        scaler,
        english_features,
        target_features,
        candidates,
    )

    evaluation_df = candidates.copy()

    evaluation_df["svm_score"] = svm_scores

    # --------------------------------------------------------
    # COSINE BASELINE
    # --------------------------------------------------------

    baseline_metrics = calculate_ranking_metrics(
        evaluation_df,
        "cosine_similarity",
        language,
        strategy,
    )

    # --------------------------------------------------------
    # SVM RERANKING
    # --------------------------------------------------------

    svm_metrics = calculate_ranking_metrics(
        evaluation_df,
        "svm_score",
        language,
        strategy,
    )

    # --------------------------------------------------------
    # SAVE PREDICTIONS
    # --------------------------------------------------------

    prediction_path = (
        TEST_PREDICTION_DIR
        / f"{language}_{strategy}_test_scores.csv"
    )

    evaluation_df.to_csv(
        prediction_path,
        index=False,
    )

    # --------------------------------------------------------
    # PRINT RESULTS
    # --------------------------------------------------------

    print("\nCOSINE BASELINE")

    for key, value in baseline_metrics.items():
        print(f"{key}: {value}")

    print("\nGRAPH-KERNEL + SVM")

    for key, value in svm_metrics.items():
        print(f"{key}: {value}")

    print("\nTest predictions saved:", prediction_path)

    del evaluation_df
    del svm_scores
    del saved_model
    del model
    del scaler

    gc.collect()

    return baseline_metrics, svm_metrics


# ============================================================
# MAIN
# ============================================================

def main():

    all_metrics = []

    for language in LANGUAGES:

        print("\n" + "#" * 65)
        print(f"LOADING {language.upper()} TEST DATA")
        print("#" * 65)

        (
            english_features,
            target_features,
            candidates,
        ) = load_test_data(language)

        for strategy in STRATEGIES:

            baseline, svm = evaluate_one_model(
                language,
                strategy,
                english_features,
                target_features,
                candidates,
            )

            all_metrics.append(baseline)
            all_metrics.append(svm)

        del english_features
        del target_features
        del candidates

        gc.collect()

    # --------------------------------------------------------
    # SAVE FINAL METRICS
    # --------------------------------------------------------

    metrics_df = pd.DataFrame(all_metrics)

    metrics_path = (
        SVM_OUTPUT_DIR / "test_metrics.csv"
    )

    metrics_df.to_csv(
        metrics_path,
        index=False,
    )

    summary_path = (
        SVM_OUTPUT_DIR / "test_metrics.json"
    )

    with open(summary_path, "w") as f:

        json.dump(
            all_metrics,
            f,
            indent=4,
        )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("FINAL TEST EVALUATION COMPLETED")
    print("=" * 75)

    print(
        metrics_df[
            [
                "language",
                "strategy",
                "score_type",
                "candidate_recall",
                "Recall@1",
                "Recall@5",
                "Recall@10",
                "MRR",
                "nDCG@10",
            ]
        ].to_string(index=False)
    )

    print("\nTest metrics saved:", metrics_path)
    print("Test JSON saved:", summary_path)

    print(
        "\nIMPORTANT: These are final test results. "
        "Do not use them to tune model parameters."
    )


if __name__ == "__main__":
    main()
