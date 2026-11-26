
from pathlib import Path
import math

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PREDICTIONS_DIR = (
    PROJECT_ROOT
    / "data"
    / "reranking"
    / "labse"
    / "svm_results"
    / "test_predictions"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "reranking"
    / "labse"
    / "svm_results"
    / "test_significance"
)

LANGUAGES = ["hi", "pa"]

STRATEGIES = ["random", "hard_mixed"]

N_QUERIES = 750
N_BOOTSTRAP = 10_000
RANDOM_SEED = 42

METRICS = ["recall@1", "recall@5", "recall@10", "mrr", "ndcg@10"]


# ============================================================
# LOAD AND VALIDATE PREDICTIONS
# ============================================================

def load_predictions(language, strategy):
    filename = f"{language}_{strategy}_test_scores.csv"
    filepath = PREDICTIONS_DIR / filename

    if not filepath.exists():
        raise FileNotFoundError(
            f"Missing prediction file: {filepath}"
        )

    df = pd.read_csv(filepath)

    required_columns = {
        "query_index",
        "target_index",
        "cosine_similarity",
        "is_positive",
        "svm_score",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"{filename} is missing columns: {sorted(missing)}"
        )

    numeric_columns = [
        "query_index",
        "target_index",
        "cosine_similarity",
        "svm_score",
        "is_positive",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="raise"
        )

    if not np.isfinite(
        df[["cosine_similarity", "svm_score"]].to_numpy()
    ).all():
        raise ValueError(
            f"Non-finite scores found in {filename}"
        )

    if not df["is_positive"].isin([0, 1]).all():
        raise ValueError(
            f"Invalid labels found in {filename}"
        )

    if not df["query_index"].between(
        0, N_QUERIES - 1
    ).all():
        raise ValueError(
            f"Unexpected query index in {filename}"
        )

    # Each query should have at most one designated gold result.
    positive_counts = (
        df.groupby("query_index")["is_positive"].sum()
    )

    if (positive_counts > 1).any():
        raise ValueError(
            f"Multiple positive candidates found for a query "
            f"in {filename}"
        )

    return df


# ============================================================
# PER-QUERY RANKING METRICS
# ============================================================

def calculate_query_metrics(df, score_column):
    """
    Calculates metrics independently for every query.

    Queries with no retrieved gold candidate receive zero
    for every metric.
    """

    results = []

    grouped = {
        int(query_id): group
        for query_id, group in df.groupby("query_index")
    }

    for query_id in range(N_QUERIES):

        query_metrics = {
            "query_index": query_id,
            "recall@1": 0.0,
            "recall@5": 0.0,
            "recall@10": 0.0,
            "mrr": 0.0,
            "ndcg@10": 0.0,
        }

        if query_id not in grouped:
            results.append(query_metrics)
            continue

        candidates = grouped[query_id]

        # Stable sorting ensures deterministic tie handling.
        ranked = candidates.sort_values(
            score_column,
            ascending=False,
            kind="mergesort"
        )

        labels = ranked["is_positive"].to_numpy()

        positive_positions = np.flatnonzero(labels == 1)

        if len(positive_positions) > 1:
            raise ValueError(
                f"Multiple gold results for query {query_id}"
            )

        if len(positive_positions) == 1:

            # Convert zero-based position to one-based rank.
            rank = int(positive_positions[0]) + 1

            query_metrics["recall@1"] = float(rank <= 1)
            query_metrics["recall@5"] = float(rank <= 5)
            query_metrics["recall@10"] = float(rank <= 10)

            query_metrics["mrr"] = 1.0 / rank

            if rank <= 10:
                query_metrics["ndcg@10"] = (
                    1.0 / math.log2(rank + 1)
                )

        results.append(query_metrics)

    return pd.DataFrame(results)


# ============================================================
# PAIRED BOOTSTRAP CONFIDENCE INTERVAL
# ============================================================

def paired_bootstrap(
    cosine_values,
    svm_values,
    rng
):
    """
    Calculates the paired difference:

        SVM metric - cosine metric

    The same query indices are resampled for both methods.
    """

    differences = (
        svm_values - cosine_values
    )

    observed_difference = float(
        np.mean(differences)
    )

    n = len(differences)

    bootstrap_differences = np.empty(
        N_BOOTSTRAP,
        dtype=np.float64
    )

    for i in range(N_BOOTSTRAP):

        sampled_indices = rng.integers(
            0,
            n,
            size=n
        )

        bootstrap_differences[i] = np.mean(
            differences[sampled_indices]
        )

    ci_low, ci_high = np.percentile(
        bootstrap_differences,
        [2.5, 97.5]
    )

    # Two-sided bootstrap sign-based p-value.
    p_lower = (
        np.sum(bootstrap_differences <= 0) + 1
    ) / (N_BOOTSTRAP + 1)

    p_upper = (
        np.sum(bootstrap_differences >= 0) + 1
    ) / (N_BOOTSTRAP + 1)

    bootstrap_p = min(
        1.0,
        2.0 * min(p_lower, p_upper)
    )

    return {
        "difference": observed_difference,
        "ci_95_low": float(ci_low),
        "ci_95_high": float(ci_high),
        "bootstrap_p_value": float(bootstrap_p),
    }


# ============================================================
# EXACT MCNEMAR TEST FOR RECALL@1
# ============================================================

def exact_mcnemar(cosine_top1, svm_top1):
    """
    Exact two-sided McNemar test.

    b: cosine correct, SVM incorrect
    c: cosine incorrect, SVM correct

    Under the null hypothesis, discordant outcomes
    are equally likely in either direction.
    """

    cosine_top1 = np.asarray(cosine_top1, dtype=bool)
    svm_top1 = np.asarray(svm_top1, dtype=bool)

    b = int(
        np.sum(cosine_top1 & ~svm_top1)
    )

    c = int(
        np.sum(~cosine_top1 & svm_top1)
    )

    discordant = b + c

    if discordant == 0:
        p_value = 1.0

    else:
        # Exact lower-tail Binomial(n, 0.5) probability.
        # The smaller discordant count is always <= n/2.
        k_max = min(b, c)

        probability = 2.0 ** (-discordant)
        cumulative_probability = probability

        for k in range(1, k_max + 1):
            probability *= (
                (discordant - k + 1) / k
            )

            cumulative_probability += probability

        p_value = min(
            1.0,
            2.0 * cumulative_probability
        )

    return {
        "cosine_only_correct": b,
        "svm_only_correct": c,
        "discordant_queries": discordant,
        "mcnemar_p_value": float(p_value),
    }


# ============================================================
# MAIN ANALYSIS
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    rng = np.random.default_rng(RANDOM_SEED)

    all_comparison_results = []
    all_mcnemar_results = []
    all_query_results = []
    all_candidate_results = []

    print("\n" + "=" * 65)
    print("PAIRED TEST SIGNIFICANCE ANALYSIS")
    print("=" * 65)

    print(f"Test queries per language: {N_QUERIES}")
    print(f"Bootstrap repetitions: {N_BOOTSTRAP}")
    print("Confidence interval: 95%")
    print("Random seed:", RANDOM_SEED)

    for language in LANGUAGES:

        print("\n" + "=" * 65)
        print(f"LANGUAGE: {language.upper()}")
        print("=" * 65)

        for strategy in STRATEGIES:

            print("\n" + "-" * 55)
            print(f"STRATEGY: {strategy.upper()}")
            print("-" * 55)

            df = load_predictions(
                language,
                strategy
            )

            cosine_metrics = calculate_query_metrics(
                df,
                "cosine_similarity"
            )

            svm_metrics = calculate_query_metrics(
                df,
                "svm_score"
            )

            # Confirm both methods evaluated the same queries.
            if not np.array_equal(
                cosine_metrics["query_index"].to_numpy(),
                svm_metrics["query_index"].to_numpy()
            ):
                raise ValueError(
                    "Query alignment mismatch."
                )

            candidate_recall = float(
                cosine_metrics["recall@10"].sum()
                / N_QUERIES
            )

            # Candidate recall must be calculated from
            # whether a gold result exists anywhere in the
            # candidate list, not only within top 10.
            positive_queries = (
                df.groupby("query_index")["is_positive"]
                .sum()
            )

            candidate_recall = float(
                (positive_queries > 0).sum()
                / N_QUERIES
            )

            all_candidate_results.append({
                "language": language,
                "strategy": strategy,
                "queries": N_QUERIES,
                "queries_with_gold_candidate": int(
                    (positive_queries > 0).sum()
                ),
                "candidate_recall": candidate_recall,
                "candidate_pairs": len(df),
            })

            print(
                f"Candidate recall: "
                f"{candidate_recall:.4f}"
            )

            cosine_top1 = cosine_metrics[
                "recall@1"
            ].to_numpy()

            svm_top1 = svm_metrics[
                "recall@1"
            ].to_numpy()

            # McNemar test for top-1 correctness.
            mcnemar_result = exact_mcnemar(
                cosine_top1,
                svm_top1
            )

            mcnemar_row = {
                "language": language,
                "strategy": strategy,
                **mcnemar_result,
            }

            all_mcnemar_results.append(
                mcnemar_row
            )

            print("\nMcNemar test:")
            print(
                "Cosine only correct:",
                mcnemar_result["cosine_only_correct"]
            )
            print(
                "SVM only correct:",
                mcnemar_result["svm_only_correct"]
            )
            print(
                "Exact p-value:",
                f"{mcnemar_result['mcnemar_p_value']:.6f}"
            )

            # Paired bootstrap for all ranking metrics.
            for metric in METRICS:

                cosine_values = cosine_metrics[
                    metric
                ].to_numpy()

                svm_values = svm_metrics[
                    metric
                ].to_numpy()

                bootstrap_result = paired_bootstrap(
                    cosine_values,
                    svm_values,
                    rng
                )

                row = {
                    "language": language,
                    "strategy": strategy,
                    "metric": metric,
                    "cosine": float(
                        np.mean(cosine_values)
                    ),
                    "svm": float(
                        np.mean(svm_values)
                    ),
                    **bootstrap_result,
                }

                all_comparison_results.append(row)

                print(
                    f"\n{metric.upper()}"
                )
                print(
                    f"Cosine: "
                    f"{row['cosine']:.6f}"
                )
                print(
                    f"SVM: "
                    f"{row['svm']:.6f}"
                )
                print(
                    f"Difference (SVM - cosine): "
                    f"{row['difference']:+.6f}"
                )
                print(
                    f"95% CI: "
                    f"[{row['ci_95_low']:+.6f}, "
                    f"{row['ci_95_high']:+.6f}]"
                )
                print(
                    f"Bootstrap p-value: "
                    f"{row['bootstrap_p_value']:.6f}"
                )

            # Save per-query metrics for auditability.
            query_output = cosine_metrics[
                ["query_index"] + METRICS
            ].copy()

            query_output = query_output.rename(
                columns={
                    metric: f"cosine_{metric}"
                    for metric in METRICS
                }
            )

            for metric in METRICS:
                query_output[f"svm_{metric}"] = (
                    svm_metrics[metric].to_numpy()
                )

                query_output[f"svm_minus_cosine_{metric}"] = (
                    svm_metrics[metric].to_numpy()
                    - cosine_metrics[metric].to_numpy()
                )

            query_output.insert(
                0,
                "strategy",
                strategy
            )

            query_output.insert(
                0,
                "language",
                language
            )

            all_query_results.append(
                query_output
            )

    # ========================================================
    # SAVE OUTPUTS
    # ========================================================

    comparison_df = pd.DataFrame(
        all_comparison_results
    )

    mcnemar_df = pd.DataFrame(
        all_mcnemar_results
    )

    query_df = pd.concat(
        all_query_results,
        ignore_index=True
    )

    candidate_df = pd.DataFrame(
        all_candidate_results
    )

    comparison_path = (
        OUTPUT_DIR / "paired_bootstrap_results.csv"
    )

    mcnemar_path = (
        OUTPUT_DIR / "mcnemar_results.csv"
    )

    query_path = (
        OUTPUT_DIR / "query_level_metrics.csv"
    )

    candidate_path = (
        OUTPUT_DIR / "candidate_recall_summary.csv"
    )

    comparison_df.to_csv(
        comparison_path,
        index=False
    )

    mcnemar_df.to_csv(
        mcnemar_path,
        index=False
    )

    query_df.to_csv(
        query_path,
        index=False
    )

    candidate_df.to_csv(
        candidate_path,
        index=False
    )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 65)
    print("FINAL SIGNIFICANCE SUMMARY")
    print("=" * 65)

    print("\nPaired bootstrap results:")
    print(
        comparison_df[
            [
                "language",
                "strategy",
                "metric",
                "difference",
                "ci_95_low",
                "ci_95_high",
                "bootstrap_p_value",
            ]
        ].to_string(index=False)
    )

    print("\nMcNemar results:")
    print(
        mcnemar_df.to_string(index=False)
    )

    print("\nCandidate recall:")
    print(
        candidate_df.to_string(index=False)
    )

    print("\nSaved files:")
    print(comparison_path)
    print(mcnemar_path)
    print(query_path)
    print(candidate_path)

    print("\n" + "=" * 65)
    print("SIGNIFICANCE ANALYSIS COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
