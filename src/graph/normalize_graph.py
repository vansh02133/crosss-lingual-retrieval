
import json
from pathlib import Path

import numpy as np
from scipy.sparse import diags, load_npz, save_npz


# --------------------------------------------------
# 1. Project paths and settings
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

GRAPH_DIR = PROJECT_ROOT / "data" / "graphs" / "labse"

LANGUAGES = ["hi", "pa"]

SYMMETRY_TOLERANCE = 1e-10


# --------------------------------------------------
# 2. Normalize one language graph
# --------------------------------------------------

def normalize_language_graph(language):

    print(f"\n{'=' * 45}")
    print(f"Processing language: {language.upper()}")
    print(f"{'=' * 45}")

    # Load original adjacency matrix
    graph_path = GRAPH_DIR / f"{language}_train_graph.npz"

    A = load_npz(graph_path).tocsr().astype(np.float64)

    print(f"Original graph shape: {A.shape}")
    print(f"Original nonzero entries: {A.nnz}")

    # --------------------------------------------------
    # 3. Verify original graph symmetry
    # --------------------------------------------------

    original_difference = A - A.T

    original_symmetry_error = (
        np.max(np.abs(original_difference.data))
        if original_difference.nnz > 0
        else 0.0
    )

    if original_symmetry_error > SYMMETRY_TOLERANCE:
        raise ValueError(
            f"Original graph is not symmetric. "
            f"Maximum difference: {original_symmetry_error}"
        )

    # --------------------------------------------------
    # 4. Calculate weighted node degrees
    # --------------------------------------------------

    degrees = np.asarray(A.sum(axis=1)).flatten()

    if np.any(degrees <= 0):
        raise ValueError(
            f"{language}: Graph contains nodes with zero degree."
        )

    print(f"Minimum weighted degree: {degrees.min():.4f}")
    print(f"Maximum weighted degree: {degrees.max():.4f}")
    print(f"Mean weighted degree: {degrees.mean():.4f}")

    # --------------------------------------------------
    # 5. Calculate inverse square-root degree matrix
    # --------------------------------------------------

    inverse_sqrt_degrees = 1.0 / np.sqrt(degrees)

    D_inverse_sqrt = diags(inverse_sqrt_degrees)

    # --------------------------------------------------
    # 6. Symmetric graph normalization
    # --------------------------------------------------

    S = D_inverse_sqrt @ A @ D_inverse_sqrt

    S = S.tocsr()

    S.eliminate_zeros()

    # --------------------------------------------------
    # 7. Verify normalized graph
    # --------------------------------------------------

    difference = S - S.T

    max_symmetry_difference = (
        np.max(np.abs(difference.data))
        if difference.nnz > 0
        else 0.0
    )

    finite_values = np.all(np.isfinite(S.data))

    if max_symmetry_difference > SYMMETRY_TOLERANCE:
        raise ValueError(
            f"Normalized graph is not symmetric. "
            f"Maximum difference: {max_symmetry_difference:.12e}"
        )

    if not finite_values:
        raise ValueError(
            "Normalized graph contains invalid values."
        )

    if S.shape != A.shape:
        raise ValueError(
            "Normalized graph shape has changed."
        )

    # --------------------------------------------------
    # 8. Save normalized graph
    # --------------------------------------------------

    output_path = (
        GRAPH_DIR / f"{language}_train_normalized.npz"
    )

    save_npz(output_path, S)

    # --------------------------------------------------
    # 9. Save normalization statistics
    # --------------------------------------------------

    statistics = {
        "language": language,
        "normalization": "D^(-1/2) A D^(-1/2)",
        "original_shape": list(A.shape),
        "normalized_shape": list(S.shape),
        "original_nonzero_entries": int(A.nnz),
        "normalized_nonzero_entries": int(S.nnz),
        "minimum_weighted_degree": float(degrees.min()),
        "maximum_weighted_degree": float(degrees.max()),
        "mean_weighted_degree": float(degrees.mean()),
        "minimum_normalized_weight": float(S.data.min()),
        "maximum_normalized_weight": float(S.data.max()),
        "mean_normalized_weight": float(S.data.mean()),
        "original_symmetry_difference": float(
            original_symmetry_error
        ),
        "maximum_normalized_symmetry_difference": float(
            max_symmetry_difference
        ),
        "symmetry_tolerance": SYMMETRY_TOLERANCE,
        "finite_values": bool(finite_values)
    }

    stats_path = (
        GRAPH_DIR / f"{language}_normalization_stats.json"
    )

    with open(stats_path, "w") as file:
        json.dump(statistics, file, indent=4)

    # --------------------------------------------------
    # 10. Display results
    # --------------------------------------------------

    print("\nNormalization completed.")
    print(f"Normalized shape: {S.shape}")
    print(f"Normalized nonzero entries: {S.nnz}")

    print(
        f"Minimum normalized weight: {S.data.min():.6f}"
    )
    print(
        f"Maximum normalized weight: {S.data.max():.6f}"
    )
    print(
        f"Mean normalized weight: {S.data.mean():.6f}"
    )

    print(
        "Maximum symmetry difference: "
        f"{max_symmetry_difference:.12e}"
    )

    print(f"Finite values: {finite_values}")
    print(f"Saved graph: {output_path}")

    return statistics


# --------------------------------------------------
# 11. Process both languages
# --------------------------------------------------

def main():

    all_statistics = []

    for language in LANGUAGES:

        statistics = normalize_language_graph(language)

        all_statistics.append(statistics)

    summary_path = (
        GRAPH_DIR / "normalization_summary.json"
    )

    with open(summary_path, "w") as file:
        json.dump(all_statistics, file, indent=4)

    print("\n===================================")
    print("ALL GRAPHS NORMALIZED SUCCESSFULLY")
    print("===================================")


if __name__ == "__main__":
    main()
