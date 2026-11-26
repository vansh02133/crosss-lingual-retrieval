
import json
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz


# --------------------------------------------------
# 1. Project paths and parameters
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

GRAPH_DIR = PROJECT_ROOT / "data" / "graphs" / "labse"

LANGUAGES = ["hi", "pa"]

ALPHA = 0.8
MAX_TERMS = 100
TOLERANCE = 1e-6
RANDOM_STATE = 42

NUMBER_OF_TEST_VECTORS = 5


# --------------------------------------------------
# 2. Neumann Graph Kernel operation
# --------------------------------------------------

def apply_neumann_kernel(
    S,
    x,
    alpha=ALPHA,
    max_terms=MAX_TERMS,
    tolerance=TOLERANCE
):
    """
    Apply the truncated Neumann graph kernel to a vector.

    K = I + alpha*S + alpha^2*S^2 + ...

    Instead of constructing K, calculate K @ x iteratively.
    """

    if not 0 < alpha < 1:
        raise ValueError("Alpha must be between 0 and 1.")

    if max_terms < 1:
        raise ValueError("max_terms must be at least 1.")

    x = np.asarray(x, dtype=np.float64)

    if x.ndim != 1:
        raise ValueError("Input must be a one-dimensional vector.")

    if x.shape[0] != S.shape[0]:
        raise ValueError("Input vector dimension does not match graph.")

    if not np.all(np.isfinite(x)):
        raise ValueError("Input vector contains invalid values.")

    # First term: I @ x = x
    result = x.copy()

    # Current term initially equals x
    term = x.copy()

    initial_norm = np.linalg.norm(result)

    if initial_norm == 0:
        return result, 0, 0.0

    relative_term = float("inf")
    terms_used = 0

    # --------------------------------------------------
    # Iteratively calculate:
    # alpha*S*x
    # alpha^2*S^2*x
    # alpha^3*S^3*x
    # ...
    # --------------------------------------------------

    for iteration in range(1, max_terms + 1):

        term = alpha * (S @ term)

        result += term

        terms_used = iteration

        relative_term = (
            np.linalg.norm(term) /
            max(np.linalg.norm(result), 1e-15)
        )

        # Stop when the latest contribution is sufficiently small
        if relative_term < tolerance:
            break

    if not np.all(np.isfinite(result)):
        raise ValueError("Kernel output contains invalid values.")

    return result, terms_used, relative_term


# --------------------------------------------------
# 3. Test the kernel on one language graph
# --------------------------------------------------

def test_language_kernel(language):

    print(f"\n{'=' * 45}")
    print(f"LANGUAGE: {language.upper()}")
    print(f"{'=' * 45}")

    graph_path = (
        GRAPH_DIR / f"{language}_train_normalized.npz"
    )

    print("Loading normalized graph...")

    S = load_npz(graph_path).tocsr()

    print(f"Graph dimensions: {S.shape}")
    print(f"Nonzero entries: {S.nnz}")

    # --------------------------------------------------
    # Verify graph properties
    # --------------------------------------------------

    symmetry_difference = S - S.T

    max_symmetry_error = (
        np.max(np.abs(symmetry_difference.data))
        if symmetry_difference.nnz > 0
        else 0.0
    )

    if max_symmetry_error > 1e-10:
        raise ValueError("Input graph is not symmetric.")

    if not np.all(np.isfinite(S.data)):
        raise ValueError("Graph contains invalid values.")

    print(f"Symmetry difference: {max_symmetry_error:.12e}")

    # --------------------------------------------------
    # Test with deterministic random vectors
    # --------------------------------------------------

    rng = np.random.default_rng(RANDOM_STATE)

    results = []

    print("\nRunning Neumann kernel tests...")

    for test_index in range(NUMBER_OF_TEST_VECTORS):

        x = rng.normal(size=S.shape[0])

        output, terms_used, final_relative_term = (
            apply_neumann_kernel(
                S,
                x,
                alpha=ALPHA,
                max_terms=MAX_TERMS,
                tolerance=TOLERANCE
            )
        )

        output_norm = float(np.linalg.norm(output))

        result = {
            "test_vector": test_index + 1,
            "terms_used": terms_used,
            "final_relative_term": float(final_relative_term),
            "output_norm": output_norm,
            "finite_output": bool(
                np.all(np.isfinite(output))
            )
        }

        results.append(result)

        print(
            f"Test {test_index + 1}: "
            f"Terms = {terms_used}, "
            f"Final relative term = {final_relative_term:.8e}, "
            f"Output norm = {output_norm:.6f}"
        )

    # --------------------------------------------------
    # Save test statistics
    # --------------------------------------------------

    statistics = {
        "language": language,
        "kernel": "Neumann Graph Kernel",
        "formula": "K = (I - alpha*S)^(-1)",
        "implementation": "Iterative matrix-vector operation",
        "alpha": ALPHA,
        "maximum_terms": MAX_TERMS,
        "tolerance": TOLERANCE,
        "number_of_test_vectors": NUMBER_OF_TEST_VECTORS,
        "graph_shape": list(S.shape),
        "graph_nonzero_entries": int(S.nnz),
        "maximum_symmetry_difference": float(
            max_symmetry_error
        ),
        "tests": results,
        "all_outputs_finite": all(
            item["finite_output"] for item in results
        )
    }

    output_path = (
        GRAPH_DIR / f"{language}_neumann_kernel_stats.json"
    )

    with open(output_path, "w") as file:
        json.dump(statistics, file, indent=4)

    print("\nKernel test completed.")
    print(f"All outputs finite: {statistics['all_outputs_finite']}")
    print(f"Saved statistics: {output_path}")

    return statistics


# --------------------------------------------------
# 4. Run for both languages
# --------------------------------------------------

def main():

    all_statistics = []

    for language in LANGUAGES:

        statistics = test_language_kernel(language)

        all_statistics.append(statistics)

    summary_path = (
        GRAPH_DIR / "neumann_kernel_summary.json"
    )

    with open(summary_path, "w") as file:
        json.dump(all_statistics, file, indent=4)

    print("\n===================================")
    print("NEUMANN KERNEL TESTS COMPLETED")
    print("===================================")


if __name__ == "__main__":
    main()
