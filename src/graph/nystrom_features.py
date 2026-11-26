
import json
import time
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz


# --------------------------------------------------
# 1. Paths and configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

GRAPH_DIR = PROJECT_ROOT / "data" / "graphs" / "labse"

EMBEDDING_DIR = PROJECT_ROOT / "data" / "embeddings" / "labse"

OUTPUT_DIR = GRAPH_DIR / "nystrom"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LANGUAGES = ["hi", "pa"]

ALPHA = 0.8

MAX_ITERATIONS = 100

TOLERANCE = 1e-6

LANDMARKS_PER_SIDE = 16

RANDOM_SEED = 42


# --------------------------------------------------
# 2. Compute Neumann kernel columns
# --------------------------------------------------

def compute_kernel_columns(S, landmark_indices):

    number_of_nodes = S.shape[0]

    number_of_landmarks = len(landmark_indices)

    # Each column starts with one landmark's identity vector.
    term = np.zeros(
        (number_of_nodes, number_of_landmarks),
        dtype=np.float64
    )

    term[landmark_indices, np.arange(number_of_landmarks)] = 1.0

    # K[:, L] = I[:, L] + alpha*S*I[:, L] + ...
    result = term.copy()

    print("\nComputing Neumann kernel columns...")

    for iteration in range(1, MAX_ITERATIONS + 1):

        term = ALPHA * (S @ term)

        result += term

        relative_term = (
            np.linalg.norm(term)
            / max(np.linalg.norm(result), 1e-12)
        )

        print(
            f"Iteration {iteration:03d} | "
            f"Relative term: {relative_term:.8e}"
        )

        if relative_term < TOLERANCE:
            break

    print(f"\nIterations completed: {iteration}")

    return result, iteration, relative_term


# --------------------------------------------------
# 3. Build Nyström features for one language
# --------------------------------------------------

def build_language_features(language):

    print("\n" + "=" * 50)
    print(f"LANGUAGE: {language.upper()}")
    print("=" * 50)

    start_time = time.time()

    # Load original and normalized training graphs.
    original_path = GRAPH_DIR / f"{language}_train_graph.npz"

    normalized_path = (
        GRAPH_DIR / f"{language}_train_normalized.npz"
    )

    A = load_npz(original_path).tocsr()

    S = load_npz(normalized_path).tocsr()

    # Load training embedding metadata.
    embedding_path = EMBEDDING_DIR / "train.npz"

    with np.load(embedding_path, allow_pickle=True) as data:

        mask = data["languages"] == language

        pair_ids = data["pair_ids"][mask].astype(str)

        number_of_pairs = len(pair_ids)

    number_of_nodes = 2 * number_of_pairs

    if A.shape != (number_of_nodes, number_of_nodes):
        raise ValueError("Original graph dimensions do not match.")

    if S.shape != A.shape:
        raise ValueError("Normalized graph dimensions do not match.")

    print(f"Graph dimensions: {S.shape}")
    print(f"Graph nonzero entries: {S.nnz}")

    # --------------------------------------------------
    # Select landmarks from both graph partitions.
    # --------------------------------------------------

    rng = np.random.default_rng(RANDOM_SEED)

    english_landmarks = rng.choice(
        number_of_pairs,
        size=LANDMARKS_PER_SIDE,
        replace=False
    )

    target_landmarks = rng.choice(
        number_of_pairs,
        size=LANDMARKS_PER_SIDE,
        replace=False
    ) + number_of_pairs

    landmark_indices = np.concatenate(
        [english_landmarks, target_landmarks]
    )

    print(f"English landmarks: {len(english_landmarks)}")
    print(f"Target landmarks: {len(target_landmarks)}")
    print(f"Total landmarks: {len(landmark_indices)}")

    # --------------------------------------------------
    # Compute K[:, L] using the Neumann series.
    # --------------------------------------------------

    C, iterations, final_relative_term = (
        compute_kernel_columns(S, landmark_indices)
    )

    # --------------------------------------------------
    # Construct W = K[L, L].
    # --------------------------------------------------

    W = C[landmark_indices, :]

    # Remove tiny numerical asymmetry.
    W = (W + W.T) / 2.0

    eigenvalues, eigenvectors = np.linalg.eigh(W)

    print("\nLandmark kernel eigenvalues:")
    print(f"Minimum: {eigenvalues.min():.10f}")
    print(f"Maximum: {eigenvalues.max():.10f}")

    # Retain numerically meaningful positive eigenvalues.
    threshold = max(eigenvalues.max() * 1e-10, 1e-12)

    keep = eigenvalues > threshold

    if not np.any(keep):
        raise ValueError("No positive eigenvalues were retained.")

    retained_eigenvalues = eigenvalues[keep]

    retained_eigenvectors = eigenvectors[:, keep]

    # W^(-1/2) factor.
    transform = (
        retained_eigenvectors
        / np.sqrt(retained_eigenvalues)[None, :]
    )

    # Final fixed-dimensional node representations.
    node_features = C @ transform

    if not np.isfinite(node_features).all():
        raise ValueError("Non-finite values found in features.")

    # Weighted training degrees are needed for inductive
    # extension of validation and test nodes.
    training_degrees = np.asarray(
        A.sum(axis=1)
    ).ravel()

    if np.any(training_degrees <= 0):
        raise ValueError("Training graph contains zero-degree nodes.")

    # --------------------------------------------------
    # Save features and metadata.
    # --------------------------------------------------

    output_path = (
        OUTPUT_DIR / f"{language}_train_nystrom.npz"
    )

    np.savez_compressed(
        output_path,
        node_features=node_features.astype(np.float32),
        pair_ids=pair_ids,
        landmark_indices=landmark_indices,
        landmark_pair_ids=pair_ids[
            landmark_indices[landmark_indices < number_of_pairs]
        ].astype(str),
        training_degrees=training_degrees.astype(np.float32),
        number_of_pairs=number_of_pairs,
        number_of_nodes=number_of_nodes,
        number_of_landmarks=len(landmark_indices),
        alpha=ALPHA
    )

    statistics = {
        "language": language,
        "graph_shape": list(S.shape),
        "landmarks_per_side": LANDMARKS_PER_SIDE,
        "total_landmarks": len(landmark_indices),
        "feature_dimensions": int(node_features.shape[1]),
        "iterations": iterations,
        "final_relative_term": float(final_relative_term),
        "minimum_eigenvalue": float(eigenvalues.min()),
        "retained_eigenvalues": int(keep.sum()),
        "finite_features": bool(np.isfinite(node_features).all()),
        "elapsed_seconds": time.time() - start_time,
        "output_path": str(output_path)
    }

    stats_path = (
        OUTPUT_DIR / f"{language}_nystrom_stats.json"
    )

    with open(stats_path, "w") as file:
        json.dump(statistics, file, indent=4)

    print("\nNyström feature generation completed.")
    print(f"Feature shape: {node_features.shape}")
    print(f"Feature dimensions: {node_features.shape[1]}")
    print(f"Finite values: {np.isfinite(node_features).all()}")
    print(f"Elapsed time: {time.time() - start_time:.2f} seconds")
    print(f"Saved: {output_path}")

    return statistics


# --------------------------------------------------
# 4. Run both languages
# --------------------------------------------------

def main():

    all_statistics = []

    for language in LANGUAGES:

        statistics = build_language_features(language)

        all_statistics.append(statistics)

    summary_path = OUTPUT_DIR / "nystrom_summary.json"

    with open(summary_path, "w") as file:
        json.dump(all_statistics, file, indent=4)

    print("\n" + "=" * 50)
    print("ALL NYSTROM FEATURES GENERATED")
    print("=" * 50)


if __name__ == "__main__":
    main()
