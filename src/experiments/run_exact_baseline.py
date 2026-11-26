
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from retrieval.exact_search import evaluate_retrieval


EMBEDDING_DIR = PROJECT_ROOT / "data" / "embeddings"
RESULTS_DIR = PROJECT_ROOT / "results"

MODELS = [
    "minilm",
    "labse",
    "multilingual_e5",
    "bge_m3"
]

LANGUAGES = ["hi", "pa"]


def run_experiment(model, split):

    print(f"\nMODEL: {model.upper()} | SPLIT: {split.upper()}")

    path = EMBEDDING_DIR / model / f"{split}.npz"

    with np.load(path, allow_pickle=True) as data:
        english = data["english_embeddings"]
        target = data["target_embeddings"]
        languages = data["languages"].astype(str)
        pair_ids = data["pair_ids"].astype(str)

    results = []

    for language in LANGUAGES:

        indices = np.where(languages == language)[0]

        queries = english[indices]
        candidates = target[indices]
        ids = pair_ids[indices]

        # Check that each query is aligned with its
        # corresponding target translation.
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate pair IDs found.")

        print(f"\nLanguage: {language}")
        print("Number of queries:", len(queries))

        start = time.perf_counter()

        metrics = evaluate_retrieval(
            queries,
            candidates
        )

        elapsed = time.perf_counter() - start

        metrics = {
            key: float(value)
            for key, value in metrics.items()
        }

        metrics["model"] = model
        metrics["language"] = language
        metrics["split"] = split
        metrics["total_time_seconds"] = elapsed
        metrics["average_time_per_query_ms"] = (
            elapsed / len(queries) * 1000
        )

        results.append(metrics)

        for key, value in metrics.items():
            if isinstance(value, float):
                print(f"{key}: {value:.4f}")

    return results


if __name__ == "__main__":

    split = "validation"

    all_results = []

    for model in MODELS:
        all_results.extend(
            run_experiment(model, split)
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    results_df = pd.DataFrame(all_results)

    output_path = RESULTS_DIR / "exact_baseline_validation.csv"

    results_df.to_csv(output_path, index=False)

    print("\nFINAL COMPARISON")
    print(
        results_df[
            ["model", "language", "recall@1",
             "recall@5", "recall@10", "mrr", "ndcg@10"]
        ].to_string(index=False)
    )

    print("\nResults saved:", output_path)
