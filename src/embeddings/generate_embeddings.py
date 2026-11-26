
import argparse
import gc
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from model_registry import load_model


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "data" / "embeddings"

SPLITS = ["train", "validation", "test"]


def prepare_sentences(df, model_key):
    english = df["english"].fillna("").astype(str).tolist()
    target = df["target"].fillna("").astype(str).tolist()

    # E5 uses different prefixes for queries and passages.
    if model_key == "multilingual_e5":
        english = ["query: " + sentence for sentence in english]
        target = ["passage: " + sentence for sentence in target]

    return english, target


def generate_for_model(model_key, split):
    print("\n" + "=" * 60)
    print(f"MODEL: {model_key}")
    print("=" * 60)

    model = load_model(model_key)

    selected_splits = SPLITS if split == "all" else [split]

    for split_name in selected_splits:

        print(f"\nProcessing {split_name} dataset...")

        input_path = DATA_DIR / f"{split_name}.csv"
        output_path = OUTPUT_DIR / model_key / f"{split_name}.npz"

        output_path.parent.mkdir(parents=True, exist_ok=True)

        df = pd.read_csv(input_path)

        english, target = prepare_sentences(df, model_key)

        print("Dataset rows:", len(df))

        print("Generating English embeddings...")

        english_embeddings = model.encode(
            english,
            batch_size=8,
            normalize_embeddings=True
        )

        print("Generating target-language embeddings...")

        target_embeddings = model.encode(
            target,
            batch_size=8,
            normalize_embeddings=True
        )

        np.savez_compressed(
            output_path,
            pair_ids=df["pair_id"].astype(str).to_numpy(),
            languages=df["language"].astype(str).to_numpy(),
            english=df["english"].astype(str).to_numpy(),
            target=df["target"].astype(str).to_numpy(),
            english_embeddings=english_embeddings,
            target_embeddings=target_embeddings
        )

        print("\nSaved:", output_path)
        print("English embedding shape:", english_embeddings.shape)
        print("Target embedding shape:", target_embeddings.shape)

        del english_embeddings, target_embeddings
        gc.collect()

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    del model
    gc.collect()

    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    print(f"\nCompleted model: {model_key}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        required=True,
        choices=["minilm", "labse", "multilingual_e5", "bge_m3"]
    )

    parser.add_argument(
        "--split",
        default="all",
        choices=["train", "validation", "test", "all"]
    )

    args = parser.parse_args()

    generate_for_model(args.model, args.split)
