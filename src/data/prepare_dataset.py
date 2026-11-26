from pathlib import Path
import json
import re

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUTPUT = ROOT / "data" / "processed"

SEED = 42
SAMPLES_PER_LANGUAGE = 5000

FILES = {
    "hi": "hindi_english.csv",
    "pa": "punjabi_english.csv",
}

ENGLISH_COLUMNS = ["english", "en", "src", "source"]
TARGET_COLUMNS = {
    "hi": ["hindi", "hi", "tgt", "target"],
    "pa": ["punjabi", "pa", "tgt", "target"],
}


def find_column(df, candidates):
    lookup = {
        str(col).strip().lower(): col
        for col in df.columns
    }

    for candidate in candidates:
        if candidate in lookup:
            return lookup[candidate]

    raise ValueError(
        f"Cannot identify column. Found: {list(df.columns)}"
    )


def normalize(text):
    return re.sub(r"\s+", " ", str(text)).strip()


def load_language(language, filename):
    path = RAW / filename

    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    df = pd.read_csv(path, dtype=str)

    english_col = find_column(df, ENGLISH_COLUMNS)
    target_col = find_column(
        df, TARGET_COLUMNS[language]
    )

    df = df[[english_col, target_col]].copy()
    df.columns = ["english", "target"]

    df = df.dropna()

    for col in ["english", "target"]:
        df[col] = df[col].map(normalize)

    # Basic sentence-length filtering
    df = df[
        df["english"].str.len().between(10, 500)
        & df["target"].str.len().between(5, 500)
    ]

    df = df.drop_duplicates(
        subset=["english", "target"]
    )

    # Keep one translation per English query.
    # This gives each query one gold answer.
    df = df.drop_duplicates(subset=["english"])

    if len(df) < SAMPLES_PER_LANGUAGE:
        raise ValueError(
            f"{language}: only {len(df)} valid pairs. "
            f"Need {SAMPLES_PER_LANGUAGE}."
        )

    df = df.sample(
        n=SAMPLES_PER_LANGUAGE,
        random_state=SEED
    ).reset_index(drop=True)

    df["language"] = language
    df["pair_id"] = [
        f"{language}_{i:05d}"
        for i in range(len(df))
    ]

    return df[
        ["pair_id", "language", "english", "target"]
    ]


def split_language(df):
    train, remaining = train_test_split(
        df, test_size=0.30, random_state=SEED
    )

    validation, test = train_test_split(
        remaining, test_size=0.50, random_state=SEED
    )

    return (
        train.reset_index(drop=True),
        validation.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    combined = {
        "train": [],
        "validation": [],
        "test": [],
    }

    summary = {}

    for language, filename in FILES.items():
        print(f"\nPreparing {language}...")

        df = load_language(language, filename)

        train, validation, test = split_language(df)

        splits = {
            "train": train,
            "validation": validation,
            "test": test,
        }

        for split_name, split_df in splits.items():
            output_path = OUTPUT / f"{language}_{split_name}.csv"

            split_df.to_csv(output_path, index=False)
            combined[split_name].append(split_df)

        summary[language] = {
            "total": len(df),
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
        }

        print(summary[language])

    for split_name, frames in combined.items():
        merged = pd.concat(
            frames, ignore_index=True
        )

        merged.to_csv(
            OUTPUT / f"{split_name}.csv",
            index=False
        )

    with open(OUTPUT / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\nDataset preparation completed!")


if __name__ == "__main__":
    main()
