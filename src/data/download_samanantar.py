
from pathlib import Path
import random
import re
import pandas as pd
import pyarrow.parquet as pq

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"

REPO_ID = "ai4bharat/samanantar"
SAMPLES_PER_LANGUAGE = 5000
BATCH_SIZE = 10000
SEED = 42

LANGUAGES = {
    "hi": {
        "shard": "hi/train-00000-of-00008.parquet",
        "output": "hindi_english.csv",
        "target_column": "hindi",
        "random_seed": SEED,
    },
    "pa": {
        "shard": "pa/train-00000-of-00002.parquet",
        "output": "punjabi_english.csv",
        "target_column": "punjabi",
        "random_seed": SEED + 1,
    },
}


def clean_text(text):
    if not isinstance(text, str):
        return ""

    return re.sub(r"\s+", " ", text).strip()


def extract_sample(language, config):

    print(f"\nProcessing {language.upper()} dataset...")

    # Download or reuse the cached first shard
    parquet_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=config["shard"],
        repo_type="dataset"
    )

    parquet_file = pq.ParquetFile(parquet_path)

    print("Total available rows:", parquet_file.metadata.num_rows)

    rng = random.Random(config["random_seed"])

    reservoir = []
    seen_english = set()

    valid_count = 0
    duplicate_count = 0
    invalid_count = 0

    # Stream the Parquet file in batches
    for batch_number, batch in enumerate(
        parquet_file.iter_batches(
            batch_size=BATCH_SIZE,
            columns=["src", "tgt"]
        ),
        start=1
    ):

        records = batch.to_pylist()

        for record in records:

            english = clean_text(record["src"])
            target = clean_text(record["tgt"])

            # Remove empty or excessively long sentences
            if not (
                10 <= len(english) <= 500
                and 5 <= len(target) <= 500
            ):
                invalid_count += 1
                continue

            # Ensure one gold translation per English query
            if english in seen_english:
                duplicate_count += 1
                continue

            seen_english.add(english)
            valid_count += 1

            pair = {
                "english": english,
                config["target_column"]: target
            }

            # Reservoir sampling:
            # Select a uniform random sample from
            # all valid unique pairs in this shard.
            if len(reservoir) < SAMPLES_PER_LANGUAGE:
                reservoir.append(pair)

            else:
                position = rng.randrange(valid_count)

                if position < SAMPLES_PER_LANGUAGE:
                    reservoir[position] = pair

        if batch_number % 10 == 0:
            print(
                f"Processed {batch_number * BATCH_SIZE:,} rows | "
                f"Valid unique pairs: {valid_count:,}"
            )

    if len(reservoir) != SAMPLES_PER_LANGUAGE:
        raise ValueError(
            f"Only {len(reservoir)} valid pairs found "
            f"for {language}. Need {SAMPLES_PER_LANGUAGE}."
        )

    df = pd.DataFrame(reservoir)

    df.insert(
        0,
        "pair_id",
        [
            f"{language}_{i:05d}"
            for i in range(len(df))
        ]
    )

    df.insert(1, "language", language)

    output_path = RAW_DIR / config["output"]
    temporary_path = output_path.with_suffix(".tmp.csv")

    df.to_csv(temporary_path, index=False)
    temporary_path.replace(output_path)

    print(f"\n{language.upper()} extraction completed")
    print("Valid unique pairs:", valid_count)
    print("Duplicates skipped:", duplicate_count)
    print("Invalid rows skipped:", invalid_count)
    print("Saved:", output_path)
    print("Final sample size:", len(df))


def main():

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    for language, config in LANGUAGES.items():
        extract_sample(language, config)

    print("\n" + "=" * 45)
    print("SAMANANTAR EXTRACTION COMPLETED")
    print("=" * 45)
    print("Hindi-English: 5000 pairs")
    print("Punjabi-English: 5000 pairs")
    print("Total: 10000 pairs")


if __name__ == "__main__":
    main()
