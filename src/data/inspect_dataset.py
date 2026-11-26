from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq

for language, shard_count in [("hi", 8), ("pa", 2)]:

    filename = (
        f"{language}/train-00000-of-{shard_count:05d}.parquet"
    )

    print(f"\nDownloading inspection shard: {filename}")

    path = hf_hub_download(
        repo_id="ai4bharat/samanantar",
        filename=filename,
        repo_type="dataset"
    )

    parquet_file = pq.ParquetFile(path)

    print(f"\nLANGUAGE: {language}")
    print("Columns:", parquet_file.schema.names)
    print("Total rows:", parquet_file.metadata.num_rows)

    # Read only a small batch to avoid using excessive RAM
    batch = next(
        parquet_file.iter_batches(batch_size=3)
    )

    print("Sample records:")
    for record in batch.to_pylist():
        print(record)

print("\nDataset inspection completed!")
