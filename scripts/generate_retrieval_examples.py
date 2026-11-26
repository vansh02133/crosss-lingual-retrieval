from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/retrieval_examples"
OUTPUT.mkdir(parents=True, exist_ok=True)

all_records = []
markdown = [
    "# Cross-Lingual Retrieval Demonstration",
    "",
    "Examples generated from the saved LaBSE test-set candidate predictions.",
    "Each query is ranked separately using cosine similarity and SVM scores.",
    "",
]

for lang, language_name in [("hi", "Hindi"), ("pa", "Punjabi")]:
    print(f"\nGenerating {language_name} examples...")

    test = pd.read_csv(ROOT / f"data/processed/{lang}_test.csv")
    scores = pd.read_csv(
        ROOT / f"data/reranking/labse/svm_results/"
        f"test_predictions/{lang}_random_test_scores.csv"
    )

    # Map each pair ID to its English query and target-language document.
    english_map = test.set_index("pair_id")["english"].to_dict()
    target_map = test.set_index("pair_id")["target"].to_dict()

    # Select three queries where the correct document appears in
    # the cosine top five, so the examples demonstrate successful retrieval.
    selected_queries = []

    for query_id, group in scores.groupby("query_pair_id", sort=True):
        top5 = group.sort_values(
            "cosine_similarity", ascending=False
        ).head(5)

        if top5["is_positive"].astype(bool).any():
            selected_queries.append(query_id)

        if len(selected_queries) == 3:
            break

    if not selected_queries:
        print(f"No suitable examples found for {language_name}.")
        continue

    markdown.extend([
        f"## English to {language_name}",
        "",
    ])

    for number, query_id in enumerate(selected_queries, start=1):
        query_text = english_map[query_id]
        group = scores[scores["query_pair_id"] == query_id].copy()

        markdown.extend([
            f"### Example {number}",
            "",
            f"**English query:** {query_text}",
            "",
        ])

        for method, score_column, heading in [
            ("Cosine Similarity", "cosine_similarity", "Cosine ranking"),
            ("SVM Reranking", "svm_score", "SVM reranking"),
        ]:
            ranked = group.sort_values(
                score_column, ascending=False
            ).head(5)

            markdown.extend([
                f"**{heading} — Top 5 retrieved documents**",
                "",
                "| Rank | Retrieved document | Score | Correct pair? |",
                "|---:|---|---:|---|",
            ])

            for rank, (_, row) in enumerate(ranked.iterrows(), start=1):
                target_id = row["target_pair_id"]
                target_text = target_map.get(target_id, "[Text unavailable]")
                is_correct = bool(row["is_positive"])

                markdown.append(
                    f"| {rank} | {str(target_text).replace('|', '/')} "
                    f"| {row[score_column]:.4f} "
                    f"| {'Yes' if is_correct else 'No'} |"
                )

                all_records.append({
                    "language": language_name,
                    "example": number,
                    "query_pair_id": query_id,
                    "english_query": query_text,
                    "ranking_method": method,
                    "rank": rank,
                    "target_pair_id": target_id,
                    "retrieved_document": target_text,
                    "cosine_similarity": row["cosine_similarity"],
                    "svm_score": row["svm_score"],
                    "is_correct_pair": is_correct,
                })

            markdown.append("")

        markdown.append("---")
        markdown.append("")

    print(f"Selected {len(selected_queries)} queries.")

# Save the examples in CSV and Markdown.
if not all_records:
    raise RuntimeError("No retrieval examples were generated.")

pd.DataFrame(all_records).to_csv(
    OUTPUT / "retrieval_examples.csv", index=False
)

(OUTPUT / "retrieval_examples.md").write_text(
    "\n".join(markdown), encoding="utf-8"
)

print("\nRetrieval examples generated successfully.")
print("Files:")
print(OUTPUT / "retrieval_examples.csv")
print(OUTPUT / "retrieval_examples.md")
