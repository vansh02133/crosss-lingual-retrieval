
import numpy as np


def evaluate_retrieval(query_embeddings, candidate_embeddings):

    # Both embedding matrices are already normalized.
    # Therefore, dot product gives cosine similarity.
    similarity = query_embeddings @ candidate_embeddings.T

    # Sort candidates by decreasing similarity.
    rankings = np.argsort(-similarity, axis=1)

    number_of_queries = len(query_embeddings)

    recall = {1: [], 5: [], 10: []}
    reciprocal_ranks = []
    ndcg_scores = []

    for i in range(number_of_queries):

        # The correct candidate has the same row index.
        correct_rank = np.where(rankings[i] == i)[0][0] + 1

        for k in [1, 5, 10]:
            recall[k].append(int(correct_rank <= k))

        reciprocal_ranks.append(1.0 / correct_rank)

        if correct_rank <= 10:
            ndcg_scores.append(
                1.0 / np.log2(correct_rank + 1)
            )
        else:
            ndcg_scores.append(0.0)

    return {
        "recall@1": np.mean(recall[1]),
        "recall@5": np.mean(recall[5]),
        "recall@10": np.mean(recall[10]),
        "mrr": np.mean(reciprocal_ranks),
        "ndcg@10": np.mean(ndcg_scores)
    }
