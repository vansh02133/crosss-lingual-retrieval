# Bipartite Graph Kernel Machines with Locality-Sensitive Hashing for Cross-Lingual Retrieval

## 1. Project Overview

This project investigates a graph-based approach to cross-lingual information retrieval. Given a query in English, the system retrieves its corresponding document from a collection of Hindi or Punjabi text.

The proposed approach combines multilingual Transformer embeddings, Locality-Sensitive Hashing (LSH), a weighted bipartite graph, a Neumann graph kernel, Nyström approximation, and Support Vector Machine (SVM) reranking.

The project also compares multiple multilingual embedding models and evaluates whether graph-kernel-based features improve retrieval performance over cosine-similarity ranking.

## 2. Objectives

- Develop a cross-lingual retrieval system for English-to-Hindi and English-to-Punjabi retrieval.
- Compare four pretrained multilingual Transformer embedding models.
- Use LSH to generate a smaller candidate set for each query.
- Construct a weighted bipartite graph representing relationships between English queries and target-language documents.
- Apply a Neumann graph kernel to capture graph relationships.
- Use Nyström approximation to obtain lower-dimensional graph-kernel features.
- Train Linear SVM rerankers using graph-based pair features.
- Evaluate retrieval accuracy, candidate reduction, and reranking performance.

## 3. System Architecture

The overall pipeline consists of the following stages:

1. **Dataset preparation:** Obtain parallel English-Hindi and English-Punjabi sentence pairs from Samanantar.
2. **Embedding generation:** Encode English and target-language sentences using pretrained multilingual Transformer models.
3. **Exact retrieval baseline:** Rank target documents using cosine similarity.
4. **LSH candidate generation:** Use random-hyperplane hashing (SimHash) to retrieve candidate documents.
5. **Bipartite graph construction:** Represent English and target-language sentences as two node partitions connected by weighted semantic edges.
6. **Graph normalization:** Apply symmetric degree normalization to the adjacency matrix.
7. **Graph kernel computation:** Approximate the Neumann graph kernel using an iterative series.
8. **Nyström approximation:** Construct lower-dimensional node representations from selected landmarks.
9. **SVM reranking:** Train Linear SVM classifiers using pairwise graph-kernel features.
10. **Evaluation:** Compare cosine ranking and SVM reranking using standard retrieval metrics.

## 4. Dataset

The project uses the [Samanantar dataset](https://github.com/AI4Bharat/IndicTrans2), released by AI4Bharat.

The current experimental sample contains 10,000 parallel sentence pairs:

| Language pair | Sentence pairs |
|---|---:|
| English-Hindi | 5,000 |
| English-Punjabi | 5,000 |
| **Total** | **10,000** |

The samples were obtained by scanning the first Parquet shard for each language, removing duplicate English queries and invalid records, and selecting 5,000 unique pairs per language.

The data is divided independently for each language:

| Split | Pairs per language |
|---|---:|
| Training | 3,500 |
| Validation | 750 |
| Test | 750 |

The split ratio is 70:15:15.

**Dataset limitation:** The current experiments use samples from the first shard of each language, not the complete Samanantar corpus.

## 5. Multilingual Embedding Models

Four pretrained Transformer-based embedding models are evaluated:

| Model | Hugging Face model |
|---|---|
| MiniLM | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| LaBSE | `sentence-transformers/LaBSE` |
| Multilingual E5 | `intfloat/multilingual-e5-base` |
| BGE-M3 | `BAAI/bge-m3` |

The models generate dense vector representations of English and target-language sentences. Embeddings are normalized before cosine-similarity retrieval.

For multilingual E5, the appropriate query and passage prefixes are used.

## 6. Methodology

### 6.1 Exact Cosine Similarity Retrieval

Normalized embeddings are compared using their dot product, which is equivalent to cosine similarity.

This provides the initial retrieval baseline against which LSH and graph-based reranking are evaluated.

### 6.2 Locality-Sensitive Hashing

Random-hyperplane LSH is used to generate candidate documents.

The method creates binary hash signatures from embedding vectors. Documents that share hash buckets with a query become retrieval candidates.

Multiple hash tables are used to improve candidate recall.

The selected configurations include:

- 16 hash tables with 8 bits per table.
- 24 hash tables with 8 bits per table.

The 24-table configuration is used for the graph construction and downstream reranking experiments.

### 6.3 Bipartite Graph Construction

A separate graph is constructed for Hindi and Punjabi using training embeddings.

The graph contains two node partitions:

- English query nodes.
- Target-language document nodes.

Edges connect candidate query-document pairs, with cosine similarity used as the edge weight.

The adjacency matrix is represented as:

\[
A =
\begin{bmatrix}
0 & B \\
B^T & 0
\end{bmatrix}
\]

where \(B\) represents the weighted connections between English and target-language nodes.

### 6.4 Graph Normalization

The adjacency matrix is symmetrically normalized:

\[
S = D^{-1/2}AD^{-1/2}
\]

where \(D\) is the diagonal weighted-degree matrix.

This normalization reduces the influence of nodes with very high weighted degrees.

### 6.5 Neumann Graph Kernel

The graph kernel is defined as:

\[
K = (I-\alpha S)^{-1}
\]

It is approximated through the Neumann series:

\[
K \approx I+\alpha S+\alpha^2S^2+\cdots
\]

The implementation uses:

- \(\alpha = 0.8\)
- Maximum iterations: 100
- Convergence tolerance: \(10^{-6}\)

The kernel-vector operation is computed iteratively instead of constructing the full dense kernel matrix.

### 6.6 Nyström Approximation

Nyström approximation is used to obtain a lower-dimensional representation of the graph kernel.

A set of 32 landmark nodes is selected, consisting of 16 English nodes and 16 target-language nodes.

The approximation uses:

\[
Z = CW^{-1/2}
\]

where:

- \(C\) contains kernel relationships between all graph nodes and selected landmarks.
- \(W\) contains kernel relationships among the landmarks.
- \(Z\) is the resulting approximate feature representation.

The resulting node representations have 32 dimensions.

Validation and test node features are extended into the training feature space using an inductive one-hop approximation.

### 6.7 Linear SVM Reranking

Training examples consist of query-document pairs labelled as relevant or irrelevant.

Two negative-sampling strategies are compared:

- **Random negatives:** Randomly selected incorrect candidate documents.
- **Hard-mixed negatives:** One high-cosine incorrect candidate and two random incorrect candidates per positive example.

For a query feature vector \(q\) and document feature vector \(d\), pairwise features are constructed using their tensor product:

\[
x = \operatorname{flatten}(q \otimes d)
\]

A cosine-similarity feature is appended, giving 1,025 features per pair.

A Linear SVM is trained to classify candidate pairs. During retrieval, its decision scores are used to rerank the candidate documents.

**Implementation note:** This is a Linear SVM using explicit approximate graph-kernel pair features. It does not compute a full pairwise graph-kernel matrix or use an RBF SVM.

## 7. Evaluation Metrics

The system is evaluated using:

- **Recall@1:** Percentage of queries with the correct document ranked first.
- **Recall@5:** Percentage of queries with the correct document among the top five.
- **Recall@10:** Percentage of queries with the correct document among the top ten.
- **Mean Reciprocal Rank (MRR):** Measures the reciprocal rank of the correct document.
- **nDCG@10:** Measures ranking quality within the top ten.
- **Candidate Recall:** Percentage of queries whose correct document is present in the LSH candidate set.
- **Candidate Reduction:** Reduction in the number of documents considered compared with exact retrieval.

## 8. Experimental Results

### 8.1 Exact Retrieval Baseline — Validation Set

The following results compare the four embedding models using exact cosine-similarity retrieval.

| Model | Language | Recall@1 | Recall@5 | MRR |
|---|---|---:|---:|---:|
| MiniLM | Hindi | 88.40% | 94.00% | 0.9084 |
| MiniLM | Punjabi | 26.53% | 40.00% | 0.3358 |
| LaBSE | Hindi | 96.40% | 97.73% | 0.9699 |
| LaBSE | Punjabi | 93.87% | 95.60% | 0.9468 |
| E5 | Hindi | 95.07% | 97.20% | 0.9603 |
| E5 | Punjabi | 91.60% | 95.20% | 0.9339 |
| BGE-M3 | Hindi | 95.33% | 96.53% | 0.9608 |
| BGE-M3 | Punjabi | 90.80% | 95.33% | 0.9289 |

LaBSE achieved the strongest overall baseline performance across the two languages and was selected for the graph-based experiments.

MiniLM showed substantially weaker performance for Punjabi and should be investigated further.

### 8.2 LSH Candidate Generation

Selected LaBSE validation results:

| Language | Tables | Bits | Candidate Recall | Candidate Reduction |
|---|---:|---:|---:|---:|
| Hindi | 16 | 8 | 92.13% | 82.38% |
| Hindi | 24 | 8 | 95.33% | 75.54% |
| Punjabi | 16 | 8 | 89.60% | 83.74% |
| Punjabi | 24 | 8 | 92.80% | 77.57% |

The 24-table configuration provides higher candidate recall, while the 16-table configuration provides greater candidate reduction.

### 8.3 Final LaBSE Test Evaluation

The following results compare cosine ranking with the two SVM reranking strategies.

| Language | Ranking method | Recall@1 | Recall@5 | MRR |
|---|---|---:|---:|---:|
| Hindi | Cosine | 94.13% | 94.27% | 0.9420 |
| Hindi | Random SVM | 94.13% | 94.27% | 0.9422 |
| Hindi | Hard-mixed SVM | 94.13% | 94.27% | 0.9419 |
| Punjabi | Cosine | 90.80% | 91.73% | 0.9126 |
| Punjabi | Random SVM | 90.53% | 91.73% | 0.9110 |
| Punjabi | Hard-mixed SVM | 90.40% | 91.73% | 0.9106 |

LSH candidate recall on the test set:

| Language | Correct documents retrieved as candidates | Candidate Recall |
|---|---:|---:|
| Hindi | 708 / 750 | 94.40% |
| Punjabi | 691 / 750 | 92.13% |

The SVM reranking stage did not produce a consistent improvement over cosine-similarity ranking. The results indicate that the current graph-kernel features and reranking configuration do not yet demonstrate a reliable retrieval advantage.

### 8.4 Statistical Analysis

Paired bootstrap confidence intervals and exact McNemar tests were used to compare cosine ranking with SVM reranking.

The analysis did not establish a statistically significant Recall@1 improvement for the SVM rerankers.

The results therefore support a cautious conclusion: graph-based reranking is a tested approach, but its effectiveness remains to be improved and validated.

## 9. Project Structure

```text
cross_lingual_retrieval_v2/
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── embeddings/
│   ├── graphs/
│   └── reranking/
│
├── src/
│   ├── data/
│   ├── embeddings/
│   ├── retrieval/
│   ├── lsh/
│   ├── graph/
│   ├── reranking/
│   └── experiments/
│
├── models/
├── results/
├── notebooks/
│
├── requirements.txt
├── README.md
└── .gitignore
```

Generated datasets, embeddings, graphs, reranking artifacts, trained models, and experiment outputs are excluded from Git through `.gitignore`.

## 10. Installation

Clone the repository:

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd cross_lingual_retrieval_v2
```

Create and activate a virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 11. Running the Pipeline

Run commands from the project root with the virtual environment activated.

### Dataset preparation

```bash
python -m src.data.download_samanantar
python -m src.data.prepare_dataset
```

### Embedding generation

```bash
python -m src.embeddings.generate_embeddings
```

### Exact retrieval baseline

```bash
python -m src.experiments.run_exact_baseline
```

### LSH experiments

```bash
python -m src.experiments.run_lsh_experiment
```

### Graph construction and processing

```bash
python -m src.graph.build_bipartite_graph
python -m src.graph.analyze_graphs
python -m src.graph.normalize_graph
python -m src.graph.neumann_kernel
python -m src.graph.nystrom_features
python -m src.graph.extend_nystrom_features
```

### Training pair preparation and feature generation

```bash
python -m src.reranking.prepare_pair_dataset
python -m src.reranking.prepare_hard_negative_dataset
python -m src.reranking.build_training_pair_features
```

### SVM training and evaluation

```bash
python -m src.experiments.train_svm_rerankers
python -m src.experiments.generate_evaluation_candidates
python -m src.experiments.evaluate_svm_test
python -m src.experiments.analyze_test_significance
```

Some stages depend on artifacts produced by earlier stages. Run the pipeline in the order shown.

## 12. Limitations and Future Work

Current limitations include:

- Experiments use a 10,000-pair sample from the first Parquet shard of each language rather than the complete dataset.
- The graph is relatively dense, even after LSH candidate generation.
- Nyström approximation currently uses only 32 landmarks.
- The validation and test node features use an inductive one-hop extension approximation.
- SVM reranking has not demonstrated consistent improvements over cosine ranking.
- MiniLM performance on Punjabi is substantially weaker than the other evaluated models.
- Further experiments are needed to assess scalability on larger retrieval collections.

Future work can investigate:

- Larger and more representative multilingual datasets.
- Improved LSH configurations and candidate-generation strategies.
- Landmark selection strategies and larger Nyström feature dimensions.
- Alternative graph kernels and pairwise learning methods.
- Better hard-negative mining and reranking architectures.
- Runtime and memory comparisons at larger corpus sizes.
- Additional language pairs and more comprehensive relevance annotations.

## 13. Technologies Used

- Python 3.11
- PyTorch
- Hugging Face Transformers
- Sentence Transformers
- NumPy
- Pandas
- SciPy
- Scikit-learn
- PyArrow
- Hugging Face Datasets and Hub

## 14. Research Note

This repository contains an experimental implementation of a cross-lingual retrieval pipeline combining multilingual embeddings, LSH, bipartite graph representations, approximate graph-kernel features, and Linear SVM reranking.

The reported results reflect the current implementation and experimental setup. Improvements over baseline methods are not assumed and should be established through further controlled experiments.

