# text-cluster

> Cluster text documents using TF-IDF vectorization and K-means -- zero ML dependencies.

![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

## Features

- **TF-IDF vectorization** -- converts raw text into numerical feature vectors from scratch
- **K-means clustering** -- groups documents into `k` clusters with iterative centroid refinement
- **Top-term extraction** -- identifies the most representative terms per cluster
- **Configurable cluster count** -- set `k` manually or auto-select (defaults to min(3, n))
- **Minimum document frequency** -- filter rare terms with `min_df`
- **Zero dependencies** -- pure Python implementation using only `math`, `re`, `collections`, and `csv`

## Installation

```bash
# Clone the repository
git clone https://github.com/SlavHayrapetyan/text-cluster.git
cd text-cluster

# Install in editable mode
pip install -e .
```

## Usage

```bash
# Cluster a text file (one document per line), default k
python -m src.processor documents.txt

# Specify number of clusters
python -m src.processor documents.txt 5
```

### CLI Arguments

| Argument | Required | Description |
|---|---|---|
| `input.txt` | Yes | Path to a text file with one document per line |
| `k` | No | Number of clusters (default: `min(3, number of documents)`) |

### Example Output

```
$ python -m src.processor reviews.txt 3
Cluster 0 (12 docs): great, product, love, best, amazing
  - This product is great and I love it...
  - Amazing quality, best purchase I made...
  ...

Cluster 1 (8 docs): bad, waste, terrible, broken, poor
  - Terrible product, broke after one day...
  - Waste of money, poor quality...
  ...

Cluster 2 (5 docs): okay, average, fine, decent, expected
  - It's okay, nothing special...
  ...
```

## API / Function Reference

| Function | Description |
|---|---|
| `tokenize(text) -> list[str]` | Lowercases text and extracts `[a-z0-9]+` tokens |
| `tfidf_vectorize(documents, min_df=1)` | Returns `(vectors, vocab)` -- TF-IDF vectors and the vocabulary list |
| `kmeans(vectors, k, max_iter=100)` | Runs K-means; returns a list of `k` lists, each containing document indices |
| `top_terms(cluster_docs, vocab, vectors, n=5)` | Returns the `n` most representative terms for a cluster |
| `main()` | CLI entry point; reads a text file, clusters documents, prints results |

### `tfidf_vectorize` Details

- Computes term frequency (TF) as `count / total_tokens` per document
- Computes inverse document frequency (IDF) as `log((N + 1) / (df + 1)) + 1`
- Filters terms appearing in fewer than `min_df` documents
- Returns dense float vectors aligned to a shared vocabulary

### `kmeans` Details

- Initializes centroids from the first `k` document vectors
- Assigns each document to the nearest centroid (Euclidean distance)
- Recomputes centroids as the mean of assigned vectors
- Stops early when no assignments change or `max_iter` is reached

## Examples

```python
from src.processor import tfidf_vectorize, kmeans, top_terms

docs = [
    "the cat sat on the mat",
    "the dog sat on the log",
    "the cat and dog are friends",
]

vectors, vocab = tfidf_vectorize(docs)
clusters = kmeans(vectors, k=2)

for i, members in enumerate(clusters):
    terms = top_terms(members, vocab, vectors, n=3)
    print(f"Cluster {i}: {', '.join(terms)}")
```

```
Cluster 0: cat, mat, sat
Cluster 1: dog, log, sat
```

## Development

```bash
# Install dev dependencies
pip install -e .
pip install pytest

# Run tests
pytest
```

## Project Structure

```
text-cluster/
├── src/
│   └── processor.py        # TF-IDF, K-means, and CLI entry point
├── tests/
│   └── test_processor.py   # Tests for tokenize, vectorize, kmeans, top_terms
├── pyproject.toml          # Project metadata and build config
└── README.md
```

## License

MIT License -- 2026 Slav Hayrapetyan
