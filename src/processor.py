import math
import re
import sys
from collections import Counter


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def tfidf_vectorize(documents: list[str], min_df: int = 1) -> tuple[list[list[float]], list[str]]:
    doc_tokens = [tokenize(doc) for doc in documents]
    n_docs = len(documents)

    df: Counter[str] = Counter()
    for tokens in doc_tokens:
        for t in set(tokens):
            df[t] += 1

    vocab = [t for t, c in df.items() if c >= min_df]
    vocab_idx = {t: i for i, t in enumerate(vocab)}

    vectors: list[list[float]] = []
    for tokens in doc_tokens:
        tf = Counter(tokens)
        total = len(tokens) or 1
        vec = [0.0] * len(vocab)
        for t, count in tf.items():
            if t in vocab_idx:
                idf = math.log((n_docs + 1) / (df[t] + 1)) + 1
                vec[vocab_idx[t]] = (count / total) * idf
        vectors.append(vec)

    return vectors, vocab


def _distance(a: list[float], b: list[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def kmeans(vectors: list[list[float]], k: int, max_iter: int = 100) -> list[list[int]]:
    n = len(vectors)
    dim = len(vectors[0])
    centroids = [vectors[i][:] for i in range(k)]

    assignments = [0] * n
    for _ in range(max_iter):
        changed = False
        for i, vec in enumerate(vectors):
            best = min(range(k), key=lambda c: _distance(vec, centroids[c]))
            if assignments[i] != best:
                changed = True
                assignments[i] = best
        if not changed:
            break

        for c in range(k):
            members = [i for i, a in enumerate(assignments) if a == c]
            if members:
                centroids[c] = [
                    sum(vectors[i][d] for i in members) / len(members)
                    for d in range(dim)
                ]

    clusters: list[list[int]] = [[] for _ in range(k)]
    for i, a in enumerate(assignments):
        clusters[a].append(i)
    return clusters


def top_terms(cluster_docs: list[str], vocab: list[str], vectors: list[list[float]], n: int = 5) -> list[str]:
    if not cluster_docs:
        return []
    avg = [0.0] * len(vocab)
    for doc_idx in cluster_docs:
        for j, v in enumerate(vectors[doc_idx]):
            avg[j] += v
    for j in range(len(vocab)):
        avg[j] /= len(cluster_docs)
    ranked = sorted(range(len(vocab)), key=lambda j: avg[j], reverse=True)
    return [vocab[j] for j in ranked[:n]]


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python -m src.processor <input.txt> [k]", file=sys.stderr)
        sys.exit(1)

    with open(sys.argv[1], encoding="utf-8") as f:
        documents = [line.strip() for line in f if line.strip()]

    k = int(sys.argv[2]) if len(sys.argv) > 2 else min(3, len(documents))
    vectors, vocab = tfidf_vectorize(documents)
    clusters = kmeans(vectors, k)

    for i, members in enumerate(clusters):
        terms = top_terms(members, vocab, vectors)
        print(f"Cluster {i} ({len(members)} docs): {', '.join(terms)}")
        for m in members:
            print(f"  - {documents[m][:80]}")


if __name__ == "__main__":
    main()
