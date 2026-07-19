from src.processor import tokenize, tfidf_vectorize, kmeans, top_terms


def test_tokenize():
    assert tokenize("Hello, World! 123") == ["hello", "world", "123"]
    assert tokenize("") == []


def test_tfidf_vectorize():
    docs = ["the cat sat", "the dog sat", "the cat and dog"]
    vectors, vocab = tfidf_vectorize(docs)
    assert len(vectors) == 3
    assert all(len(v) == len(vocab) for v in vectors)
    assert "cat" in vocab
    assert "dog" in vocab


def test_tfidf_zero_vector():
    docs = ["hello world", "foo bar"]
    vectors, vocab = tfidf_vectorize(docs)
    assert len(vectors) == 2


def test_kmeans_basic():
    vectors = [[0, 0], [0, 1], [10, 10], [10, 11]]
    clusters = kmeans(vectors, k=2)
    assert len(clusters) == 2
    assert len(clusters[0]) + len(clusters[1]) == 4
    assert len(clusters[0]) == 2
    assert len(clusters[1]) == 2


def test_kmeans_single_point():
    vectors = [[1, 2, 3]]
    clusters = kmeans(vectors, k=1)
    assert clusters == [[0]]


def test_top_terms():
    docs = ["cat cat cat dog", "dog dog cat"]
    vectors, vocab = tfidf_vectorize(docs)
    terms = top_terms([0, 1], vocab, vectors, n=2)
    assert len(terms) <= 2
    assert "cat" in terms
