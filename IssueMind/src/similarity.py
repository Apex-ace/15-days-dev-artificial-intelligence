"""Rank candidates without using labels or IDs as features."""

from sklearn.metrics.pairwise import cosine_similarity
from .embeddings import index
from .preprocessing import texts, clean


def matrix(frame, queries, method="TF-IDF"):
    vectors, transform = index(tuple(texts(frame)), method)
    return cosine_similarity(transform(queries), vectors).clip(-1, 1)


def search(frame, query, threshold=0.2, method="TF-IDF", exclude=None, top_k=5):
    if not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer.")
    if not -1 <= threshold <= 1:
        raise ValueError("Cosine threshold must be between -1 and 1.")
    if not clean(query):
        raise ValueError("Enter a title or description with words.")
    pool = frame.drop(index=exclude, errors="ignore") if exclude is not None else frame
    if pool.empty:
        return pool.assign(score=[])
    scores = matrix(pool, [clean(query)], method)[0]
    return pool.assign(score=scores)[scores >= threshold].nlargest(top_k, "score")
