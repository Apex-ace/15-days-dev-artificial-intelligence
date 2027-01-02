"""Hold all query records out of vocabulary fitting and retrieval."""

from .similarity import matrix
from .preprocessing import texts
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
import numpy as np


def evaluate(frame, pairs, threshold=0.2, method="TF-IDF", top_k=5):
    if not -1 <= threshold <= 1 or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("Invalid evaluation threshold or top_k.")
    query = frame.loc[pairs.issue_a.unique()]
    pool = frame.drop(query.index)
    sim = matrix(pool, texts(query), method)
    scores = sim[
        query.index.get_indexer(pairs.issue_a), pool.index.get_indexer(pairs.issue_b)
    ]
    truth = pairs.is_duplicate
    pred = scores >= threshold
    p, r, f, _ = precision_recall_fscore_support(
        truth, pred, average="binary", zero_division=0
    )
    hits = []
    for group, row in zip(query.duplicate_group, sim):
        relevant = (pool.duplicate_group == group).to_numpy()
        if group and relevant.any():
            hits.append(
                relevant[np.argsort(-row, kind="stable")[:top_k]].sum() / relevant.sum()
            )
    return (
        {"Precision": p, "Recall": r, "F1": f, f"Recall@{top_k}": float(np.mean(hits)) if hits else 0.0},
        confusion_matrix(truth, pred, labels=[0, 1]),
        scores,
    )
