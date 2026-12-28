"""Closed-corpus BM25, independent of evidence labels and answers."""
from rank_bm25 import BM25Okapi

from src.evaluation import tokens


class PooledBM25:
    def __init__(self, passages, k1, b):
        self.ids = sorted(passages)
        self.index = BM25Okapi([tokens(passages[key]) for key in self.ids], k1=k1, b=b)

    def retrieve(self, question, top_k):
        scores = self.index.get_scores(tokens(question))
        # Stable sorting preserves the lexicographic ID order for tied scores.
        ranked = sorted(zip(self.ids, scores), key=lambda item: -item[1])
        return [key for key, _ in ranked[:top_k]]
