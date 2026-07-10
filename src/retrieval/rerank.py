"""Cross-encoder reranking on top of hybrid-fused candidates.

Why this is a separate stage from retrieval: BM25/vector retrieval optimize
for recall over the whole corpus using cheap bi-encoder-style scoring (query
and document embedded independently). A cross-encoder scores the query and
document together in one forward pass, which is far more accurate but too
slow to run over the full corpus — so it's used to re-score only the
already-fused top-k candidates.
"""
from __future__ import annotations

from sentence_transformers import CrossEncoder

from src.retrieval.hybrid import RetrievedChunk

RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Reranker:
    def __init__(self, model_name: str = RERANKER_MODEL_NAME):
        self.model = CrossEncoder(model_name)

    def rerank(
        self, query: str, candidates: list[RetrievedChunk], top_n: int = 5
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []
        pairs = [(query, c.text) for c in candidates]
        scores = self.model.predict(pairs)
        ranked = sorted(zip(candidates, scores), key=lambda pair: pair[1], reverse=True)
        return [chunk for chunk, _score in ranked[:top_n]]
