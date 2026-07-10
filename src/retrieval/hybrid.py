"""Hybrid retrieval: BM25 (keyword) + dense vector search, fused with
Reciprocal Rank Fusion (RRF).

Why hybrid instead of vector-only: legislative text has exact terms (bill
numbers, street names, "Section 3", sponsor names) that embeddings can
under-weight relative to semantic paraphrase matches. BM25 catches those;
embeddings catch conceptual matches BM25 would miss (e.g. "protecting
cyclists" retrieving a chunk about "Vision Zero" even without word overlap).

RRF fusion is implemented by hand (not imported from a library) because it's
the crux of what "hybrid search" means here, and it's simple enough that
understanding it directly is worth more than hiding it behind an API.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import bm25s
import chromadb
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHROMA_DIR = PROJECT_ROOT / "data" / "processed" / "chroma_db"
BM25_DIR = PROJECT_ROOT / "data" / "processed" / "bm25_index"
COLLECTION_NAME = "legistar_bike_lane_chunks"
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
# bge models are trained to expect this instruction prefix on queries (not on
# indexed documents) for retrieval tasks — see the model card.
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

RRF_K = 60  # standard RRF damping constant; de-emphasizes rank-1 dominance from either side


@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    metadata: dict
    rrf_score: float
    vector_rank: int | None
    bm25_rank: int | None


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]], k: int = RRF_K
) -> list[tuple[str, float]]:
    """Given multiple ranked lists of ids (best first), return ids fused by RRF score, descending."""
    scores: dict[str, float] = {}
    for ranked_ids in ranked_lists:
        for rank, chunk_id in enumerate(ranked_ids, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


class HybridRetriever:
    def __init__(
        self,
        chroma_dir: Path = CHROMA_DIR,
        bm25_dir: Path = BM25_DIR,
        embedding_model_name: str = EMBEDDING_MODEL_NAME,
    ):
        client = chromadb.PersistentClient(path=str(chroma_dir))
        self.collection = client.get_collection(COLLECTION_NAME)
        self.bm25 = bm25s.BM25.load(str(bm25_dir), load_corpus=True)
        self.embedding_model = SentenceTransformer(embedding_model_name)

        # Chroma doesn't hand back document text on demand without a query,
        # so cache id -> (text, metadata) once at load time for the fusion step.
        all_rows = self.collection.get(include=["documents", "metadatas"])
        self._store: dict[str, dict] = {
            chunk_id: {"text": doc, "metadata": meta}
            for chunk_id, doc, meta in zip(all_rows["ids"], all_rows["documents"], all_rows["metadatas"])
        }

    def _vector_search(self, query: str, top_k: int) -> list[str]:
        query_embedding = self.embedding_model.encode(
            [f"{QUERY_INSTRUCTION}{query}"], normalize_embeddings=True
        ).tolist()
        results = self.collection.query(query_embeddings=query_embedding, n_results=top_k)
        return results["ids"][0]

    def _bm25_search(self, query: str, top_k: int) -> list[str]:
        query_tokens = bm25s.tokenize([query], stopwords="en")
        results, _scores = self.bm25.retrieve(query_tokens, k=top_k)
        # bm25s returns the corpus rows we saved at index time: {"chunk_id": ...}
        return [row["chunk_id"] for row in results[0]]

    def search(self, query: str, top_k: int = 20) -> list[RetrievedChunk]:
        vector_ids = self._vector_search(query, top_k)
        bm25_ids = self._bm25_search(query, top_k)

        vector_rank = {cid: i + 1 for i, cid in enumerate(vector_ids)}
        bm25_rank = {cid: i + 1 for i, cid in enumerate(bm25_ids)}

        fused = reciprocal_rank_fusion([vector_ids, bm25_ids])

        results = []
        for chunk_id, score in fused[:top_k]:
            row = self._store.get(chunk_id)
            if row is None:
                continue
            results.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    text=row["text"],
                    metadata=row["metadata"],
                    rrf_score=score,
                    vector_rank=vector_rank.get(chunk_id),
                    bm25_rank=bm25_rank.get(chunk_id),
                )
            )
        return results
