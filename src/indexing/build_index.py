"""Build the two indexes hybrid retrieval needs from data/processed/chunks.jsonl:

  1. A Chroma persistent collection (dense embeddings via bge-small-en-v1.5)
  2. A bm25s index (sparse/keyword)

Both are keyed by the same `chunk_id`, so retrieval results from either side
can be joined and fused (see src/retrieval/hybrid.py).

Usage:
    python -m src.indexing.build_index
"""
from __future__ import annotations

import json
from pathlib import Path

import bm25s
import chromadb
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
CHROMA_DIR = PROJECT_ROOT / "data" / "processed" / "chroma_db"
BM25_DIR = PROJECT_ROOT / "data" / "processed" / "bm25_index"
COLLECTION_NAME = "legistar_bike_lane_chunks"
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"


def load_chunks(path: Path = CHUNKS_PATH) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_chroma_index(chunks: list[dict], persist_dir: Path = CHROMA_DIR) -> None:
    persist_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(persist_dir))
    client.delete_collection(COLLECTION_NAME) if COLLECTION_NAME in [
        c.name for c in client.list_collections()
    ] else None
    collection = client.create_collection(COLLECTION_NAME)

    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    # bge models expect a "passage:" framing convention only on the query
    # side for retrieval; document embeddings are encoded as-is.
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=True, normalize_embeddings=True).tolist()

    ids = [c["chunk_id"] for c in chunks]
    metadatas = [{k: v for k, v in c.items() if k not in ("chunk_id", "text")} for c in chunks]

    collection.add(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)
    print(f"Chroma: indexed {len(chunks)} chunks into '{COLLECTION_NAME}' at {persist_dir}")


def build_bm25_index(chunks: list[dict], out_dir: Path = BM25_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus = [c["text"] for c in chunks]
    corpus_tokens = bm25s.tokenize(corpus, stopwords="en")

    retriever = bm25s.BM25()
    retriever.index(corpus_tokens)
    retriever.save(str(out_dir), corpus=[{"chunk_id": c["chunk_id"]} for c in chunks])
    print(f"BM25: indexed {len(chunks)} chunks at {out_dir}")


def main() -> None:
    chunks = load_chunks()
    print(f"Loaded {len(chunks)} chunks from {CHUNKS_PATH}")
    build_chroma_index(chunks)
    build_bm25_index(chunks)


if __name__ == "__main__":
    main()
