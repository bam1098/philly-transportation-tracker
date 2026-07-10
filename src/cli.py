"""Ask a question against the Philly bike-lane legislative corpus.

Usage:
    python -m src.cli "What does the 2024 resolution on parking-protected bike lanes say?"
"""
from __future__ import annotations

import sys

from dotenv import load_dotenv

from src.generation.answer import generate_answer
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.rerank import Reranker

TOP_K_RETRIEVE = 20
TOP_N_RERANK = 5


def ask(query: str) -> None:
    print("Retrieving candidates (hybrid BM25 + vector search)...")
    retriever = HybridRetriever()
    candidates = retriever.search(query, top_k=TOP_K_RETRIEVE)

    print(f"Reranking top {len(candidates)} candidates...")
    reranker = Reranker()
    top_chunks = reranker.rerank(query, candidates, top_n=TOP_N_RERANK)

    print("\nTop sources used:")
    for chunk in top_chunks:
        meta = chunk.metadata
        print(f"  [{meta.get('matter_file')}] {meta.get('section_label')} — {meta.get('matter_title', '')[:70]}")

    print("\nGenerating answer...\n")
    result = generate_answer(query, top_chunks)
    print(result.answer_text)

    if result.unverifiable_citations:
        print(
            f"\nWARNING: answer cited matter file(s) not present in retrieved "
            f"sources: {result.unverifiable_citations}"
        )


def main() -> None:
    load_dotenv()
    if len(sys.argv) < 2:
        print('Usage: python -m src.cli "your question here"')
        sys.exit(1)
    query = " ".join(sys.argv[1:])
    ask(query)


if __name__ == "__main__":
    main()
