"""Score retrieval accuracy against a hand-written Q&A set.

For each question, the expected answer specifies which matter file(s) should
be among the top-k retrieved/reranked chunks. This lets chunking, hybrid
fusion weighting, and reranking changes be measured before/after instead of
eyeballed.

Metrics:
  - hit_rate@k: fraction of questions where at least one expected matter
    file appears in the top-k results.
  - MRR (mean reciprocal rank): rewards ranking the right answer higher,
    not just getting it into the top-k somewhere.

Usage:
    python -m eval.run_eval [--stage hybrid|reranked] [--k 5]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.retrieval.hybrid import HybridRetriever
from src.retrieval.rerank import Reranker

PROJECT_ROOT = Path(__file__).resolve().parents[1]
QA_DIR = PROJECT_ROOT / "eval" / "qa_pairs"


def load_qa_pairs(qa_dir: Path = QA_DIR) -> list[dict]:
    pairs = []
    for path in sorted(qa_dir.glob("*.json")):
        pairs.extend(json.loads(path.read_text(encoding="utf-8")))
    return pairs


def reciprocal_rank(matter_files_in_rank_order: list[str], expected: set[str]) -> float:
    for rank, matter_file in enumerate(matter_files_in_rank_order, start=1):
        if matter_file in expected:
            return 1.0 / rank
    return 0.0


def run(k: int = 5, stage: str = "reranked") -> None:
    qa_pairs = load_qa_pairs()
    if not qa_pairs:
        print(f"No Q&A pairs found in {QA_DIR}. Add some (see eval/qa_pairs/README or sample file).")
        return

    retriever = HybridRetriever()
    reranker = Reranker() if stage == "reranked" else None

    hits = 0
    reciprocal_ranks = []
    print(f"Running eval on {len(qa_pairs)} questions (stage={stage}, k={k})\n")

    for qa in qa_pairs:
        question = qa["question"]
        expected = set(qa["expected_matter_files"])

        candidates = retriever.search(question, top_k=20)
        if reranker is not None:
            candidates = reranker.rerank(question, candidates, top_n=k)
        else:
            candidates = candidates[:k]

        matter_files_in_order = [str(c.metadata.get("matter_file")) for c in candidates]
        rr = reciprocal_rank(matter_files_in_order, expected)
        hit = rr > 0
        hits += int(hit)
        reciprocal_ranks.append(rr)

        status = "HIT " if hit else "MISS"
        print(f"[{status}] {question}")
        print(f"        expected={expected} got={matter_files_in_order}")

    hit_rate = hits / len(qa_pairs)
    mrr = sum(reciprocal_ranks) / len(reciprocal_ranks)
    print(f"\nhit_rate@{k} = {hit_rate:.2f}   MRR = {mrr:.2f}   (n={len(qa_pairs)})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--stage", choices=["hybrid", "reranked"], default="reranked")
    args = parser.parse_args()
    run(k=args.k, stage=args.stage)
