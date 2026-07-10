"""Citation-grounded answer generation.

The model is instructed to answer using only the retrieved chunks and to
cite the specific matter/section it drew each claim from. Citations are
validated against the actual retrieved chunk ids after generation — a
citation that doesn't resolve to a chunk that was actually retrieved is a
hallucination, not a real citation, and gets flagged rather than trusted.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass

import anthropic

from src.retrieval.hybrid import RetrievedChunk

MODEL_NAME = "claude-sonnet-5"

SYSTEM_PROMPT = """You are a research assistant answering questions about Philadelphia \
City Council legislation on bike lanes and transportation infrastructure.

Rules:
- Answer ONLY using the provided source excerpts. If they don't contain the \
answer, say so plainly instead of guessing.
- Every factual claim must be followed by a citation in the form [MATTER_FILE] \
using the matter file number given with each excerpt (e.g. [240768]).
- Do not cite a matter file number that doesn't appear in the provided excerpts.
- Be precise about legislative status (introduced/adopted/enacted/lapsed) — \
don't imply something is law if it's still in committee.
"""

CITATION_RE = re.compile(r"\[(\d{5,7})\]")


@dataclass
class GroundedAnswer:
    answer_text: str
    cited_matter_files: set[str]
    retrieved_matter_files: set[str]
    unverifiable_citations: set[str]


def build_prompt(query: str, chunks: list[RetrievedChunk]) -> str:
    excerpts = []
    for chunk in chunks:
        meta = chunk.metadata
        excerpts.append(
            f"--- Excerpt (matter file {meta.get('matter_file')}, "
            f"{meta.get('section_label', '')}, status: {meta.get('matter_status')}) ---\n"
            f"{chunk.text}"
        )
    excerpt_block = "\n\n".join(excerpts)
    return (
        f"Source excerpts:\n\n{excerpt_block}\n\n"
        f"Question: {query}\n\n"
        f"Answer the question using only the excerpts above, with [MATTER_FILE] citations."
    )


def generate_answer(
    query: str, chunks: list[RetrievedChunk], client: anthropic.Anthropic | None = None
) -> GroundedAnswer:
    if not chunks:
        return GroundedAnswer(
            answer_text="No relevant source material was retrieved for this question.",
            cited_matter_files=set(),
            retrieved_matter_files=set(),
            unverifiable_citations=set(),
        )

    client = client or anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
    prompt = build_prompt(query, chunks)

    response = client.messages.create(
        model=MODEL_NAME,
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )
    answer_text = "".join(block.text for block in response.content if block.type == "text")

    retrieved_matter_files = {str(c.metadata.get("matter_file")) for c in chunks}
    cited_matter_files = set(CITATION_RE.findall(answer_text))
    unverifiable = cited_matter_files - retrieved_matter_files

    return GroundedAnswer(
        answer_text=answer_text,
        cited_matter_files=cited_matter_files,
        retrieved_matter_files=retrieved_matter_files,
        unverifiable_citations=unverifiable,
    )
