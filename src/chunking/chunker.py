"""Turn raw Legistar matter JSON into section-aware, citation-friendly chunks.

Each chunk carries enough metadata to be cited unambiguously: matter file
number, title, section label, and a stable chunk id. Trust tier is "official"
for everything from Legistar (v2 will introduce lower-trust tiers for
advocacy/news sources).

Full bill/resolution text comes from PDF attachments (extracted by
src/ingestion/fetch_corpus.py, since Legistar's `/texts` endpoint isn't
usable for this client — see README "Legistar access"). Legislative text is
conventionally broken into numbered/lettered sections ("SECTION 1.",
"WHEREAS,", etc.) — we split on those markers so a citation can point at a
specific section rather than an arbitrary character offset.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

# Matches section/clause markers that start a new citable unit of legislative text.
SECTION_MARKER_RE = re.compile(
    r"(?=^\s*(?:SECTION\s+\d+\.?|WHEREAS,|NOW,\s+THEREFORE,|BE\s+IT\s+(?:FURTHER\s+)?(?:RESOLVED|ORDAINED)))",
    re.IGNORECASE | re.MULTILINE,
)

MIN_CHUNK_CHARS = 80  # merge fragments shorter than this into the next section
MAX_CHUNK_CHARS = 2000  # hard-split anything longer so embeddings stay meaningful


@dataclass
class Chunk:
    chunk_id: str
    matter_id: int
    matter_file: str
    matter_title: str
    matter_type: str
    matter_status: str
    intro_date: str | None
    source_url: str
    trust_tier: str
    section_index: int
    text: str
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "matter_id": self.matter_id,
            "matter_file": self.matter_file,
            "matter_title": self.matter_title,
            "matter_type": self.matter_type,
            "matter_status": self.matter_status,
            "intro_date": self.intro_date,
            "source_url": self.source_url,
            "trust_tier": self.trust_tier,
            "section_index": self.section_index,
            "text": self.text,
            **self.extra,
        }


def normalize_text(raw: str) -> str:
    """Collapse the extra whitespace and page-break artifacts left by PDF text extraction."""
    if not raw:
        return ""
    text = re.sub(r"[ \t]+", " ", raw)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def split_into_sections(text: str) -> list[str]:
    if not text:
        return []
    pieces = [p.strip() for p in SECTION_MARKER_RE.split(text) if p.strip()]
    if not pieces:
        pieces = [text.strip()]

    # Merge any fragment that's too short into the following one, then
    # hard-split anything still too long for a single embedding chunk.
    merged: list[str] = []
    buffer = ""
    for piece in pieces:
        buffer = f"{buffer}\n\n{piece}".strip() if buffer else piece
        if len(buffer) >= MIN_CHUNK_CHARS:
            merged.append(buffer)
            buffer = ""
    if buffer:
        if merged:
            merged[-1] = f"{merged[-1]}\n\n{buffer}"
        else:
            merged.append(buffer)

    final: list[str] = []
    for piece in merged:
        if len(piece) <= MAX_CHUNK_CHARS:
            final.append(piece)
        else:
            for i in range(0, len(piece), MAX_CHUNK_CHARS):
                final.append(piece[i : i + MAX_CHUNK_CHARS])
    return final


def chunk_matter_record(record: dict) -> list[Chunk]:
    """record is the raw JSON saved by fetch_corpus.py: {matter, histories, attachments}."""
    matter = record["matter"]
    matter_id = matter["MatterId"]
    matter_file = matter.get("MatterFile", str(matter_id))
    matter_title = matter.get("MatterTitle", "")
    matter_type = matter.get("MatterTypeName", "")
    matter_status = matter.get("MatterStatusName", "")
    intro_date = matter.get("MatterIntroDate")
    source_url = f"https://phila.legistar.com/LegislationDetail.aspx?ID={matter_id}"

    # The title itself is always a useful, citable "chunk 0" — short bills
    # (e.g. many resolutions) may have no separate text record at all.
    chunks: list[Chunk] = []
    if matter_title:
        chunks.append(
            Chunk(
                chunk_id=f"{matter_id}-title",
                matter_id=matter_id,
                matter_file=matter_file,
                matter_title=matter_title,
                matter_type=matter_type,
                matter_status=matter_status,
                intro_date=intro_date,
                source_url=source_url,
                trust_tier="official",
                section_index=0,
                text=matter_title,
                extra={"section_label": "title"},
            )
        )

    for attachment in record.get("attachments", []):
        raw_text = attachment.get("extracted_text") or ""
        cleaned = normalize_text(raw_text)
        if not cleaned:
            continue
        attachment_name = attachment.get("MatterAttachmentName", "attachment")
        attachment_id = attachment.get("MatterAttachmentId")
        attachment_url = attachment.get("MatterAttachmentHyperlink", source_url)
        for i, section in enumerate(split_into_sections(cleaned), start=1):
            chunks.append(
                Chunk(
                    chunk_id=f"{matter_id}-att{attachment_id}-{i}",
                    matter_id=matter_id,
                    matter_file=matter_file,
                    matter_title=matter_title,
                    matter_type=matter_type,
                    matter_status=matter_status,
                    intro_date=intro_date,
                    source_url=attachment_url,
                    trust_tier="official",
                    section_index=i,
                    text=section,
                    extra={"section_label": f"{attachment_name} — section {i}"},
                )
            )

    histories = record.get("histories", [])
    if histories:
        history_lines = []
        for h in histories:
            action = h.get("MatterHistoryActionName", "")
            action_date = h.get("MatterHistoryActionDate", "")
            body = h.get("MatterHistoryActionBodyName", "")
            if action:
                history_lines.append(f"{action_date}: {body} — {action}")
        if history_lines:
            chunks.append(
                Chunk(
                    chunk_id=f"{matter_id}-history",
                    matter_id=matter_id,
                    matter_file=matter_file,
                    matter_title=matter_title,
                    matter_type=matter_type,
                    matter_status=matter_status,
                    intro_date=intro_date,
                    source_url=source_url,
                    trust_tier="official",
                    section_index=-1,
                    text="Legislative history:\n" + "\n".join(history_lines),
                    extra={"section_label": "history"},
                )
            )

    return chunks
