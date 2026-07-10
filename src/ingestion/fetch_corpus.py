"""Pull the bike-lane-related legislative corpus from Legistar and store it as raw JSON.

Usage:
    python -m src.ingestion.fetch_corpus

For each matching matter, writes one JSON file to data/raw/legistar/{MatterId}.json
containing:
  - matter: the matter record (title, type, status, dates, ...)
  - histories: committee/hearing/vote history
  - attachments: attachment metadata + extracted plain text for each PDF

Full bill/resolution text is NOT available via the Legistar `/texts` endpoint
for this client (confirmed to return HTTP 405) — it lives in the PDF
attachments instead, which this script downloads and extracts text from
with pypdf. Downloaded PDFs are cached under data/raw/legistar/pdfs/ so
re-runs don't re-fetch unchanged files.
"""
from __future__ import annotations

import json
from pathlib import Path

from pypdf import PdfReader

from src.ingestion.legistar_client import LegistarClient

# Search terms cast a deliberately wide net; irrelevant hits (e.g. "bike-a-thon"
# resolutions) get filtered out downstream in chunking/eval rather than here,
# so the corpus stays auditable against what Legistar actually returned.
SEARCH_TERMS = [
    "bike lane",
    "bike lanes",
    "bicycle lane",
    "bicycle lanes",
    "protected bike",
    "bike network",
    "Vision Zero",
]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "legistar"
PDF_CACHE_DIR = RAW_DIR / "pdfs"


def extract_pdf_text(pdf_bytes: bytes) -> str:
    import io

    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages_text = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages_text).strip()


def fetch_attachment_text(client: LegistarClient, attachment: dict, cache_dir: Path) -> str:
    url = attachment.get("MatterAttachmentHyperlink")
    if not url or not url.lower().endswith(".pdf"):
        return ""

    cache_path = cache_dir / f"{attachment['MatterAttachmentId']}.pdf"
    if cache_path.exists():
        pdf_bytes = cache_path.read_bytes()
    else:
        try:
            pdf_bytes = client.download_attachment(url)
        except Exception as exc:
            print(f"    failed to download attachment {attachment['MatterAttachmentId']}: {exc}")
            return ""
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path.write_bytes(pdf_bytes)

    try:
        return extract_pdf_text(pdf_bytes)
    except Exception as exc:
        print(f"    failed to extract text from attachment {attachment['MatterAttachmentId']}: {exc}")
        return ""


def fetch_all(terms: list[str] = SEARCH_TERMS, out_dir: Path = RAW_DIR) -> list[int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    client = LegistarClient()

    matters = client.iter_search_terms(terms)
    print(f"Found {len(matters)} unique matters across {len(terms)} search terms.")

    fetched_ids = []
    for matter in matters:
        matter_id = matter["MatterId"]
        print(f"matter {matter_id} ({matter.get('MatterFile')}): {matter.get('MatterTitle', '')[:80]}")

        try:
            histories = client.get_matter_histories(matter_id)
        except Exception as exc:
            print(f"  failed to fetch histories: {exc}")
            histories = []

        try:
            attachments = client.get_matter_attachments(matter_id)
        except Exception as exc:
            print(f"  failed to fetch attachments: {exc}")
            attachments = []

        enriched_attachments = []
        for att in attachments:
            text = fetch_attachment_text(client, att, PDF_CACHE_DIR)
            enriched_attachments.append({**att, "extracted_text": text})
            if text:
                print(f"  extracted {len(text)} chars from '{att.get('MatterAttachmentName')}'")

        record = {"matter": matter, "histories": histories, "attachments": enriched_attachments}
        out_path = out_dir / f"{matter_id}.json"
        out_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        fetched_ids.append(matter_id)

    return fetched_ids


if __name__ == "__main__":
    fetch_all()
