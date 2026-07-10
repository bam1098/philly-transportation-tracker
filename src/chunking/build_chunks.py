"""Turn every raw matter JSON file in data/raw/legistar/ into chunks and
write them to data/processed/chunks.jsonl (one chunk per line).

Usage:
    python -m src.chunking.build_chunks
"""
from __future__ import annotations

import json
from pathlib import Path

from src.chunking.chunker import chunk_matter_record

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "legistar"
OUT_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"


def build(raw_dir: Path = RAW_DIR, out_path: Path = OUT_PATH) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_files = sorted(raw_dir.glob("*.json"))

    total_chunks = 0
    with open(out_path, "w", encoding="utf-8") as out_f:
        for raw_file in raw_files:
            record = json.loads(raw_file.read_text(encoding="utf-8"))
            chunks = chunk_matter_record(record)
            for chunk in chunks:
                out_f.write(json.dumps(chunk.to_dict()) + "\n")
            total_chunks += len(chunks)
            print(f"{raw_file.name}: {len(chunks)} chunks")

    print(f"Wrote {total_chunks} chunks from {len(raw_files)} matters to {out_path}")
    return total_chunks


if __name__ == "__main__":
    build()
