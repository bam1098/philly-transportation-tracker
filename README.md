# Philly Transportation Tracker

A civic-data RAG assistant focused on Philadelphia bike lanes, street design,
and transportation infrastructure policy. Ask it questions like *"what does
the 2024 bike lane parking bill actually say?"* or *"what's the status of the
City Hall protected bike lane proposal?"* and get answers grounded in — and
citing — real source documents.

This is primarily a **learning project for RAG and vector search**, built to
be portfolio-worthy: not a wrapper around a framework, but a system where
every stage (chunking, hybrid retrieval, reranking, citation grounding, eval)
is understood and defensible. It's secondarily useful as a real tool for
Philly bike advocacy work, and secondarily still relevant to civic-tech /
City of Philadelphia work.

## Why this project

Vector search alone is a weak answer to "build something with RAG." The
interesting parts are the ones a shallow tutorial skips:

- **Hybrid retrieval** (BM25 + embeddings) because legislative text has exact
  terms (bill numbers, street names, section references) that pure semantic
  search under-weights.
- **Reranking** because first-pass retrieval optimizes recall, not precision,
  and the two need different tools.
- **Citation-grounded generation** because an answer about what a bill says
  is worthless — or actively harmful to advocacy credibility — if it can't be
  traced back to the actual text.
- **Source trust metadata** because an official Legistar record, an advocacy
  org's campaign page, and a news article about a hearing are not equally
  authoritative, and the system should know that.
- **An eval harness** because "it looks like it's retrieving the right thing"
  is not a substitute for a measured before/after when you change chunking
  or reranking.

## Scope

**v1 (this repo, in progress):** a text RAG pipeline over Philadelphia City
Council's Legistar bike-lane-related legislative corpus — bill text, hearing
records, committee history. Goal: get hybrid search, reranking, and citation
grounding solid end-to-end on a well-structured corpus before adding
complexity.

**v2 (later):** add OpenDataPhilly's Bike Network (geospatial lane data) and
Vision Zero crash data, plus Streets Department capital project data (traffic
calming devices, street nodes/poles). This requires a second retrieval path —
vector search over prose is the wrong tool for "which streets near X lack
protected lanes," which is a spatial/structured query. v2 adds a router that
sends geospatial questions to a PostGIS/SQL-with-spatial-extension path and
policy questions to the v1 RAG path.

## Data sources

| Source | Content | Trust tier | Status |
|---|---|---|---|
| [Philadelphia City Council Legistar](https://phila.legistar.com) | Bill text, ordinances, committee/hearing history | Official record | v1 |
| [OpenDataPhilly — Bike Network](https://opendataphilly.org/datasets/bike-network/) | Bike lanes, connector streets, regional routes, trails (geospatial; city-flagged experimental/WIP) | Official (WIP) | v2 |
| OpenDataPhilly — Vision Zero | Traffic crash locations | Official | v2 |
| OpenDataPhilly — Streets Dept capital data | Traffic calming devices, street nodes/poles | Official | v2 |
| [Philly Bike Action](https://bikeaction.org) and similar advocacy content | Campaign pages, position statements | Advocacy (secondary) | v1/v2, low-trust tier |
| Local news coverage of Council hearings | Context, quotes, narrative | Journalism (secondary) | v1/v2, low-trust tier |

Advocacy and news sources are included for context and are explicitly tagged
lower-trust than official Legistar records — see "Source trust metadata"
below.

### Legistar access (confirmed 2026-07-10)

Philadelphia's Legistar instance exposes a public, tokenless JSON API at
`https://webapi.legistar.com/v1/phila/` (Granicus's standard Legistar Web
API, OData v3-ish query support). No scraping needed. Verified working:

- `GET /matters?$filter=substringof('bike lane',MatterTitle)` — returns real
  bike-lane bills, e.g. matter `240768` (2024 resolution on parking-protected
  bike lanes), `230602` (2023 traffic-calming/bike-lane hearing resolution).
- `GET /matters/{MatterId}/histories` — committee/hearing/vote history.
- `GET /matters/{MatterId}/attachments` — attachment metadata, including
  direct hyperlinks to PDF documents.
- `GET /matters/{MatterId}/texts` returns **HTTP 405** for this client — not
  usable. The actual bill/resolution text lives in the PDF attachments
  (confirmed: `pypdf` extracts clean, well-structured text from them,
  including `WHEREAS`/`RESOLVED` clause markers used for chunking).

Query replies are capped at 1000 records per call; pagination via OData
`$skip`/`$top` if the bike-lane corpus ends up larger than that (unlikely).
This replaces the originally-planned HTML scraping approach — it's a much
cleaner and more reliable ingestion path.
below.

## Architecture (v1)

```
Legistar HTML/PDF ──▶ ingestion ──▶ chunking ──▶ embeddings + BM25 index
                                                        │
                       user query ──▶ hybrid retrieval ─┤
                                          (BM25 + vector)│
                                                         ▼
                                                  cross-encoder rerank
                                                         │
                                                         ▼
                                            citation-grounded generation
                                                         │
                                                         ▼
                                                 answer + source citations
```

Eval harness runs a hand-written Q&A set against this pipeline to score
retrieval accuracy (and eventually answer quality) so changes can be measured
rather than eyeballed.

## Tech stack (v1) — proposed, pending confirmation

| Component | Choice | Why |
|---|---|---|
| Language | Python 3.11+ | Standard for RAG/ML tooling, best library support |
| Embedding model | `BAAI/bge-small-en-v1.5` (or `bge-base-en-v1.5` if quality needs it) via `sentence-transformers` | Strong open retrieval benchmark performance for its size, runs locally/free, no API dependency for the core learning loop, well-documented |
| Vector store | **Chroma** (`chromadb`, persistent local client) | Embedded (no server to run), file-based, simple Python API, and the most widely-used/documented option — easiest to find help and prior art for while learning, which outweighs novelty here. |
| Keyword/BM25 search | **`bm25s`** | Fast, pure-Python-ish, minimal-dependency BM25 implementation — no need to stand up Elasticsearch/OpenSearch for a corpus this size, and the algorithm stays visible rather than buried in a search engine's config |
| Hybrid fusion | Manual reciprocal rank fusion (RRF), hand-written | It's ~15 lines of code and is the crux of "hybrid search" — implementing it directly is more valuable for learning than importing it from a framework |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` via `sentence-transformers` | Small, fast, well-established cross-encoder baseline; easy to swap later for a bigger model once the pipeline works |
| LLM (answer generation) | Claude (via `anthropic` Python SDK), model configurable | Ben already has Claude Code/API access; strong instruction-following for citation-constrained generation; SDK is thin, not a heavy framework |
| Orchestration | Plain Python, no LangChain/LlamaIndex | The explicit goal is understanding what's happening under the hood — a framework would hide the exact mechanics of chunking, retrieval fusion, and reranking that are the point of the exercise |
| Legistar ingestion | `requests` against the public Legistar Web API (`https://webapi.legistar.com/v1/phila/...`) for matter metadata + history, `pypdf` to extract text from attachment PDFs (the actual bill/resolution text) | Confirmed working and tokenless for the `phila` client — no scraping needed. The `/texts` endpoint returns HTTP 405 for this client; full text lives in PDF attachments instead. See "Legistar access" below. |
| Eval harness | Hand-rolled Python script + JSON Q&A fixtures, scoring retrieval hit-rate / MRR | Simple, inspectable, matches the scale of a portfolio project |
| Dependency management | `venv` + `pyproject.toml`/pip | Only Python 3.10 was available in this environment (not 3.11+, and no `uv`); plain venv+pip avoids adding a tool that isn't installed |

**Explicitly avoided for learning-value reasons:** LangChain, LlamaIndex,
managed vector DB services (Pinecone/Weaviate Cloud) for v1 — these abstract
away exactly the mechanics this project exists to learn. Can revisit for v2
if scale demands it.

## Project structure

```
philly-transportation-tracker/
├── README.md
├── pyproject.toml            # deps, installed via venv + pip
├── .env.example               # ANTHROPIC_API_KEY, etc.
├── .gitignore
├── data/
│   ├── raw/legistar/          # scraped/downloaded source documents (bills, minutes)
│   └── processed/             # cleaned + chunked text ready for indexing
├── docs/
│   └── decisions.md           # running log of design decisions + why (ADR-lite)
├── src/
│   ├── ingestion/              # Legistar scraping/fetching
│   ├── chunking/                # document -> chunks, with metadata (bill id, section, trust tier)
│   ├── indexing/                # build BM25 index + embed chunks into Chroma
│   ├── retrieval/               # hybrid search (BM25 + vector) + RRF fusion + reranking
│   ├── generation/              # prompt construction + citation-grounded answer generation
│   └── cli.py                   # entry point: ask a question, get an answer
├── eval/
│   ├── qa_pairs/                 # hand-written question -> expected source(s) pairs
│   └── run_eval.py               # scores retrieval + generation against qa_pairs
├── notebooks/                    # exploratory analysis (data inspection, chunking experiments)
├── scripts/                      # one-off utility scripts (e.g. re-index, dump stats)
└── tests/                        # unit tests for chunking, fusion, ranking logic
```

## Milestone-based build plan (v1)

1. **Ingestion** — Query the Legistar API for bike-lane-related matters
   (title/text search across relevant terms), pull full text + committee
   history for each match, store raw JSON with source metadata (bill ID,
   date, status, source URL) under `data/raw/legistar/`.
2. **Chunking** — Design a chunking strategy suited to legislative text
   (likely section/clause-aware rather than fixed-size, since citations need
   to resolve to a specific section). Attach trust-tier metadata per chunk.
3. **Indexing** — Embed chunks into Chroma; build a parallel BM25 index over
   the same chunks. Confirm both indexes can be queried by the same chunk ID
   so results are joinable.
4. **Hybrid retrieval** — Implement BM25 query + vector query + RRF fusion.
   Sanity-check on a handful of manual queries before automating.
5. **Reranking** — Add cross-encoder reranking on top of fused candidates;
   confirm it actually improves ordering on known-good examples.
6. **Citation-grounded generation** — Prompt Claude to answer using only
   retrieved chunks, require inline citations back to bill/section, and
   validate citations resolve to real chunks (not hallucinated).
7. **Eval harness** — Ben writes a Q&A set (question, expected
   answer/source) drawing on his domain knowledge; build a scoring script
   for retrieval hit-rate/MRR now, answer-quality scoring later. Use it to
   validate the choices made in steps 2–5, and re-run after any tuning
   change.

Each milestone should be independently testable before moving to the next —
no milestone should require trusting an unverified upstream step.

## Setup

```
python -m venv C:\Users\User\ptt-venv
C:\Users\User\ptt-venv\Scripts\pip install -e .
copy .env.example .env   # then fill in ANTHROPIC_API_KEY
```

The venv deliberately lives outside the project folder
(`C:\Users\User\ptt-venv` rather than `.venv/`) — installing `torch` here
hit Windows' 260-character path limit because of deeply nested license
files it bundles; a shorter prefix avoids it without requiring a system-wide
registry change. See `docs/decisions.md` for details, and for reverting this
if you enable Windows long-path support yourself.

Run things with the venv's Python directly, e.g.:
```
C:\Users\User\ptt-venv\Scripts\python -m src.ingestion.fetch_corpus
```

## Status

v1 pipeline is built and runs end-to-end against real data:

- **Ingestion**: pulled 79 matters (bills, ordinances, resolutions) from
  Legistar matching bike-lane/bicycle-lane/Vision Zero search terms, with
  99 PDF attachments downloaded and text-extracted.
- **Chunking**: 615 section-aware chunks written to
  `data/processed/chunks.jsonl`.
- **Indexing**: Chroma (dense) + bm25s (sparse) indexes built over all 615
  chunks.
- **Hybrid retrieval + RRF fusion + reranking**: sanity-checked manually and
  via the eval harness.
- **Eval harness**: `hit_rate@5 = 1.00`, `MRR = 1.00` on the 3-question
  starter set in `eval/qa_pairs/starter_qa.json` — replace/expand this with
  your own domain-expert questions; 3 questions is enough to prove the
  harness works, not enough to trust the pipeline.
- **Citation-grounded generation**: implemented (`src/generation/answer.py`,
  wired into `src/cli.py`) but not yet exercised end-to-end — needs
  `ANTHROPIC_API_KEY` in `.env` (see Setup below).

Try it yourself:
```
C:\Users\User\ptt-venv\Scripts\python -m src.cli "What does the 2024 resolution on parking-protected bike lanes say?"
```

Next steps: add real ANTHROPIC_API_KEY and validate generation + citation
checking against real answers; expand the eval Q&A set using your domain
knowledge as an advocate; consider whether the 79-matter corpus needs
filtering (some hits are tangential — e.g. curb loading zone amendments —
and some genuinely-relevant bills may be missing from these search terms).
