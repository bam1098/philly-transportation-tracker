# Design decisions log

Running log of non-obvious decisions and the reasoning behind them, so the
"why" isn't lost. Add an entry whenever a choice is made that isn't the
obvious default.

## 2026-07-10 — Project scoping

- v1 is text-only RAG over the Legistar legislative corpus. Geospatial data
  (OpenDataPhilly Bike Network, Vision Zero) deferred to v2 because vector
  search is the wrong tool for spatial queries ("which streets near X lack
  protected lanes") — that needs a structured/spatial path (likely PostGIS
  or SQLite+spatial extension) and a query router, which is its own
  milestone rather than something to bolt on halfway through v1.
- Chose plain Python over LangChain/LlamaIndex to keep every retrieval/
  fusion/reranking mechanic visible and understood, since the project's
  primary goal is learning RAG internals, not shipping fastest.
- Chose LanceDB over Chroma to avoid the most well-trodden tutorial path and
  because its Arrow-backed storage model is worth understanding directly.

## 2026-07-10 — Switched vector store to Chroma; confirmed Legistar API

- Ben preferred Chroma over LanceDB since it's the more commonly-discussed
  option — more prior art/community troubleshooting available while
  learning, which matters more here than avoiding the "obvious" choice.
- Confirmed Philadelphia's Legistar instance has a public, tokenless JSON
  API (`webapi.legistar.com/v1/phila/`) rather than requiring HTML scraping.
  Verified with live queries returning real bike-lane legislation (e.g.
  matter 240768, 230602). This simplifies and hardens the ingestion
  milestone considerably — see README "Legistar access" section.
- No `uv` installed in this environment and only Python 3.10 available
  (not 3.11+); switched dependency management to plain venv + pip rather
  than adding a new tool mid-build.

## 2026-07-10 — Full bill text comes from PDF attachments, not `/texts`

- Initial ingestion design assumed Legistar's `/matters/{id}/texts` endpoint
  would return bill text as JSON/HTML. Live testing showed it returns
  HTTP 405 (method not supported) for the `phila` client.
- Real full text lives in PDF attachments (`/matters/{id}/attachments`,
  `MatterAttachmentHyperlink`). Verified `pypdf` extracts clean text from
  these, including intact `WHEREAS`/`RESOLVED` clause structure — good for
  the section-aware chunking strategy. Ingestion now downloads and caches
  these PDFs (`data/raw/legistar/pdfs/`) and extracts text at fetch time.
  Dropped `beautifulsoup4` (no longer needed), added `pypdf`.

## 2026-07-10 — venv lives outside the project directory

- Installing `torch` (a `sentence-transformers` dependency) failed with
  `WinError 206: filename or extension is too long`. Torch bundles
  deeply-nested third-party license directories (kineto/dynolog/
  prometheus-cpp/civetweb/duktape) whose full path, combined with this
  project's path (`Desktop\Personal\Projects\philly-transportation-tracker\
  .venv\Lib\site-packages\...`), exceeds Windows' 260-char MAX_PATH.
- Fix: created the venv at `C:\Users\User\ptt-venv` instead of
  `./.venv`, which shortens the prefix enough (249 → 196 chars for the
  deepest directory) to fit. This avoids requiring a system-wide
  "enable long paths" registry change (needs admin, affects the whole
  machine) for a project-local problem.
- Practical effect: activate/run with the full path, e.g.
  `C:\Users\User\ptt-venv\Scripts\python.exe`, not `.venv\Scripts\python.exe`.
  If you'd rather have `.venv` inside the project, enabling Windows long
  path support (`HKLM\SYSTEM\CurrentControlSet\Control\FileSystem\
  LongPathsEnabled = 1`, requires admin) would let you recreate it there.
