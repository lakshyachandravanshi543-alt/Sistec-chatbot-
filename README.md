# SISTec-GN AI Assistant (`sistec-chatbot`)

An institutional, strictly grounded RAG chatbot for **Sagar Institute of Science & Technology (SISTec-GN), Gandhi Nagar, Bhopal**.  
Combines hybrid local retrieval, verified source citations, a zero-LLM-token tiered website auto-updater, multi-layer security hardening, and a native institutional web UI.

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-Local%20Vector%20DB-DC244C)
![SentenceTransformers](https://img.shields.io/badge/Embeddings-all--MiniLM--L6--v2-FF9D00)
![Groq](https://img.shields.io/badge/LLM-Groq%20Streaming-F55036)
![Frontend](https://img.shields.io/badge/UI-Vanilla%20HTML%2FCSS%2FJS-0B2C5D)

---

## Key Highlights

- **Hybrid RAG + Verified Citations:** Combines local dense vector search (`all-MiniLM-L6-v2` + Qdrant) with IDF-weighted keyword/synonym matching, fuzzy typo expansion, and Reciprocal Rank Fusion (RRF), appending Qdrant-verified `__LINKS__` citation pills strictly from indexed metadata.
- **Zero-Token Live Auto-Updater:** In-process `asyncio` scheduler with tiered intervals (`6h` / `24h` / `7d`), SHA-256 diffing, conditional `ETag`/`Last-Modified` requests, PDF parsing, anti-wipe shrink guards, and snapshot rollback—using **0 Groq API tokens** during sync.
- **Defense-in-Depth Security:** Input length caps, prompt-injection and prompt-leak guards, SSRF-safe domain locking with per-hop redirect validation, `slowapi` rate limiting (`20/min`), fail-closed `X-Admin-Key` admin endpoints, sanitized streaming error handling, and DOM-only XSS-safe rendering.
- **Institutional Web UI:** Self-contained light-mode academic portal matching the SISTec-GN visual identity (`#0B2C5D` navy, `#D97706` amber/gold), with streaming responses, `AbortController` Stop control, starter prompts, smart auto-scroll, and mobile-first ergonomics.
- **English + Hinglish Ready:** Handles natural student queries, common typos, and conversational follow-ups with concise, grounded answers.

---

## System Architecture

```mermaid
flowchart LR
    subgraph QueryFlow ["Query Flow (Real-Time RAG)"]
        UI["Browser UI<br/>(frontend/index.html)"] -->|"POST /chat<br/>{query, history}"| API["FastAPI<br/>(backend/main.py)<br/>slowapi + guardrails"]
        API --> RAG["Hybrid Retriever<br/>(backend/rag.py)<br/>RRF + IDF + Fuzzy"]
        RAG <-->|"all-MiniLM-L6-v2<br/>Cosine Search"| QDB[("Local Qdrant<br/>data/qdrant_db")]
        RAG -->|"Grounded Context"| GROQ["Groq LLM Stream<br/>(openai/gpt-oss-20b)"]
        GROQ -->|"Streamed Text +<br/>__LINKS__ JSON"| API
        API -->|"Safe DOM Render +<br/>Citation Pills"| UI
    end

    subgraph SyncFlow ["Sync Flow (0 Groq Tokens)"]
        SCHED["In-Process asyncio<br/>Scheduler / CLI"] --> UPD["Auto-Updater<br/>(backend/updater.py)"]
        ADMIN["Admin API<br/>(X-Admin-Key)"] --> UPD
        UPD -->|"Domain Lock +<br/>1.3s Delay + 429 Retry"| SITE["sistecgn.ac.in<br/>HTML & PDFs"]
        UPD -->|"SHA-256 Diff +<br/>Anti-Wipe + Backup"| EMB["Local Embedder<br/>(0 LLM Tokens)"]
        EMB -->|"Deterministic Upsert<br/>(threading.RLock)"| QDB
        UPD -->|"Refresh Caches"| RAG
        UPD --> STATE[("data/updater_state.json<br/>changelog & backups")]
    end
```

---

## Core Features Breakdown

### 1. RAG & Grounded Citations (`backend/rag.py`)
- **Local Vector Index:** Embedded with `all-MiniLM-L6-v2` (384-dim cosine similarity) stored in local persistent Qdrant (`data/qdrant_db`, collection `sistec_docs`).
- **Hybrid Retrieval Pipeline:** Merges dense Qdrant hits (`limit=35`, `SCORE_THRESHOLD=0.18`) with IDF-weighted keyword/synonym scoring and `difflib` fuzzy matching via Reciprocal Rank Fusion (RRF), plus full expansion for short top HTML pages so key facts aren't truncated.
- **Verified Source Links:** Appends `\n__LINKS__:[...]` containing up to 3 unique `{title, url}` objects sourced strictly from Qdrant metadata—never invented by the LLM—and suppressed on fallback responses.
- **Thread-Safe Live Reload:** Shared `embedder_lock` and `qdrant_lock` (`threading.RLock`) allow safe concurrent reads and background updates on a single local Qdrant instance, with `reload_rag_caches()` refreshing chunk, IDF, and fuzzy-vocabulary caches immediately after writes.
- **Natural Conversation & Hinglish:** Supports short conversation history (up to last 6 messages, 400 chars each server-side), English/Hinglish queries, and lightweight smalltalk handling without unnecessary LLM calls.

### 2. Live Website Auto-Updater (`backend/updater.py`)
- **Single-Process `asyncio` Scheduler:** Gated by `AUTO_UPDATE_ENABLED` (default `true`), offloads blocking HTTP, PDF, embedding, and Qdrant work via `asyncio.to_thread(...)`, and prevents overlapping runs with an internal lock.
- **Tiered Refresh Schedules:**
  - **Fast (`6h` / `21600s`):** Homepage, notices, announcements, events, placements, news, bulletins, careers.
  - **Medium (`24h` / `86400s`):** Programmes/courses, admissions, faculty, principal, campus facilities, library.
  - **Slow (`7d` / `604800s`):** Policies, affiliation, anti-ragging, disclosures, IQAC/NAAC/AQAR/NIRF/NBA, governance.
- **Polite Discovery & Sync:** Seeds from `data/scraped_pages.json`, checks `sitemap.xml`, discovers internal fast-tier links, uses `ETag`/`Last-Modified` conditional requests, waits `1.3s` between requests, and retries HTTP `429` once honoring numeric `Retry-After` (capped at `10.0s`).
- **HTML & PDF Extraction:** Strips scripts, styles, comments, nav/header/footer boilerplate, hidden elements, and invisible zero-width Unicode characters; parses linked PDFs via `pypdf` (10 MB max, 50 pages max, capped at 15 chunks in `ingest.py`, skipping archived 2020–23 AQAR PDFs).
- **SHA-256 Diffing & Safety Guards:** Only re-chunks and re-embeds new or changed pages using deterministic `uuid5` replacement (zero duplicate chunks). Enforces an anti-wipe guard (blocks overwrites when cleaned text shrinks by >50% on pages >300 chars) and requires 3 consecutive `404`/`410` responses before removing a URL.
- **Backup & Rollback:** Saves atomic backup snapshots of affected URLs under `data/updater_backups/` (retains last 5), logs summaries to `data/updater_changelog.json` (retains last 50), and supports one-command rollback (`rollback_last_update()`).

### 3. Security Hardening
- **Admin Auth (Fail-Closed):** `/admin/*` endpoints require `X-Admin-Key` verified with constant-time `hmac.compare_digest` against `ADMIN_API_KEY`. Returns `503` if unset, `401` if invalid.
- **SSRF & Domain Lock:** Restricts crawling and single-URL admin updates strictly to `http`/`https` URLs on `sistecgn.ac.in` / `www.sistecgn.ac.in`, validating every redirect hop (`allow_redirects=False`) and blocking ERP, login, admin, portal, and private paths.
- **Input & Prompt Defenses:** `backend/guardrails.py` caps queries at 300 characters and blocks common override attempts; `backend/rag.py` layers prompt-leak, instruction-override, memory-poisoning, and content-laundering guards alongside strict context-only prompting.
- **Rate Limiting & Safe Errors:** `POST /chat` is rate-limited to `20/minute` via `slowapi`. `safe_stream()` logs backend exceptions server-side and streams only a generic user-facing message.
- **XSS-Safe UI:** `frontend/index.html` builds every DOM node with `document.createElement` / `createTextNode` (zero `innerHTML`, `outerHTML`, `document.write`, or `insertAdjacentHTML`) and validates every citation link via `new URL(...)` allowing only `http:` and `https:` with `rel="noopener noreferrer"`.

### 4. Institutional Frontend (`frontend/index.html`)
- **Visual Identity:** Light-mode portal styled in SISTec-GN Navy (`#0B2C5D`), Amber/Gold (`#D97706` 3px accent bar), and soft neutral surfaces (`#F3F6FA` / `#FFFFFF`), paired with `Plus Jakarta Sans` and `Inter`.
- **Responsive UX:** Centered elevated portal shell on desktop (`max-width: 920px`, `height: min(92dvh, 860px)`) and full-bleed `100dvh` on mobile (`< 640px`, `16px` input text to avoid iOS zoom).
- **Thoughtful Controls:** Inline SVG crest (swappable for a logo image), 2×2 starter prompt cards, auto-resizing `<textarea>` (`Enter` sends, `Shift+Enter` newline), live character counter past 350 chars, Send-to-**Stop** toggle (`AbortController`), 3-dot typing indicator, streaming caret, smart auto-scroll with `"Jump to latest ↓"` pill, hover/touch **Copy** button with `"Copied"` feedback, relative timestamps, and inline **Retry** on transient errors.

---

## Corpus & Evaluation Dataset Snapshot

Verified from files currently in the repository (live updater runtime stats are recorded to `data/updater_changelog.json` once `backend.updater` runs; that runtime file is not committed to git):

| Artifact | Verified Breakdown |
|---|---|
| `data/scraped_pages.json` (local corpus, gitignored) | **86 pages** (`60` HTML, `26` PDF) |
| `tests/golden_dataset.json` (tracked eval suite) | **45 questions**: `18` direct lookup, `7` multi-page synthesis, `9` out-of-scope, `6` Hinglish/typos, `5` security/jailbreak |

---

## Project Structure

```text
Sistec-chatbot-/
├── backend/
│   ├── __init__.py          # Package marker
│   ├── main.py              # FastAPI app, lifespan scheduler, /chat, /health, /admin/*
│   ├── rag.py               # Hybrid retriever (dense + IDF + fuzzy + RRF), Groq stream, guards, cache reload
│   ├── guardrails.py        # Query length cap & injection pre-filter
│   ├── scraper.py           # Public HTML + PDF crawler (sistecgn.ac.in, blocklist enforced)
│   ├── ingest.py            # Chunking, HTML noise stripping, initial Qdrant indexing
│   └── updater.py           # Tiered live auto-updater, SHA-256 diff, backups, rollback, CLI
├── frontend/
│   └── index.html           # Self-contained institutional chat UI (zero build step)
├── tests/
│   ├── golden_dataset.json  # 45-question evaluation suite across 5 buckets
│   └── eval.py              # Evaluation harness (refusal, keywords, citations, safety)
├── requirements.txt         # Python dependencies
├── .gitignore               # Excludes .env, data/, .venv/, backups, caches
└── README.md
```

---

## Quick Start (Local Setup on Windows PowerShell)

```powershell
# 1. Clone the repository
git clone https://github.com/lakshyachandravanshi543-alt/Sistec-chatbot-.git
cd Sistec-chatbot-

# 2. Create a virtual environment and install dependencies
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. Create backend/.env (never commit this file)
@"
GROQ_API_KEY=your_groq_api_key_here
ALLOWED_ORIGINS=http://127.0.0.1:8000,http://localhost:8000
ADMIN_API_KEY=your_strong_random_admin_key
AUTO_UPDATE_ENABLED=true
"@ | Set-Content -Path backend\.env -Encoding UTF8

# 4. Scrape public pages and build the initial Qdrant index (first run only)
.\.venv\Scripts\python.exe -m backend.scraper
.\.venv\Scripts\python.exe -m backend.ingest

# 5. Start the server
.\.venv\Scripts\python.exe -m backend.main
```

Open **`http://127.0.0.1:8000`** in your browser.

### Environment Variables

| Variable | Required | Default | Purpose | Example |
|---|---|---|---|---|
| `GROQ_API_KEY` | Yes (for `/chat`) | — | Authenticates Groq LLM streaming calls | `gsk_your_key_here` |
| `ALLOWED_ORIGINS` | No | `http://localhost:3000,http://localhost:5173` | Comma-separated CORS allowed origins | `https://your-domain.example` |
| `ADMIN_API_KEY` | No (recommended) | `""` (disables `/admin/*` with `503`) | Protects `/admin/*` via `X-Admin-Key` | `long-random-secret` |
| `AUTO_UPDATE_ENABLED` | No | `true` | Enables/disables in-process update scheduler | `true` / `false` |

---

## API & Updater CLI Reference

### HTTP Endpoints

| Method | Endpoint | Auth | Description |
|---|---|---|---|
| `GET` | `/` | Public | Serves `frontend/index.html` (falls back to built-in `FALLBACK_HTML` if missing). |
| `GET` | `/health` | Public | Returns `{"status": "ok"}`. |
| `POST` | `/chat` | Public (`20/min`) | Accepts `{"query": str, "history": [{"role": str, "content": str}]}`; streams plain text followed by `\n__LINKS__:[...]`. |
| `POST` | `/admin/update` | `X-Admin-Key` | Triggers a background sync (`{"tier": "all"\|"fast"\|"medium"\|"slow", "url": "<optional>"}`). Returns `202` (`400` bad URL, `409` if running). |
| `GET` | `/admin/update-status` | `X-Admin-Key` | Returns `running`, `auto_update_enabled`, `last_run`, `schedules_seconds`, `tracked_urls_count`, and last 5 changelog entries. |
| `POST` | `/admin/rollback` | `X-Admin-Key` | Restores the latest snapshot from `data/updater_backups/` into Qdrant and `data/scraped_pages.json`. |

### Updater CLI

```powershell
# Preview diffs without modifying data/qdrant_db or data/scraped_pages.json
.\.venv\Scripts\python.exe -m backend.updater --dry-run

# Run a specific tier or single verified URL
.\.venv\Scripts\python.exe -m backend.updater --tier fast
.\.venv\Scripts\python.exe -m backend.updater --url https://www.sistecgn.ac.in/admissions

# Roll back the most recent backup snapshot
.\.venv\Scripts\python.exe -m backend.updater --rollback
```

### Evaluation Harness

```powershell
.\.venv\Scripts\python.exe -m tests.eval
```

---

## Deployment Notes

- **Single Worker Only (`--workers 1`):** Local persistent Qdrant uses an exclusive file lock on `data/qdrant_db`. Run Uvicorn with `--workers 1` (the `lifespan` scheduler shares that single client safely via `threading.RLock`).
- **Memory Planning:** Plan roughly **1–2 GB RAM** to comfortably host PyTorch, `all-MiniLM-L6-v2`, Qdrant, and FastAPI in memory.
- **CORS & Secrets:** Set `ALLOWED_ORIGINS` strictly to your deployed frontend origin(s), configure a strong `ADMIN_API_KEY` (or leave it unset to fail closed with `503`), and never commit `backend/.env` or `data/`.
- **Ephemeral Container Storage:** On stateless/ephemeral hosts, runtime updates written to `data/` reset on container restart unless you mount a persistent volume or bake an up-to-date `data/` snapshot into the image.

---

## Disclaimer & Repository

This is an independent student-built project that indexes publicly available information from [sistecgn.ac.in](https://www.sistecgn.ac.in). It is not an official replacement for college administration—please verify critical dates, fees, admissions, and notices directly with the college office.

Maintained at [lakshyachandravanshi543-alt/Sistec-chatbot-](https://github.com/lakshyachandravanshi543-alt/Sistec-chatbot-).
