# KnowledgePilot AI — Architecture

Status: updated for Phase 8 (complete). Later phases extend this document.

## Overview

```
React + Vite + TS + Tailwind (Vercel)
        │  HTTPS, Authorization: Bearer <JWT>
FastAPI (Render free web service, single process)
  ├─ auth (argon2id + JWT), rate limiting, request ids, safe errors   [Phase 1]
  ├─ ingestion: validate → parse → clean → chunk → metadata → dedup   [Phase 2]
  ├─ embeddings: Gemini, batching, DB cache, quota/retry handling      [Phase 3]
  ├─ retrieval: pgvector + FTS → RRF fusion → rerank → context budget [Phase 4]
  ├─ generation: grounded Gemini answers with verified citations      [Phase 4]
  └─ agent: bounded tool loop (step + call budgets)                   [Phase 5]
        │  psycopg pool (PgBouncer-compatible)
Neon Postgres (pgvector HNSW + tsvector GIN)
```

### Key decisions

| Decision | Choice | Why |
|---|---|---|
| Auth | Backend-managed JWT (HS256), argon2id password hashes | No extra service; full control of isolation |
| DB access | psycopg 3, raw parameterised SQL, sync pool | Lightweight; no ORM; avoids Windows/async loop issues; FastAPI threadpool is sufficient for one free instance |
| Migrations | Dependency-free SQL runner (`app/db/migrate.py`) | No SQLAlchemy/Alembic dependency; transactional, advisory-locked, checksummed |
| Neon pooling | Pooled URL for the app, direct URL for migrations | `prepare_threshold=None` and per-transaction `statement_timeout` work through PgBouncer |
| Rate limiting | In-memory sliding window | Single instance on free tier; no Redis |
| Ingestion | Synchronous, in-request, strict size/time limits | No background workers; Render's filesystem is ephemeral, so nothing is stored on disk |
| Embeddings | `gemini-embedding-001`, `output_dimensionality=768` | Smaller index on Neon free storage |

### Embedding model compatibility (verified before implementation)

- `gemini-embedding-001` defaults to 3072 dimensions and supports reduced output via
  `EmbedContentConfig.output_dimensionality` (Matryoshka-style truncation); 768 is a supported size.
- Truncated (non-3072) embeddings are **not guaranteed to be unit-normalised**. Phase 3 will
  L2-normalise vectors before storing and querying, so cosine distance (`vector_cosine_ops`) is consistent.
- `task_type` must be `RETRIEVAL_DOCUMENT` for chunks and `RETRIEVAL_QUERY` for queries; the
  `embedding_cache` key includes `task_type` and `model`.
- Free-tier quotas are per Google Cloud project and have been reported as low or zero for some
  projects. Phase 3 will treat 429/quota errors as non-fatal: bounded retries with backoff, then degrade to FTS-only search.
- If the model or dimension ever changes, existing vectors must be re-embedded (`documents.embedding_model`
  records which model produced a document's vectors).

## Database schema (migration `0001_initial_schema.sql`)

| Table | Purpose | Notable constraints / indexes |
|---|---|---|
| `users` | Accounts | unique `lower(email)` |
| `documents` | Uploaded documents | `UNIQUE(user_id, content_hash)` dedup; `status` check; `version` for re-index; `UNIQUE(id, user_id)` |
| `chunks` | Chunk text + embedding + FTS | composite FK `(document_id, user_id) → documents(id, user_id)` so a chunk can never be attached to another user's document; `embedding vector(768)`; generated `tsv`; HNSW (cosine) + GIN |
| `embedding_cache` | Avoid re-embedding identical text | PK `(text_hash, model, task_type)` |
| `conversations` | Chat threads | `UNIQUE(id, user_id)` |
| `messages` | Chat turns with citations JSON | composite FK to `conversations(id, user_id)` |
| `usage_log` | Per-user Gemini usage for quotas | index `(user_id, kind, created_at)` |
| `document_contents` (0002) | Extracted structured blocks, for re-indexing without the original file | composite FK to `documents(id, user_id)` |

Migration `0002_document_ingestion.sql` adds `documents.source_format`, `documents.text_hash`
(unique per user: cross-format text dedup) and `documents.chunker_version`.

Every user-data query filters by `user_id`; the composite foreign keys enforce ownership at the
database level as a second line of defence.

## API (`/api/v1`)

| Method | Path | Phase | Auth |
|---|---|---|---|
| GET | `/health` (liveness, no DB) | 1 | – |
| GET | `/health/ready` (DB + pgvector) | 1 | – |
| POST | `/api/v1/auth/register` | 1 | – (rate limited per IP) |
| POST | `/api/v1/auth/login` | 1 | – (rate limited per IP) |
| GET | `/api/v1/auth/me` | 1 | Bearer |
| POST | `/api/v1/documents` (multipart `file`) | 2 | Bearer |
| GET | `/api/v1/documents?limit&offset` | 2 | Bearer |
| GET | `/api/v1/documents/{id}` | 2 | Bearer |
| GET | `/api/v1/documents/{id}/chunks?limit&offset` | 2 | Bearer |
| DELETE | `/api/v1/documents/{id}` | 2 | Bearer |
| POST | `/api/v1/documents/{id}/reindex` | 2 | Bearer |
| PUT | `/api/v1/documents/{id}/file` (new version) | 2 | Bearer |
| POST | `/api/v1/documents/{id}/embed` (embed / resume) | 3 | Bearer |
| POST | `/api/v1/search` (hybrid / semantic / keyword, no LLM) | 4 | Bearer |
| POST | `/api/v1/chat` (grounded answer + citations) | 4 | Bearer |
| GET | `/api/v1/conversations`, `/conversations/{id}/messages` | 4 | Bearer |
| DELETE | `/api/v1/conversations/{id}` | 4 | Bearer |
| POST | `/api/v1/agent/run` | 5 | Bearer |

Error envelope: `{"error": {"code", "message", "request_id"}}`.

## Ingestion pipeline (Phase 2)

```
upload ─▶ body-size middleware ─▶ auth + per-user upload rate limit ─▶ read ≤ MAX_UPLOAD_BYTES
       ─▶ doc-count quota + raw-hash dedup (cheap, before processing)
       ─▶ concurrency slot (MAX_CONCURRENT_INGESTIONS, else 503)
       ─▶ detect format (extension allowlist + magic bytes; client Content-Type ignored)
       ─▶ parse to structured blocks (heading / paragraph / list_item / table / code, with pages)
       ─▶ preprocess (NFKC, control chars, whitespace, de-hyphenation, running header/footer removal)
       ─▶ metadata (title, author, created, pages, word count, outline, tables)
       ─▶ structure-aware chunking ─▶ text-hash dedup ─▶ one transaction: document + contents + chunks
```

| Format | Parser | Structure recovered |
|---|---|---|
| PDF | `pypdf` (no OCR) | pages, numbered/ALL-CAPS headings, paragraphs, lists; repeated headers/footers removed |
| DOCX | `zipfile` + `defusedxml` | heading styles (incl. localised style ids via styles.xml), lists, tables, core properties |
| HTML | `beautifulsoup4` (`html.parser`) | h1–h6, paragraphs, lists, tables, `pre`; scripts/nav/footer dropped |
| Markdown | built-in line parser | front matter, ATX/setext headings, fences, lists, tables |
| TXT | built-in | paragraphs, heuristic headings, lists |
| CSV | `csv` | rows grouped into table blocks; header repeated in each |

Chunking: headings are hard boundaries; each chunk stores its heading path and page range;
blocks are packed to `CHUNK_TARGET_TOKENS` and never exceed `CHUNK_MAX_TOKENS`; oversized blocks
split by sentence / table row (header repeated) / code line; prose chunks overlap by up to
`CHUNK_OVERLAP_TOKENS`; tiny trailing chunks merge into their predecessor. The chunker settings
are recorded per document (`chunker_version`) and `POST /documents/{id}/reindex` re-chunks from
stored blocks.

Safety: parsing is pure Python with bounded inputs; DOCX XML is parsed with defusedxml (XXE /
entity expansion rejected) after a declared-size and compression-ratio check (zip bombs); a
cooperative deadline aborts long processing; no file is written to the server's disk by the app.

## Embeddings (Phase 3)

- REST client (`app/gemini/client.py`, httpx, no SDK): `batchEmbedContents`, key in the
  `x-goog-api-key` header, process-wide token bucket (`GEMINI_REQUESTS_PER_MINUTE`), bounded
  retries with backoff + jitter honouring `Retry-After`/`RetryInfo`, daily-quota 429s not retried,
  400/401/403/404 not retried, per-call deadline.
- Input per chunk: `heading path > ...` + chunk text, document title in the `title` field,
  `taskType=RETRIEVAL_DOCUMENT`, `outputDimensionality=768`; vectors truncated to 768 if needed
  and always L2-normalised (cosine HNSW index).
- `app/embeddings/service.py` is idempotent and resumable: hash each input → copy hits from the
  per-user `embedding_cache` server-side → embed misses in batches within the per-user daily quota
  (`usage_log`) and `EMBED_TIME_BUDGET_S` → commit after every batch → set
  `documents.embedding_status` (`pending` / `partial` / `complete` / `failed`).
- Runs automatically after upload / re-index / replace (`EMBED_ON_UPLOAD`); Gemini failures never
  fail the upload. `POST /documents/{id}/embed` resumes. Re-indexing reuses cached vectors, so
  unchanged chunks cost no API calls.
- `embed_query()` (RETRIEVAL_QUERY, cached) is ready for Phase 4 retrieval.

## Retrieval & grounded generation (Phase 4)

```
question ─▶ query embedding (cached; on failure → keyword-only, flagged degraded)
         ─▶ pgvector cosine search (HNSW, user-scoped)  ┐
         ─▶ PostgreSQL FTS (OR of stemmed lexemes,      ├─▶ evidence gate ─▶ RRF fusion
            ts_rank_cd, user-scoped)                    ┘
         ─▶ rerank (RRF + query-term coverage + heading match) ─▶ MMR diversity
         ─▶ context selection under MAX_CONTEXT_TOKENS ─▶ <source id="S#"> blocks (sanitised)
         ─▶ Gemini generateContent, JSON schema {answer, citations, insufficient_evidence}
         ─▶ citation validation + grounding score ─▶ persist conversation + messages
```

Hallucination control: no evidence → fixed "not found" answer with no model call; strict
grounded system prompt; unknown `[S#]` markers removed; uncited answers flagged as unverified;
low lexical grounding flagged. Prompt-injection defence: sources are delimited, delimiter-like
text inside documents/questions is defanged, and the model is told source text is data.
Per-user chat rate limit and daily generation quota (`usage_log`).

## Research agent (Phase 5)

`POST /api/v1/agent/runs` with `task_type` = `answer | compare | summarize | quiz | gaps`.

```
deterministic first tool (search / compare / summarize)
  └─▶ planner loop: Gemini picks one of 4 fixed tools or "finish" (JSON schema, validated args)
        search_knowledge · retrieve_more (excludes gathered chunks) · compare_documents · summarize_document
  └─▶ synthesis: grounded JSON result (answer, citations, missing_information, quiz questions)
  └─▶ optional gap-filling round: retrieve_more on reported gaps, then re-synthesise
```

Hard stops: max tool steps, max Gemini calls (one reserved for synthesis, capped by the
user's remaining daily quota), wall-clock timeout, evidence-pool size, repeated identical
calls, consecutive steps without new evidence, invalid calls, max synthesis rounds. Tools are
retrieval only (no LLM, no side effects) and document ids are ownership-checked. Every run is
stored in `agent_runs` (step trace + result) for audit.

## Frontend (Phase 6)

React 19 + Vite + TypeScript (strict) + Tailwind v4, React Router. No UI or state library.

| Route | Page |
|---|---|
| `/login`, `/register` | Email/password auth (JWT kept in `sessionStorage`, cleared on 401) |
| `/` | Documents: drag-and-drop upload (client pre-checks type/size), status, embed, re-index, delete |
| `/chat`, `/chat/:id` | Grounded Q&A: conversations, clickable `[S#]` citations, source cards, evidence warnings |
| `/research` | Research agent: answer / compare / summarize / quiz / gaps, document scope, interactive quiz, step trace, run history |

Model output is rendered through a small Markdown-subset parser into React elements; raw HTML
is never injected (`dangerouslySetInnerHTML` is banned by lint). `vercel.json` provides the SPA
fallback and security headers.

## Quality and security (Phase 7)

- Security model, threats, controls and tests: [security.md](security.md).
- RAG evaluation dataset, metrics and CI gate: [evaluation.md](evaluation.md). Run it with `python -m app.evaluation`.
- CI also uploads coverage and the evaluation report, and runs `pip-audit` and `npm audit`.

## Deployment (Phase 8)

Neon, Render (deploys only after CI checks pass, `/health` reports the live commit), Vercel
(strict CSP, SPA routing, fails without `VITE_API_URL`), and a read-only post-deploy smoke
test. Full runbook, rollback and migrations policy: [deployment.md](deployment.md).

## Directory structure

```
backend/
  app/
    api/        deps.py, routes/ (health, auth, …)
    core/       config, security, rate_limit, errors
    db/         pool, migrate, repositories (users, …)
    schemas/    pydantic request/response models
    ingestion/  detect, preprocess, parsers/, chunker, pipeline   [Phase 2]
    gemini/     REST client                                    [Phase 3]
    embeddings/ embedding service                              [Phase 3]
    retrieval/  search, fusion, context, pipeline              [Phase 4]
    generation/ grounded answers                               [Phase 4]
    agent/      tools, prompts, bounded runner                 [Phase 5]
  migrations/   NNNN_name.sql
  tests/
frontend/       (Phase 6)
.github/workflows/
docs/
```

## Phases

1. Foundation & database setup ← this phase
2. Multi-format document ingestion
3. Gemini embeddings & pgvector
4. Complete RAG retrieval pipeline
5. Agentic research capabilities
6. Frontend & UX (adds frontend CI)
7. Testing, security & RAG evaluation
8. Vercel, Render & CI/CD deployment (adds deploy workflow)
