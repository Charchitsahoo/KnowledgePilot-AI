# KnowledgePilot AI — Architecture

Status: finalized for Phase 1. Later phases extend this document.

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
| POST/GET/DELETE | `/api/v1/documents`, `/documents/{id}`, `/documents/{id}/reindex` | 2 | Bearer |
| POST | `/api/v1/search` | 4 | Bearer |
| POST | `/api/v1/chat` | 4 | Bearer |
| POST | `/api/v1/agent/run` | 5 | Bearer |

Error envelope: `{"error": {"code", "message", "request_id"}}`.

## Directory structure

```
backend/
  app/
    api/        deps.py, routes/ (health, auth, …)
    core/       config, security, rate_limit, errors
    db/         pool, migrate, repositories (users, …)
    schemas/    pydantic request/response models
    ingestion/ retrieval/ generation/ agent/   (later phases)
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
