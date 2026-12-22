-- Phase 3: Gemini embeddings in pgvector.
-- * Per-document embedding progress, so a quota/timeout interruption can be resumed.
-- * chunks.embedding_hash = sha256 of the exact embedding input (lets cached vectors be
--   copied server-side without shipping them through the app).
-- * embedding_cache becomes per user: a shared cache would let one user detect, via
--   timing or quota usage, whether another user has embedded a given text.

ALTER TABLE documents
  ADD COLUMN embedding_status text NOT NULL DEFAULT 'pending'
    CHECK (embedding_status IN ('pending', 'partial', 'complete', 'failed')),
  ADD COLUMN embedded_chunk_count integer NOT NULL DEFAULT 0 CHECK (embedded_chunk_count >= 0),
  ADD COLUMN embedding_error text;

ALTER TABLE chunks ADD COLUMN embedding_hash char(64);
CREATE INDEX chunks_missing_embedding_idx ON chunks (document_id) WHERE embedding IS NULL;

-- Nothing writes to embedding_cache before this phase; clear it before re-keying.
DELETE FROM embedding_cache;
ALTER TABLE embedding_cache
  ADD COLUMN user_id uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE;
ALTER TABLE embedding_cache DROP CONSTRAINT embedding_cache_pkey;
ALTER TABLE embedding_cache ADD PRIMARY KEY (user_id, text_hash, model, task_type);
CREATE INDEX embedding_cache_last_used_idx ON embedding_cache (last_used_at);
