-- Phase 1: initial schema. Embeddings are 768-dim (gemini-embedding-001 truncated via
-- output_dimensionality=768; vectors are L2-normalised by the app before storage).

CREATE EXTENSION IF NOT EXISTS vector;

CREATE OR REPLACE FUNCTION set_updated_at() RETURNS trigger AS $$
BEGIN
  NEW.updated_at = now();
  RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TABLE users (
  id            uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  email         text NOT NULL,
  password_hash text NOT NULL,
  is_active     boolean NOT NULL DEFAULT true,
  created_at    timestamptz NOT NULL DEFAULT now(),
  updated_at    timestamptz NOT NULL DEFAULT now(),
  last_login_at timestamptz,
  CONSTRAINT users_email_len CHECK (char_length(email) BETWEEN 3 AND 320)
);
CREATE UNIQUE INDEX users_email_lower_key ON users (lower(email));
CREATE TRIGGER users_set_updated_at BEFORE UPDATE ON users
  FOR EACH ROW EXECUTE FUNCTION set_updated_at();

CREATE TABLE documents (
  id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  user_id         uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  filename        text NOT NULL,
  content_type    text NOT NULL,
  file_size_bytes bigint NOT NULL CHECK (file_size_bytes >= 0),
  content_hash    char(64) NOT NULL,            -- sha256 of raw bytes (dedup)
  status          text NOT NULL DEFAULT 'pending'
                  CHECK (status IN ('pending', 'processing', 'ready', 'failed')),
  error_message   text,
  title           text,
  metadata        jsonb NOT NULL DEFAULT '{}'::jsonb,
  version         integer NOT NULL DEFAULT 1,   -- bumped on re-index
  chunk_count     integer NOT NULL DEFAULT 0,
  token_count     integer NOT NULL DEFAULT 0,
  embedding_model text,
  created_at      timestamptz NOT NULL DEFAULT now(),
  updated_at      timestamptz NOT NULL DEFAULT now(),
  indexed_at      timestamptz,
  CONSTRAINT documents_user_hash_key UNIQUE (user_id, content_hash),
  CONSTRAINT documents_id_user_key UNIQUE (id, user_id)
);
CREATE INDEX documents_user_created_idx ON documents (user_id, created_at DESC);
CREATE TRIGGER documents_set_updated_at BEFORE UPDATE ON documents
  FOR EACH ROW EXECUTE FUNCTION set_updated_at();

CREATE TABLE chunks (
  id           uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  document_id  uuid NOT NULL,
  user_id      uuid NOT NULL,                   -- denormalised for isolation filters
  ordinal      integer NOT NULL CHECK (ordinal >= 0),
  heading_path text[] NOT NULL DEFAULT '{}',
  page_start   integer,
  page_end     integer,
  content      text NOT NULL,
  content_hash char(64) NOT NULL,
  token_count  integer NOT NULL DEFAULT 0,
  metadata     jsonb NOT NULL DEFAULT '{}'::jsonb,
  embedding    vector(768),                     -- NULL until embedded (Phase 3)
  tsv          tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
  created_at   timestamptz NOT NULL DEFAULT now(),
  CONSTRAINT chunks_doc_ordinal_key UNIQUE (document_id, ordinal),
  -- A chunk can only belong to a document owned by the same user.
  CONSTRAINT chunks_document_owner_fk FOREIGN KEY (document_id, user_id)
    REFERENCES documents (id, user_id) ON DELETE CASCADE
);
CREATE INDEX chunks_user_idx ON chunks (user_id);
CREATE INDEX chunks_tsv_idx ON chunks USING gin (tsv);
CREATE INDEX chunks_embedding_hnsw_idx ON chunks
  USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);

CREATE TABLE embedding_cache (
  text_hash    char(64) NOT NULL,               -- sha256 of the embedded text
  model        text NOT NULL,
  task_type    text NOT NULL,
  embedding    vector(768) NOT NULL,
  created_at   timestamptz NOT NULL DEFAULT now(),
  last_used_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (text_hash, model, task_type)
);

CREATE TABLE conversations (
  id         uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  user_id    uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  title      text,
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now(),
  CONSTRAINT conversations_id_user_key UNIQUE (id, user_id)
);
CREATE INDEX conversations_user_updated_idx ON conversations (user_id, updated_at DESC);
CREATE TRIGGER conversations_set_updated_at BEFORE UPDATE ON conversations
  FOR EACH ROW EXECUTE FUNCTION set_updated_at();

CREATE TABLE messages (
  id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  conversation_id uuid NOT NULL,
  user_id         uuid NOT NULL,
  role            text NOT NULL CHECK (role IN ('user', 'assistant', 'tool')),
  content         text NOT NULL,
  citations       jsonb NOT NULL DEFAULT '[]'::jsonb,
  metadata        jsonb NOT NULL DEFAULT '{}'::jsonb,
  created_at      timestamptz NOT NULL DEFAULT now(),
  CONSTRAINT messages_conversation_owner_fk FOREIGN KEY (conversation_id, user_id)
    REFERENCES conversations (id, user_id) ON DELETE CASCADE
);
CREATE INDEX messages_conversation_idx ON messages (conversation_id, created_at);

CREATE TABLE usage_log (
  id         bigserial PRIMARY KEY,
  user_id    uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  kind       text NOT NULL,                     -- e.g. 'embed', 'generate'
  model      text,
  units      integer NOT NULL DEFAULT 1,        -- requests or tokens, per kind
  created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX usage_log_user_kind_time_idx ON usage_log (user_id, kind, created_at DESC);
