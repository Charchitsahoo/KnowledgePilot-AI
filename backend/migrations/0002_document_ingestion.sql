-- Phase 2: document ingestion.
-- * source_format / text_hash / chunker_version on documents
-- * text_hash dedup: the same extracted text cannot be ingested twice by one user,
--   even if uploaded in a different file format (raw-byte dedup already exists).
-- * document_contents keeps the extracted, structured text so documents can be
--   re-chunked (re-indexed) without storing the original file (Render disk is ephemeral).

ALTER TABLE documents
  ADD COLUMN source_format   text,
  ADD COLUMN text_hash       char(64),
  ADD COLUMN chunker_version text;

ALTER TABLE documents
  ADD CONSTRAINT documents_source_format_check
  CHECK (source_format IS NULL OR source_format IN ('pdf', 'docx', 'html', 'markdown', 'text', 'csv'));

CREATE UNIQUE INDEX documents_user_text_hash_key
  ON documents (user_id, text_hash) WHERE text_hash IS NOT NULL;

CREATE TABLE document_contents (
  document_id       uuid PRIMARY KEY,
  user_id           uuid NOT NULL,
  extractor_version text NOT NULL,
  blocks            jsonb NOT NULL,             -- [{"k": kind, "t": text, "l": level, "p": page}]
  char_count        integer NOT NULL CHECK (char_count >= 0),
  created_at        timestamptz NOT NULL DEFAULT now(),
  updated_at        timestamptz NOT NULL DEFAULT now(),
  CONSTRAINT document_contents_owner_fk FOREIGN KEY (document_id, user_id)
    REFERENCES documents (id, user_id) ON DELETE CASCADE
);
CREATE TRIGGER document_contents_set_updated_at BEFORE UPDATE ON document_contents
  FOR EACH ROW EXECUTE FUNCTION set_updated_at();

CREATE INDEX chunks_document_ordinal_idx ON chunks (document_id, ordinal);
