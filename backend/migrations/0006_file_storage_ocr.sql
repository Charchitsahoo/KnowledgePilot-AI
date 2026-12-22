-- Original-file storage and OCR.
-- * storage_key: object key of the original upload in private object storage (NULL when
--   storage is disabled or the document predates it). Keys are random, never filenames.
-- * 'image' source format for OCR'd PNG/JPEG/WebP uploads.

ALTER TABLE documents ADD COLUMN storage_key text;
ALTER TABLE documents
  ADD CONSTRAINT documents_storage_key_check
  CHECK (storage_key IS NULL OR storage_key ~ '^[0-9a-f-]{36}/[0-9a-f]{32}$');

ALTER TABLE documents DROP CONSTRAINT documents_source_format_check;
ALTER TABLE documents
  ADD CONSTRAINT documents_source_format_check
  CHECK (source_format IS NULL
         OR source_format IN ('pdf', 'docx', 'html', 'markdown', 'text', 'csv', 'image'));
