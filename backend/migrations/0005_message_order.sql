-- Deterministic message order. A question and its answer are inserted in one transaction,
-- so they share created_at (now() is the transaction start time); the old tie-breaker was a
-- random UUID. An identity column records insertion order. Existing rows get values in
-- arbitrary order (no better information exists); new rows are always ordered correctly.

ALTER TABLE messages ADD COLUMN seq bigint GENERATED ALWAYS AS IDENTITY;
CREATE INDEX messages_conversation_seq_idx ON messages (conversation_id, seq);
DROP INDEX messages_conversation_idx;
