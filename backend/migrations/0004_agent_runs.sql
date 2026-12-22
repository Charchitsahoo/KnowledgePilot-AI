-- Phase 5: audit trail of research-agent runs (task, bounded step trace, result).

CREATE TABLE agent_runs (
  id           uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  user_id      uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  task_type    text NOT NULL CHECK (task_type IN ('answer', 'compare', 'summarize', 'quiz', 'gaps')),
  task         text NOT NULL,
  status       text NOT NULL CHECK (status IN ('completed', 'partial', 'failed')),
  stop_reason  text NOT NULL,
  steps        jsonb NOT NULL DEFAULT '[]'::jsonb,
  result       jsonb NOT NULL DEFAULT '{}'::jsonb,
  gemini_calls integer NOT NULL DEFAULT 0 CHECK (gemini_calls >= 0),
  duration_ms  integer NOT NULL DEFAULT 0 CHECK (duration_ms >= 0),
  created_at   timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX agent_runs_user_created_idx ON agent_runs (user_id, created_at DESC);
