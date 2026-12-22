// Mirrors the backend's Pydantic response models (backend/app/schemas).

export interface TokenResponse {
  access_token: string
  token_type: 'bearer'
  expires_in: number
}

export interface User {
  id: string
  email: string
  created_at: string
  last_login_at: string | null
}

export type EmbeddingStatus = 'pending' | 'partial' | 'complete' | 'failed'

export interface DocumentItem {
  id: string
  filename: string
  title: string | null
  source_format: string | null
  content_type: string
  file_size_bytes: number
  status: string
  version: number
  chunk_count: number
  token_count: number
  metadata: Record<string, unknown>
  chunker_version: string | null
  embedding_model: string | null
  embedding_status: EmbeddingStatus
  embedded_chunk_count: number
  embedding_error: string | null
  /** The original file is kept in storage and can be downloaded. */
  has_original?: boolean
  created_at: string
  updated_at: string
  indexed_at: string | null
}

export interface DocumentList {
  items: DocumentItem[]
  total: number
  limit: number
  offset: number
}

export interface Citation {
  source_id: string
  chunk_id: string
  document_id: string
  document_title: string
  heading_path: string[]
  page_start: number | null
  page_end: number | null
  snippet: string
}

export interface RetrievalInfo {
  mode_used: string
  degraded: boolean
  semantic_candidates: number
  keyword_candidates: number
  sources_in_context: number
  best_similarity: number | null
  notes: string[]
}

export interface ChatResponse {
  conversation_id: string
  message_id: string
  answer: string
  citations: Citation[]
  insufficient_evidence: boolean
  grounding_score: number | null
  warnings: string[]
  retrieval: RetrievalInfo
}

export interface Conversation {
  id: string
  title: string | null
  created_at: string
  updated_at: string
}

export interface Message {
  id: string
  role: 'user' | 'assistant' | 'tool'
  content: string
  citations: Citation[]
  metadata: {
    insufficient_evidence?: boolean
    grounding_score?: number | null
    warnings?: string[]
  }
  created_at: string
}

export type TaskType = 'answer' | 'compare' | 'summarize' | 'quiz' | 'gaps'

export interface QuizQuestion {
  question: string
  options: string[]
  answer: string
  explanation: string
  citations: string[]
}

export interface AgentStep {
  step: number
  source: string
  tool: string
  args: Record<string, unknown>
  reason: string
  executed: boolean
  new_evidence: number
  note: string
  total_evidence?: number | null
  duration_ms?: number | null
}

export interface AgentRun {
  run_id: string
  task_type: TaskType
  status: 'completed' | 'partial' | 'failed'
  stop_reason: string
  answer: string
  citations: Citation[]
  insufficient_evidence: boolean
  missing_information: string[]
  questions: QuizQuestion[]
  grounding_score: number | null
  warnings: string[]
  steps: AgentStep[]
  gemini_calls: number
  degraded: boolean
  duration_ms: number
  created_at: string
}

export interface AgentRunSummary {
  id: string
  task_type: TaskType
  task: string
  status: string
  stop_reason: string
  gemini_calls: number
  duration_ms: number
  created_at: string
}
