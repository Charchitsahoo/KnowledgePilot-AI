import type {
  AgentRun,
  AgentRunSummary,
  ChatResponse,
  Conversation,
  DocumentItem,
  DocumentList,
  Message,
  TaskType,
  TokenResponse,
  User,
} from './types'

export const API_URL = (import.meta.env.VITE_API_URL || 'http://localhost:8000').replace(/\/+$/, '')

const TOKEN_KEY = 'kp.token'

/** Error with the backend's `{"error": {code, message, request_id}}` envelope unpacked. */
export class ApiError extends Error {
  readonly status: number
  readonly code: string
  readonly requestId?: string
  readonly retryAfter?: number

  constructor(status: number, code: string, message: string, requestId?: string, retryAfter?: number) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.code = code
    this.requestId = requestId
    this.retryAfter = retryAfter
  }
}

// The access token lives in sessionStorage: it is cleared when the tab closes and is never
// put in URLs. All rendering is plain text (no raw HTML), which limits XSS exposure.
export const tokenStore = {
  get: (): string | null => sessionStorage.getItem(TOKEN_KEY),
  set: (token: string) => sessionStorage.setItem(TOKEN_KEY, token),
  clear: () => sessionStorage.removeItem(TOKEN_KEY),
}

let onUnauthorized: (() => void) | null = null
export function setUnauthorizedHandler(fn: (() => void) | null) {
  onUnauthorized = fn
}

const FRIENDLY: Record<string, string> = {
  rate_limited: 'Too many requests. Please wait a moment and try again.',
  daily_quota_reached: 'You reached today’s AI usage limit. Please try again tomorrow.',
  generation_quota: 'The AI service is at its free-tier limit right now. Please retry in a minute.',
  generation_unavailable: 'The AI service is temporarily unavailable. Please retry.',
  generation_not_configured: 'AI answers are not configured on the server yet.',
  embeddings_not_configured: 'Embeddings are not configured on the server yet.',
  agent_busy: 'The research agent is busy. Please retry in a few seconds.',
  ocr_unavailable: 'Text recognition (OCR) is temporarily unavailable. Please retry in a minute.',
  storage_unavailable: 'File storage is temporarily unavailable. Please retry shortly.',
}

async function send(path: string, init: RequestInit, auth: boolean): Promise<Response> {
  const headers = new Headers(init.headers)
  if (!headers.has('Accept')) headers.set('Accept', 'application/json')
  if (init.body && !(init.body instanceof FormData)) headers.set('Content-Type', 'application/json')
  const token = tokenStore.get()
  if (auth && token) headers.set('Authorization', `Bearer ${token}`)

  let res: Response
  try {
    res = await fetch(`${API_URL}${path}`, { ...init, headers })
  } catch {
    throw new ApiError(0, 'network_error', 'Cannot reach the server. It may be waking up; please retry in a minute.')
  }

  if (!res.ok) {
    const body: unknown = await res.json().catch(() => null)
    const err = (body as { error?: { code?: string; message?: string; request_id?: string } } | null)?.error
    const code = err?.code ?? `http_${res.status}`
    const retry = Number(res.headers.get('Retry-After')) || undefined
    if (res.status === 401 && auth) {
      tokenStore.clear()
      onUnauthorized?.()
    }
    throw new ApiError(res.status, code, FRIENDLY[code] ?? err?.message ?? 'Something went wrong.', err?.request_id, retry)
  }
  return res
}

async function request<T>(path: string, init: RequestInit = {}, auth = true): Promise<T> {
  const res = await send(path, init, auth)
  if (res.status === 204) return undefined as T
  return (await res.json().catch(() => null)) as T
}

const json = (data: unknown) => JSON.stringify(data)

export const api = {
  register: (email: string, password: string) =>
    request<User>('/api/v1/auth/register', { method: 'POST', body: json({ email, password }) }, false),
  login: (email: string, password: string) =>
    request<TokenResponse>('/api/v1/auth/login', { method: 'POST', body: json({ email, password }) }, false),
  me: () => request<User>('/api/v1/auth/me'),

  listDocuments: (limit = 100, offset = 0) =>
    request<DocumentList>(`/api/v1/documents?limit=${limit}&offset=${offset}`),
  uploadDocument: (file: File) => {
    const form = new FormData()
    form.append('file', file)
    return request<DocumentItem>('/api/v1/documents', { method: 'POST', body: form })
  },
  deleteDocument: (id: string) => request<void>(`/api/v1/documents/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  reindexDocument: (id: string) =>
    request<DocumentItem>(`/api/v1/documents/${encodeURIComponent(id)}/reindex`, { method: 'POST' }),
  /** The original uploaded file (sent with the auth header, so it can't be a plain link). */
  downloadDocument: async (id: string) =>
    (await send(`/api/v1/documents/${encodeURIComponent(id)}/file`, { headers: { Accept: '*/*' } }, true)).blob(),
  embedDocument: (id: string) =>
    request<DocumentItem>(`/api/v1/documents/${encodeURIComponent(id)}/embed`, { method: 'POST' }),

  chat: (question: string, conversationId?: string, documentIds?: string[]) =>
    request<ChatResponse>('/api/v1/chat', {
      method: 'POST',
      body: json({
        question,
        ...(conversationId ? { conversation_id: conversationId } : {}),
        ...(documentIds?.length ? { document_ids: documentIds } : {}),
      }),
    }),
  listConversations: () => request<Conversation[]>('/api/v1/conversations?limit=50'),
  messages: (id: string) => request<Message[]>(`/api/v1/conversations/${encodeURIComponent(id)}/messages`),
  deleteConversation: (id: string) =>
    request<void>(`/api/v1/conversations/${encodeURIComponent(id)}`, { method: 'DELETE' }),

  runAgent: (task: string, taskType: TaskType, documentIds: string[], numQuestions?: number) =>
    request<AgentRun>('/api/v1/agent/runs', {
      method: 'POST',
      body: json({
        task,
        task_type: taskType,
        ...(documentIds.length ? { document_ids: documentIds } : {}),
        ...(taskType === 'quiz' && numQuestions ? { num_questions: numQuestions } : {}),
      }),
    }),
  listRuns: () => request<AgentRunSummary[]>('/api/v1/agent/runs?limit=30'),
  getRun: (id: string) => request<AgentRun>(`/api/v1/agent/runs/${encodeURIComponent(id)}`),
  deleteRun: (id: string) => request<void>(`/api/v1/agent/runs/${encodeURIComponent(id)}`, { method: 'DELETE' }),
}

export function errorMessage(err: unknown): string {
  if (err instanceof ApiError) return err.message
  return 'Something went wrong. Please try again.'
}
