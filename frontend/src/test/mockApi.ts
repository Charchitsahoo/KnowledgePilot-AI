import { vi } from 'vitest'

type Handler = (init: RequestInit & { url: string }) => { status?: number; body?: unknown; headers?: Record<string, string> }

/** Stub global fetch with routes keyed by "METHOD /path" (query string ignored). */
export function mockApi(routes: Record<string, Handler>) {
  const calls: { method: string; path: string; init: RequestInit }[] = []
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init: RequestInit = {}) => {
    const url = new URL(String(input))
    const method = (init.method ?? 'GET').toUpperCase()
    calls.push({ method, path: url.pathname, init })
    const route = routes[`${method} ${url.pathname}`]
    if (!route) return new Response(JSON.stringify({ error: { code: 'not_found', message: 'Not found' } }), { status: 404 })
    const { status = 200, body, headers } = route({ ...init, url: url.toString() })
    return new Response(status === 204 ? null : JSON.stringify(body ?? {}), { status, headers })
  })
  vi.stubGlobal('fetch', fetchMock)
  return { calls, fetchMock }
}

export const USER = { id: 'u1', email: 'a@example.com', created_at: '2026-01-01T00:00:00Z', last_login_at: null }

export const DOC = {
  id: 'd1',
  filename: 'handbook.md',
  title: 'Handbook',
  source_format: 'markdown',
  content_type: 'text/markdown',
  file_size_bytes: 2048,
  status: 'ready',
  version: 1,
  chunk_count: 3,
  token_count: 120,
  metadata: {},
  chunker_version: 'v1',
  embedding_model: 'gemini-embedding-001',
  embedding_status: 'complete',
  embedded_chunk_count: 3,
  embedding_error: null,
  created_at: '2026-01-01T00:00:00Z',
  updated_at: '2026-01-01T00:00:00Z',
  indexed_at: '2026-01-01T00:00:00Z',
}

export const CITATION = {
  source_id: 'S1',
  chunk_id: 'c1',
  document_id: 'd1',
  document_title: 'Handbook',
  heading_path: ['Handbook', 'Leave'],
  page_start: 2,
  page_end: 3,
  snippet: 'Employees get 25 days of paid annual leave per year.',
}
