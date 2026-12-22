import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router'
import { describe, expect, it, vi } from 'vitest'
import { tokenStore } from '../api/client'
import { App } from '../App'
import { AuthProvider } from '../auth/AuthProvider'
import { Quiz } from '../pages/ResearchPage'
import { CITATION, DOC, USER, mockApi } from './mockApi'

function renderApp(path: string) {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <AuthProvider>
        <App />
      </AuthProvider>
    </MemoryRouter>,
  )
}

const signedIn = {
  'GET /api/v1/auth/me': () => ({ body: USER }),
  'GET /api/v1/documents': () => ({ body: { items: [DOC], total: 1, limit: 100, offset: 0 } }),
  'GET /api/v1/conversations': () => ({ body: [] }),
  'GET /api/v1/agent/runs': () => ({ body: [] }),
}

describe('auth', () => {
  it('redirects to login when signed out', async () => {
    mockApi({})
    renderApp('/')
    expect(await screen.findByRole('heading', { name: /sign in/i })).toBeInTheDocument()
  })

  it('validates password length on register', async () => {
    const { calls } = mockApi({})
    renderApp('/register')
    await userEvent.type(screen.getByLabelText('Email'), 'a@example.com')
    await userEvent.type(screen.getByLabelText('Password'), 'short')
    await userEvent.click(screen.getByRole('button', { name: 'Create account' }))
    expect(screen.getByRole('alert')).toHaveTextContent('at least 10 characters')
    expect(calls).toHaveLength(0)
  })

  it('signs in and shows documents', async () => {
    mockApi({
      ...signedIn,
      'POST /api/v1/auth/login': () => ({ body: { access_token: 'tok', token_type: 'bearer', expires_in: 3600 } }),
    })
    renderApp('/login')
    await userEvent.type(screen.getByLabelText('Email'), 'a@example.com')
    await userEvent.type(screen.getByLabelText('Password'), 'long-password-1')
    await userEvent.click(screen.getByRole('button', { name: 'Sign in' }))
    expect(await screen.findByText('Handbook')).toBeInTheDocument()
    expect(screen.getByText('Searchable')).toBeInTheDocument()
    expect(tokenStore.get()).toBe('tok')
  })

  it('shows the server error on failed login', async () => {
    mockApi({
      'POST /api/v1/auth/login': () => ({ status: 401, body: { error: { code: 'invalid_credentials', message: 'Invalid email or password' } } }),
    })
    renderApp('/login')
    await userEvent.type(screen.getByLabelText('Email'), 'a@example.com')
    await userEvent.type(screen.getByLabelText('Password'), 'wrong-password')
    await userEvent.click(screen.getByRole('button', { name: 'Sign in' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('Invalid email or password')
  })
})

describe('documents', () => {
  it('uploads a file and reports duplicates and invalid types', async () => {
    tokenStore.set('tok')
    let n = 0
    mockApi({
      ...signedIn,
      'POST /api/v1/documents': () =>
        ++n === 1
          ? { status: 201, body: { ...DOC, id: 'd2', title: 'Policy', chunk_count: 5 } }
          : { status: 409, body: { error: { code: 'duplicate_document', message: 'dup' } } },
    })
    renderApp('/')
    await screen.findByText('Handbook')
    const input = screen.getByTestId('file-input')
    await userEvent.upload(input, [new File(['a'], 'policy.md'), new File(['b'], 'again.md')])
    expect(await screen.findByText('policy.md: ready (5 chunks)')).toBeInTheDocument()
    expect(screen.getByText('again.md: already uploaded')).toBeInTheDocument()
    expect(screen.getByText('Policy')).toBeInTheDocument()
  })

  it('marks OCR documents and downloads the stored original with the token', async () => {
    tokenStore.set('tok')
    const scan = { ...DOC, id: 'd3', title: 'Receipt', filename: 'receipt.png', source_format: 'image', has_original: true, metadata: { ocr: { pages: 1 } } }
    const { calls } = mockApi({
      ...signedIn,
      'GET /api/v1/documents': () => ({ body: { items: [scan, DOC], total: 2, limit: 100, offset: 0 } }),
      'GET /api/v1/documents/d3/file': () => ({ body: 'png-bytes' }),
    })
    const createUrl = vi.fn(() => 'blob:x')
    vi.stubGlobal('URL', Object.assign(URL, { createObjectURL: createUrl, revokeObjectURL: vi.fn() }))
    const click = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {})
    renderApp('/')
    expect(await screen.findByText(/IMAGE \(OCR\)/)).toBeInTheDocument()
    expect(screen.getAllByRole('button', { name: /^Download/ })).toHaveLength(1) // only stored files
    await userEvent.click(screen.getByRole('button', { name: 'Download receipt.png' }))
    await waitFor(() => expect(click).toHaveBeenCalled())
    const call = calls.find((c) => c.path === '/api/v1/documents/d3/file')!
    expect(new Headers(call.init.headers).get('Authorization')).toBe('Bearer tok')
    expect(createUrl).toHaveBeenCalledOnce()
    click.mockRestore()
  })
})

describe('chat', () => {
  it('asks a question and shows a cited answer', async () => {
    tokenStore.set('tok')
    const { calls } = mockApi({
      ...signedIn,
      'POST /api/v1/chat': () => ({
        body: {
          conversation_id: 'conv1',
          message_id: 'm2',
          answer: 'Employees get **25 days** of leave [S1].',
          citations: [CITATION],
          insufficient_evidence: false,
          grounding_score: 1,
          warnings: [],
          retrieval: { mode_used: 'hybrid', degraded: false, semantic_candidates: 3, keyword_candidates: 2, sources_in_context: 1, best_similarity: 0.8, notes: [] },
        },
      }),
    })
    renderApp('/chat')
    await userEvent.type(await screen.findByLabelText('Question'), 'How much leave?{Enter}')
    expect(await screen.findByText('25 days')).toBeInTheDocument()
    expect(screen.getByText('How much leave?')).toBeInTheDocument()
    expect(screen.getByText(/pp\. 2–3/)).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'Show source S1' }))
    const post = calls.find((c) => c.method === 'POST')!
    expect(JSON.parse(String(post.init.body))).toEqual({ question: 'How much leave?' })
  })

  it('shows the not-enough-evidence state', async () => {
    tokenStore.set('tok')
    mockApi({
      ...signedIn,
      'POST /api/v1/chat': () => ({
        body: {
          conversation_id: 'conv1', message_id: 'm2', answer: 'I could not find this in your documents.',
          citations: [], insufficient_evidence: true, grounding_score: null, warnings: [],
          retrieval: { mode_used: 'keyword', degraded: true, semantic_candidates: 0, keyword_candidates: 0, sources_in_context: 0, best_similarity: null, notes: [] },
        },
      }),
    })
    renderApp('/chat')
    await userEvent.type(await screen.findByLabelText('Question'), 'Unknown?{Enter}')
    expect(await screen.findByText(/Not enough evidence/)).toBeInTheDocument()
    expect(screen.getByText(/keyword search only/)).toBeInTheDocument()
  })

  it('restores the question when the request fails', async () => {
    tokenStore.set('tok')
    mockApi({ ...signedIn, 'POST /api/v1/chat': () => ({ status: 429, body: { error: { code: 'daily_quota_reached', message: 'x' } } }) })
    renderApp('/chat')
    const box = await screen.findByLabelText('Question')
    await userEvent.type(box, 'Hello?{Enter}')
    expect(await screen.findByRole('alert')).toHaveTextContent('today’s AI usage limit')
    expect(box).toHaveValue('Hello?')
  })
})

describe('research agent', () => {
  it('requires two documents to compare, then shows the result and steps', async () => {
    tokenStore.set('tok')
    const second = { ...DOC, id: 'd2', title: 'Expenses', filename: 'expenses.md' }
    const { calls } = mockApi({
      ...signedIn,
      'GET /api/v1/documents': () => ({ body: { items: [DOC, second], total: 2, limit: 100, offset: 0 } }),
      'POST /api/v1/agent/runs': () => ({
        status: 201,
        body: {
          run_id: 'r1', task_type: 'compare', status: 'completed', stop_reason: 'planner_finished',
          answer: 'Both cover time limits [S1].', citations: [CITATION], insufficient_evidence: false,
          missing_information: ['sick leave policy'], questions: [], grounding_score: 0.9, warnings: [],
          steps: [{ step: 1, source: 'initial', tool: 'compare_documents', args: { aspect: 'days' }, reason: '', executed: true, new_evidence: 4, note: '' }],
          gemini_calls: 2, degraded: false, duration_ms: 3200, created_at: '2026-01-01T00:00:00Z',
        },
      }),
    })
    renderApp('/research')
    await userEvent.click(await screen.findByRole('radio', { name: 'Compare' }))
    await userEvent.type(screen.getByPlaceholderText(/Compare how/), 'days')
    const run = screen.getByRole('button', { name: 'Run' })
    expect(run).toBeDisabled()
    await userEvent.click(await screen.findByRole('button', { name: 'Handbook' }))
    await userEvent.click(screen.getByRole('button', { name: 'Expenses' }))
    await userEvent.click(run)
    expect(await screen.findByText('sick leave policy')).toBeInTheDocument()
    expect(screen.getByText('compare_documents')).toBeInTheDocument()
    expect(screen.getByText(/enough evidence gathered/)).toBeInTheDocument()
    const post = calls.find((c) => c.method === 'POST')!
    expect(JSON.parse(String(post.init.body))).toEqual({ task: 'days', task_type: 'compare', document_ids: ['d1', 'd2'] })
  })

  it('scores quiz answers', async () => {
    render(
      <Quiz
        questions={[
          { question: 'Leave days?', options: ['10', '25'], answer: '25', explanation: 'Per handbook.', citations: ['S1'] },
          { question: 'Remote days?', options: ['2', '5'], answer: '2', explanation: '', citations: ['S2'] },
        ]}
      />,
    )
    await userEvent.click(screen.getByRole('button', { name: '25' }))
    const second = screen.getByRole('group', { name: /Remote days/ })
    await userEvent.click(within(second).getByRole('button', { name: '5' }))
    await waitFor(() => expect(screen.getByRole('status')).toHaveTextContent('Score: 1 / 2'))
    expect(screen.getByText(/Answer: 2/)).toBeInTheDocument()
  })
})
