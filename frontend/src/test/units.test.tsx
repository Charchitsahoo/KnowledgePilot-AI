import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import { ApiError, api, tokenStore } from '../api/client'
import { Markdown } from '../components/Markdown'
import { checkFile, pages } from '../lib/format'
import { parseBlocks } from '../lib/markdown'
import { mockApi } from './mockApi'

describe('markdown', () => {
  it('parses headings, lists and paragraphs', () => {
    expect(parseBlocks('## Title\n\nIntro line\ncontinues.\n\n- a\n- b\n1. one\n2. two')).toEqual([
      { kind: 'h', level: 2, text: 'Title' },
      { kind: 'p', text: 'Intro line continues.' },
      { kind: 'ul', items: ['a', 'b'] },
      { kind: 'ol', items: ['one', 'two'] },
    ])
  })

  it('renders citations as buttons and never injects HTML', async () => {
    const onCite = vi.fn()
    const { container } = render(
      <Markdown text={'Leave is **25 days** [S1]. <img src=x onerror="alert(1)"><script>x</script>'} onCite={onCite} />,
    )
    expect(container.querySelector('img')).toBeNull()
    expect(container.querySelector('script')).toBeNull()
    expect(screen.getByText(/<img src=x/)).toBeInTheDocument()
    expect(screen.getByText('25 days').tagName).toBe('STRONG')
    await userEvent.click(screen.getByRole('button', { name: 'Show source S1' }))
    expect(onCite).toHaveBeenCalledWith('S1')
  })
})

describe('format', () => {
  it('checks files before upload', () => {
    expect(checkFile(new File(['x'], 'a.pdf'))).toBeNull()
    expect(checkFile(new File(['x'], 'a.exe'))).toMatch(/unsupported/)
    expect(checkFile(new File([], 'a.txt'))).toMatch(/empty/)
    const big = new File(['x'], 'big.txt')
    Object.defineProperty(big, 'size', { value: 50 * 1024 * 1024 })
    expect(checkFile(big)).toMatch(/larger than/)
  })

  it('formats page ranges', () => {
    expect(pages(2, 3)).toBe('pp. 2–3')
    expect(pages(4, 4)).toBe('p. 4')
    expect(pages(null, null)).toBe('')
  })
})

describe('api client', () => {
  it('sends the bearer token and unpacks error envelopes', async () => {
    tokenStore.set('tok')
    const { calls } = mockApi({
      'GET /api/v1/auth/me': () => ({
        status: 429,
        body: { error: { code: 'rate_limited', message: 'Too many requests', request_id: 'r1' } },
        headers: { 'Retry-After': '7' },
      }),
    })
    const err = await api.me().catch((e: unknown) => e)
    expect(err).toBeInstanceOf(ApiError)
    expect(err).toMatchObject({ status: 429, code: 'rate_limited', requestId: 'r1', retryAfter: 7 })
    expect(new Headers(calls[0]!.init.headers).get('Authorization')).toBe('Bearer tok')
  })

  it('clears the token on 401', async () => {
    tokenStore.set('expired')
    mockApi({ 'GET /api/v1/auth/me': () => ({ status: 401, body: { error: { code: 'unauthorized', message: 'x' } } }) })
    await expect(api.me()).rejects.toBeInstanceOf(ApiError)
    expect(tokenStore.get()).toBeNull()
  })

  it('reports network failures in plain language', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('Failed to fetch')))
    await expect(api.listDocuments()).rejects.toMatchObject({ code: 'network_error' })
  })

  it('does not send credentials to login as a bearer token or in the URL', async () => {
    tokenStore.set('old')
    const { calls } = mockApi({ 'POST /api/v1/auth/login': () => ({ body: { access_token: 'new', token_type: 'bearer', expires_in: 60 } }) })
    await api.login('a@example.com', 'secret-password')
    expect(new Headers(calls[0]!.init.headers).get('Authorization')).toBeNull()
    expect(calls[0]!.path).toBe('/api/v1/auth/login')
    expect(JSON.parse(String(calls[0]!.init.body))).toEqual({ email: 'a@example.com', password: 'secret-password' })
  })
})
