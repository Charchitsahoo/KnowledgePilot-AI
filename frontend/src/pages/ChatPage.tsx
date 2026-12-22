import { useCallback, useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from 'react'
import { useNavigate, useParams } from 'react-router'
import { api, errorMessage } from '../api/client'
import type { Citation, Conversation } from '../api/types'
import { Alert } from '../components/Alert'
import { DocumentPicker } from '../components/DocumentPicker'
import { Markdown } from '../components/Markdown'
import { Sources } from '../components/Sources'
import { Spinner } from '../components/Spinner'
import { useDocuments } from '../lib/useDocuments'

export interface Turn {
  id: string
  role: 'user' | 'assistant'
  content: string
  citations: Citation[]
  insufficient?: boolean
  grounding?: number | null
  warnings?: string[]
  degraded?: boolean
}

export function AssistantMessage({ turn }: { turn: Turn }) {
  const [active, setActive] = useState<string | null>(null)
  return (
    <div className="card p-4">
      {turn.insufficient && (
        <div className="mb-3">
          <Alert kind="warning">Not enough evidence in your documents to fully answer this.</Alert>
        </div>
      )}
      <Markdown text={turn.content} onCite={setActive} />
      {(turn.warnings?.length || turn.degraded) && (
        <ul className="mt-3 space-y-1 text-xs text-amber-700">
          {turn.degraded && <li>Semantic search was unavailable; results come from keyword search only.</li>}
          {turn.warnings?.map((w) => <li key={w}>⚠ {w}</li>)}
        </ul>
      )}
      <Sources citations={turn.citations} active={active} />
    </div>
  )
}

export function ChatPage() {
  const { conversationId } = useParams()
  const navigate = useNavigate()
  const { documents } = useDocuments()
  const [conversations, setConversations] = useState<Conversation[]>([])
  // Turns are stored with the conversation they belong to, so switching conversations
  // never shows stale messages and needs no synchronous reset.
  const key = conversationId ?? 'new'
  const [store, setStore] = useState<{ key: string; turns: Turn[] }>({ key: 'new', turns: [] })
  const turns = store.key === key ? store.turns : []
  const loadingHistory = conversationId !== undefined && store.key !== conversationId
  const [question, setQuestion] = useState('')
  const [scope, setScope] = useState<string[]>([])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const bottom = useRef<HTMLDivElement>(null)

  const loadConversations = useCallback(() => {
    api.listConversations().then(setConversations).catch(() => undefined)
  }, [])

  useEffect(loadConversations, [loadConversations])

  useEffect(() => {
    if (!conversationId || store.key === conversationId) return
    let cancelled = false
    api
      .messages(conversationId)
      .then((msgs) => {
        if (cancelled) return
        setStore({
          key: conversationId,
          turns: msgs
            .filter((m) => m.role !== 'tool')
            .map((m) => ({
              id: m.id,
              role: m.role as Turn['role'],
              content: m.content,
              citations: m.citations ?? [],
              insufficient: m.metadata.insufficient_evidence,
              grounding: m.metadata.grounding_score,
              warnings: m.metadata.warnings,
            })),
        })
      })
      .catch((err) => {
        if (cancelled) return
        setError(errorMessage(err))
        setStore({ key: conversationId, turns: [] })
      })
    return () => {
      cancelled = true
    }
  }, [conversationId, store.key])

  useEffect(() => {
    bottom.current?.scrollIntoView?.({ behavior: 'smooth' })
  }, [store, busy])

  async function ask(e?: FormEvent) {
    e?.preventDefault()
    const q = question.trim()
    if (!q || busy) return
    setError(null)
    setBusy(true)
    const userTurn: Turn = { id: `local-${Date.now()}`, role: 'user', content: q, citations: [] }
    const base = turns
    setStore({ key, turns: [...base, userTurn] })
    setQuestion('')
    try {
      const res = await api.chat(q, conversationId, scope)
      setStore({
        key: res.conversation_id,
        turns: [
          ...base,
          userTurn,
          {
          id: res.message_id,
          role: 'assistant',
          content: res.answer,
          citations: res.citations,
          insufficient: res.insufficient_evidence,
          grounding: res.grounding_score,
          warnings: res.warnings,
          degraded: res.retrieval.degraded,
          },
        ],
      })
      if (!conversationId) {
        navigate(`/chat/${res.conversation_id}`, { replace: true })
        loadConversations()
      }
    } catch (err) {
      setError(errorMessage(err))
      setStore({ key, turns: base })
      setQuestion(q)
    } finally {
      setBusy(false)
    }
  }

  function onKey(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      void ask()
    }
  }

  async function remove(id: string) {
    if (!window.confirm('Delete this conversation?')) return
    try {
      await api.deleteConversation(id)
      setConversations((c) => c.filter((x) => x.id !== id))
      if (id === conversationId) navigate('/chat')
    } catch (err) {
      setError(errorMessage(err))
    }
  }

  return (
    <div className="grid gap-6 md:grid-cols-[15rem_1fr]">
      <aside className="space-y-2">
        <button
          className="btn-secondary w-full"
          onClick={() => {
            setStore({ key: 'new', turns: [] })
            navigate('/chat')
          }}
        >
          + New conversation
        </button>
        <ul className="space-y-0.5" aria-label="Conversations">
          {conversations.map((c) => (
            <li key={c.id} className="group flex items-center">
              <button
                onClick={() => navigate(`/chat/${c.id}`)}
                className={`flex-1 truncate rounded-md px-2.5 py-1.5 text-left text-sm ${c.id === conversationId ? 'bg-indigo-50 text-indigo-700' : 'text-slate-600 hover:bg-slate-100'}`}
              >
                {c.title || 'Untitled'}
              </button>
              <button
                onClick={() => remove(c.id)}
                className="px-1.5 text-slate-400 opacity-0 group-hover:opacity-100 hover:text-red-600 focus:opacity-100"
                aria-label={`Delete conversation ${c.title ?? ''}`}
              >
                ×
              </button>
            </li>
          ))}
        </ul>
      </aside>

      <section className="flex min-h-[70vh] flex-col">
        <div className="flex-1 space-y-4">
          {loadingHistory && <Spinner />}
          {!loadingHistory && turns.length === 0 && (
            <div className="py-16 text-center">
              <h1 className="text-xl font-semibold">Ask your documents</h1>
              <p className="mt-1 text-sm text-slate-500">
                Answers use only your uploaded files and cite their sources. If the answer isn’t there, you’ll be told.
              </p>
            </div>
          )}
          {turns.map((t) =>
            t.role === 'user' ? (
              <div key={t.id} className="flex justify-end">
                <p className="max-w-[80%] rounded-2xl rounded-br-sm bg-indigo-600 px-4 py-2 whitespace-pre-wrap text-white">
                  {t.content}
                </p>
              </div>
            ) : (
              <AssistantMessage key={t.id} turn={t} />
            ),
          )}
          {busy && <Spinner label="Searching your documents…" />}
          <div ref={bottom} />
        </div>

        <form onSubmit={ask} className="sticky bottom-0 mt-6 space-y-3 bg-slate-50 pt-2 pb-2">
          {error && <Alert kind="error">{error}</Alert>}
          {!conversationId && <DocumentPicker documents={documents} selected={scope} onChange={setScope} />}
          <div className="card flex items-end gap-2 p-2">
            <label htmlFor="question" className="sr-only">
              Question
            </label>
            <textarea
              id="question"
              rows={2}
              maxLength={2000}
              className="flex-1 resize-none border-0 bg-transparent px-2 py-1.5 text-sm focus:outline-none"
              placeholder="Ask a question about your documents…"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              onKeyDown={onKey}
            />
            <button type="submit" className="btn-primary" disabled={busy || !question.trim()}>
              Ask
            </button>
          </div>
        </form>
      </section>
    </div>
  )
}
