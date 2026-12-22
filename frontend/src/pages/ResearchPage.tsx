import { useEffect, useState, type FormEvent } from 'react'
import { api, errorMessage } from '../api/client'
import type { AgentRun, AgentRunSummary, QuizQuestion, TaskType } from '../api/types'
import { Alert } from '../components/Alert'
import { DocumentPicker } from '../components/DocumentPicker'
import { Markdown } from '../components/Markdown'
import { Sources } from '../components/Sources'
import { Spinner } from '../components/Spinner'
import { formatDate } from '../lib/format'
import { useDocuments } from '../lib/useDocuments'

const TASKS: { type: TaskType; label: string; hint: string; placeholder: string }[] = [
  { type: 'answer', label: 'Research', hint: 'Multi-step search and a cited answer', placeholder: 'What does our policy say about…?' },
  { type: 'compare', label: 'Compare', hint: 'Pick 2 or more documents', placeholder: 'Compare how they handle…' },
  { type: 'summarize', label: 'Summarize', hint: 'Pick documents, or describe a topic', placeholder: 'Summarize the key points' },
  { type: 'quiz', label: 'Quiz', hint: 'Multiple-choice questions with answers', placeholder: 'Quiz me on…' },
  { type: 'gaps', label: 'Find gaps', hint: 'What is missing or unclear', placeholder: 'What is missing about…?' },
]

const STOP_REASONS: Record<string, string> = {
  planner_finished: 'enough evidence gathered',
  max_steps: 'step limit reached',
  gemini_budget: 'AI call budget reached',
  timeout: 'time limit reached',
  repeated_calls: 'stopped repeated searches',
  invalid_calls: 'stopped invalid tool calls',
  no_new_evidence: 'no new evidence found',
  evidence_limit: 'evidence limit reached',
  gap_filled: 'filled gaps with extra evidence',
  planner_disabled: 'planner disabled',
  planner_error: 'planner unavailable',
}

export function Quiz({ questions }: { questions: QuizQuestion[] }) {
  const [picked, setPicked] = useState<Record<number, string>>({})
  const answered = Object.keys(picked).length
  const correct = questions.filter((q, i) => picked[i] === q.answer).length
  return (
    <div className="space-y-4">
      {questions.map((q, i) => {
        const choice = picked[i]
        return (
          <fieldset key={i} className="rounded-lg border border-slate-200 p-3">
            <legend className="px-1 font-medium">
              {i + 1}. {q.question}
            </legend>
            <div className="mt-2 grid gap-1.5">
              {q.options.map((o) => {
                const state = choice == null ? '' : o === q.answer ? 'correct' : o === choice ? 'wrong' : ''
                return (
                  <button
                    key={o}
                    type="button"
                    disabled={choice != null}
                    onClick={() => setPicked((p) => ({ ...p, [i]: o }))}
                    className={`rounded-md border px-3 py-1.5 text-left text-sm ${
                      state === 'correct'
                        ? 'border-emerald-300 bg-emerald-50'
                        : state === 'wrong'
                          ? 'border-red-300 bg-red-50'
                          : 'border-slate-200 hover:bg-slate-50'
                    }`}
                  >
                    {o}
                  </button>
                )
              })}
            </div>
            {choice != null && (
              <p className="mt-2 text-sm text-slate-600">
                {choice === q.answer ? '✓ Correct. ' : `✗ Answer: ${q.answer}. `}
                {q.explanation} <span className="text-indigo-700">{q.citations.map((c) => `[${c}]`).join('')}</span>
              </p>
            )}
          </fieldset>
        )
      })}
      {answered > 0 && (
        <p className="text-sm font-medium" role="status">
          Score: {correct} / {answered} answered ({questions.length} total)
        </p>
      )}
    </div>
  )
}

export function RunResult({ run }: { run: AgentRun }) {
  const [active, setActive] = useState<string | null>(null)
  return (
    <article className="card space-y-4 p-5">
      <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500">
        <span
          className={`rounded-full px-2 py-0.5 font-medium ${run.status === 'completed' ? 'bg-emerald-50 text-emerald-700' : 'bg-amber-50 text-amber-800'}`}
        >
          {run.status === 'completed' ? 'Completed' : 'Partial'}
        </span>
        <span>{STOP_REASONS[run.stop_reason] ?? run.stop_reason}</span>
        <span>· {run.steps.filter((s) => s.executed).length} steps</span>
        <span>· {run.gemini_calls} AI calls</span>
        <span>· {(run.duration_ms / 1000).toFixed(1)} s</span>
      </div>
      {run.insufficient_evidence && (
        <Alert kind="warning">The documents do not contain enough evidence to fully complete this task.</Alert>
      )}
      <Markdown text={run.answer} onCite={setActive} />
      {run.questions.length > 0 && <Quiz questions={run.questions} />}
      {run.missing_information.length > 0 && (
        <div>
          <p className="mb-1 text-xs font-semibold tracking-wide text-slate-500 uppercase">Missing information</p>
          <ul className="list-disc space-y-0.5 pl-5 text-sm text-slate-700">
            {run.missing_information.map((m) => (
              <li key={m}>{m}</li>
            ))}
          </ul>
        </div>
      )}
      {(run.warnings.length > 0 || run.degraded) && (
        <ul className="space-y-1 text-xs text-amber-700">
          {run.degraded && <li>Semantic search was unavailable for part of this run; keyword search was used.</li>}
          {run.warnings.map((w) => (
            <li key={w}>⚠ {w}</li>
          ))}
        </ul>
      )}
      <Sources citations={run.citations} active={active} />
      <details className="text-sm">
        <summary className="cursor-pointer text-slate-500 select-none">How the agent worked ({run.steps.length} steps)</summary>
        <ol className="mt-2 space-y-1.5">
          {run.steps.map((s) => (
            <li key={s.step} className="rounded-md bg-slate-50 px-3 py-2">
              <span className="font-mono text-xs text-indigo-700">{s.tool}</span>{' '}
              <span className="text-xs text-slate-500">({s.source})</span>
              {typeof s.args.query === 'string' && <span className="ml-1 text-slate-700">“{s.args.query}”</span>}
              {typeof s.args.aspect === 'string' && <span className="ml-1 text-slate-700">“{s.args.aspect}”</span>}
              <span className="ml-2 text-xs text-slate-500">
                {s.executed ? `+${s.new_evidence} evidence` : 'not executed'}
                {s.note ? ` · ${s.note}` : ''}
              </span>
            </li>
          ))}
        </ol>
      </details>
    </article>
  )
}

export function ResearchPage() {
  const { documents } = useDocuments()
  const [taskType, setTaskType] = useState<TaskType>('answer')
  const [task, setTask] = useState('')
  const [scope, setScope] = useState<string[]>([])
  const [numQuestions, setNumQuestions] = useState(5)
  const [run, setRun] = useState<AgentRun | null>(null)
  const [history, setHistory] = useState<AgentRunSummary[]>([])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    api.listRuns().then(setHistory).catch(() => undefined)
  }, [])

  const meta = TASKS.find((t) => t.type === taskType)!
  const needsTwo = taskType === 'compare' && scope.length < 2

  async function submit(e: FormEvent) {
    e.preventDefault()
    const text = task.trim() || (taskType === 'summarize' ? 'Summarize the key points' : '')
    if (!text || busy || needsTwo) return
    setBusy(true)
    setError(null)
    try {
      const result = await api.runAgent(text, taskType, scope, numQuestions)
      setRun(result)
      setHistory((h) => [
        {
          id: result.run_id,
          task_type: result.task_type,
          task: text,
          status: result.status,
          stop_reason: result.stop_reason,
          gemini_calls: result.gemini_calls,
          duration_ms: result.duration_ms,
          created_at: result.created_at,
        },
        ...h,
      ])
    } catch (err) {
      setError(errorMessage(err))
    } finally {
      setBusy(false)
    }
  }

  async function open(id: string) {
    setError(null)
    try {
      setRun(await api.getRun(id))
    } catch (err) {
      setError(errorMessage(err))
    }
  }

  return (
    <div className="grid gap-6 lg:grid-cols-[1fr_16rem]">
      <div className="space-y-5">
        <div>
          <h1 className="text-xl font-semibold">Research agent</h1>
          <p className="text-sm text-slate-500">
            Runs a few bounded search steps over your documents, then writes a cited result.
          </p>
        </div>
        <form onSubmit={submit} className="card space-y-4 p-4">
          <div role="radiogroup" aria-label="Task type" className="flex flex-wrap gap-1.5">
            {TASKS.map((t) => (
              <button
                key={t.type}
                type="button"
                role="radio"
                aria-checked={taskType === t.type}
                onClick={() => setTaskType(t.type)}
                className={`rounded-lg border px-3 py-1.5 text-sm ${taskType === t.type ? 'border-indigo-300 bg-indigo-50 text-indigo-700' : 'border-slate-200 text-slate-600 hover:bg-slate-50'}`}
              >
                {t.label}
              </button>
            ))}
          </div>
          <p className="text-xs text-slate-500">{meta.hint}</p>
          <label className="block">
            <span className="sr-only">Task</span>
            <textarea
              className="input resize-y"
              rows={3}
              maxLength={2000}
              placeholder={meta.placeholder}
              value={task}
              onChange={(e) => setTask(e.target.value)}
            />
          </label>
          <DocumentPicker
            documents={documents}
            selected={scope}
            onChange={setScope}
            label={taskType === 'compare' ? 'Documents to compare' : 'Limit to documents'}
          />
          <div className="flex flex-wrap items-center gap-3">
            {taskType === 'quiz' && (
              <label className="flex items-center gap-2 text-sm">
                Questions
                <input
                  type="number"
                  min={1}
                  max={10}
                  className="input w-20"
                  value={numQuestions}
                  onChange={(e) => setNumQuestions(Math.min(10, Math.max(1, Number(e.target.value) || 1)))}
                />
              </label>
            )}
            <button
              type="submit"
              className="btn-primary ml-auto"
              disabled={busy || needsTwo || (!task.trim() && taskType !== 'summarize')}
            >
              {busy ? 'Working…' : 'Run'}
            </button>
          </div>
          {needsTwo && <p className="text-xs text-amber-700">Select at least two documents to compare.</p>}
        </form>
        {error && <Alert kind="error">{error}</Alert>}
        {busy && <Spinner label="The agent is researching (this can take up to a minute)…" />}
        {run && !busy && <RunResult run={run} />}
      </div>

      <aside>
        <p className="mb-2 text-xs font-semibold tracking-wide text-slate-500 uppercase">Recent runs</p>
        {history.length === 0 ? (
          <p className="text-sm text-slate-400">No runs yet.</p>
        ) : (
          <ul className="space-y-1">
            {history.map((h) => (
              <li key={h.id}>
                <button
                  onClick={() => open(h.id)}
                  className={`w-full rounded-md px-2.5 py-1.5 text-left text-sm hover:bg-slate-100 ${run?.run_id === h.id ? 'bg-indigo-50' : ''}`}
                >
                  <span className="block truncate">{h.task}</span>
                  <span className="text-xs text-slate-500">
                    {TASKS.find((t) => t.type === h.task_type)?.label} · {formatDate(h.created_at)}
                  </span>
                </button>
              </li>
            ))}
          </ul>
        )}
      </aside>
    </div>
  )
}
