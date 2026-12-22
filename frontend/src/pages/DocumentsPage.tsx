import { useRef, useState, type DragEvent } from 'react'
import { ApiError, api, errorMessage } from '../api/client'
import type { DocumentItem } from '../api/types'
import { Alert } from '../components/Alert'
import { Spinner } from '../components/Spinner'
import { ACCEPTED_EXTENSIONS, MAX_UPLOAD_BYTES, checkFile, formatBytes, formatDate } from '../lib/format'
import { useDocuments } from '../lib/useDocuments'

type Notice = { kind: 'error' | 'success' | 'warning'; text: string }

const EMBED_LABEL: Record<DocumentItem['embedding_status'], { text: string; cls: string }> = {
  complete: { text: 'Searchable', cls: 'bg-emerald-50 text-emerald-700' },
  partial: { text: 'Partly embedded', cls: 'bg-amber-50 text-amber-800' },
  pending: { text: 'Keyword only', cls: 'bg-slate-100 text-slate-600' },
  failed: { text: 'Embedding failed', cls: 'bg-red-50 text-red-700' },
}

export function DocumentsPage() {
  const { documents, setDocuments, loading, error, refresh } = useDocuments()
  const [uploading, setUploading] = useState<string | null>(null)
  const [busyId, setBusyId] = useState<string | null>(null)
  const [notices, setNotices] = useState<Notice[]>([])
  const [dragging, setDragging] = useState(false)
  const input = useRef<HTMLInputElement>(null)

  async function upload(files: FileList | File[]) {
    const out: Notice[] = []
    for (const file of Array.from(files)) {
      const problem = checkFile(file)
      if (problem) {
        out.push({ kind: 'error', text: problem })
        continue
      }
      setUploading(file.name)
      try {
        const doc = await api.uploadDocument(file)
        setDocuments((prev) => [doc, ...prev.filter((d) => d.id !== doc.id)])
        out.push(
          doc.embedding_status === 'complete'
            ? { kind: 'success', text: `${file.name}: ready (${doc.chunk_count} chunks)` }
            : { kind: 'warning', text: `${file.name}: stored, semantic search ${doc.embedding_status}` },
        )
      } catch (err) {
        const dup = err instanceof ApiError && err.status === 409
        out.push({ kind: dup ? 'warning' : 'error', text: `${file.name}: ${dup ? 'already uploaded' : errorMessage(err)}` })
      }
    }
    setUploading(null)
    setNotices(out)
    if (input.current) input.current.value = ''
  }

  async function act(doc: DocumentItem, action: 'embed' | 'reindex' | 'delete' | 'download') {
    if (action === 'delete' && !window.confirm(`Delete “${doc.title || doc.filename}”? This cannot be undone.`)) return
    setBusyId(doc.id)
    try {
      if (action === 'download') {
        const url = URL.createObjectURL(await api.downloadDocument(doc.id))
        const a = document.createElement('a')
        a.href = url
        a.download = doc.filename
        a.click()
        setTimeout(() => URL.revokeObjectURL(url), 10_000)
      } else if (action === 'delete') {
        await api.deleteDocument(doc.id)
        setDocuments((prev) => prev.filter((d) => d.id !== doc.id))
      } else {
        const updated = await (action === 'embed' ? api.embedDocument(doc.id) : api.reindexDocument(doc.id))
        setDocuments((prev) => prev.map((d) => (d.id === doc.id ? updated : d)))
      }
    } catch (err) {
      setNotices([{ kind: 'error', text: errorMessage(err) }])
      if (err instanceof ApiError && err.status === 404) void refresh()
    } finally {
      setBusyId(null)
    }
  }

  function onDrop(e: DragEvent) {
    e.preventDefault()
    setDragging(false)
    if (!uploading && e.dataTransfer.files.length) void upload(e.dataTransfer.files)
  }

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-semibold">Documents</h1>
        <p className="text-sm text-slate-500">Upload files to build your private knowledge base.</p>
      </div>

      <div
        onDragOver={(e) => {
          e.preventDefault()
          setDragging(true)
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        className={`card flex flex-col items-center gap-3 border-2 border-dashed p-8 text-center transition ${dragging ? 'border-indigo-400 bg-indigo-50/50' : 'border-slate-300'}`}
      >
        {uploading ? (
          <Spinner label={`Processing ${uploading}…`} />
        ) : (
          <>
            <p className="text-sm text-slate-600">Drag files here, or</p>
            <button type="button" className="btn-primary" onClick={() => input.current?.click()}>
              Choose files
            </button>
            <p className="text-xs text-slate-500">
              {ACCEPTED_EXTENSIONS.join(', ')} · up to {formatBytes(MAX_UPLOAD_BYTES)} each
            </p>
            <p className="text-xs text-slate-500">Scanned PDFs and images are read with OCR.</p>
          </>
        )}
        <input
          ref={input}
          type="file"
          multiple
          hidden
          accept={ACCEPTED_EXTENSIONS.join(',')}
          data-testid="file-input"
          onChange={(e) => e.target.files && void upload(e.target.files)}
        />
      </div>

      {notices.length > 0 && (
        <div className="space-y-2">
          {notices.map((n, i) => (
            <Alert key={i} kind={n.kind}>
              {n.text}
            </Alert>
          ))}
        </div>
      )}
      {error && <Alert kind="error">{error}</Alert>}

      {loading ? (
        <Spinner />
      ) : documents.length === 0 ? (
        <div className="card p-8 text-center text-sm text-slate-500">No documents yet. Upload one to get started.</div>
      ) : (
        <ul className="card divide-y divide-slate-100">
          {documents.map((d) => {
            const embed = EMBED_LABEL[d.embedding_status]
            return (
              <li key={d.id} className="flex flex-wrap items-center gap-x-4 gap-y-2 px-4 py-3">
                <div className="min-w-0 flex-1">
                  <p className="truncate font-medium" title={d.filename}>
                    {d.title || d.filename}
                  </p>
                  <p className="text-xs text-slate-500">
                    {d.source_format?.toUpperCase()}
                    {d.metadata.ocr ? ' (OCR)' : ''} · {formatBytes(d.file_size_bytes)} · {d.chunk_count} chunks ·{' '}
                    {formatDate(d.created_at)}
                  </p>
                </div>
                <span className={`rounded-full px-2 py-0.5 text-xs font-medium ${embed.cls}`} title={d.embedding_error ?? ''}>
                  {embed.text}
                </span>
                <div className="flex gap-1">
                  {d.has_original && (
                    <button
                      className="btn-ghost px-2 py-1 text-xs"
                      disabled={busyId === d.id}
                      onClick={() => act(d, 'download')}
                      aria-label={`Download ${d.filename}`}
                    >
                      Download
                    </button>
                  )}
                  {d.embedding_status !== 'complete' && (
                    <button className="btn-ghost px-2 py-1 text-xs" disabled={busyId === d.id} onClick={() => act(d, 'embed')}>
                      Embed
                    </button>
                  )}
                  <button className="btn-ghost px-2 py-1 text-xs" disabled={busyId === d.id} onClick={() => act(d, 'reindex')}>
                    Re-index
                  </button>
                  <button
                    className="btn-ghost px-2 py-1 text-xs text-red-600 hover:bg-red-50"
                    disabled={busyId === d.id}
                    onClick={() => act(d, 'delete')}
                    aria-label={`Delete ${d.title || d.filename}`}
                  >
                    Delete
                  </button>
                </div>
              </li>
            )
          })}
        </ul>
      )}
    </div>
  )
}
