import { useEffect, useRef } from 'react'
import type { Citation } from '../api/types'
import { pages } from '../lib/format'

export function Sources({ citations, active }: { citations: Citation[]; active?: string | null }) {
  const refs = useRef<Record<string, HTMLLIElement | null>>({})
  useEffect(() => {
    if (active) refs.current[active]?.scrollIntoView?.({ behavior: 'smooth', block: 'nearest' })
  }, [active])

  if (!citations.length) return null
  return (
    <div className="mt-4 border-t border-slate-100 pt-3">
      <p className="mb-2 text-xs font-semibold tracking-wide text-slate-500 uppercase">Sources</p>
      <ol className="space-y-2">
        {citations.map((c) => (
          <li
            key={c.source_id}
            ref={(el) => {
              refs.current[c.source_id] = el
            }}
            className={`rounded-lg border p-2.5 text-sm transition ${active === c.source_id ? 'border-indigo-300 bg-indigo-50/60' : 'border-slate-200'}`}
          >
            <div className="flex flex-wrap items-baseline gap-x-2">
              <span className="font-semibold text-indigo-700">{c.source_id}</span>
              <span className="font-medium">{c.document_title}</span>
              {c.heading_path.length > 0 && <span className="text-slate-500">› {c.heading_path.join(' › ')}</span>}
              {c.page_start != null && <span className="text-slate-500">{pages(c.page_start, c.page_end)}</span>}
            </div>
            <p className="mt-1 line-clamp-3 text-slate-600">{c.snippet}</p>
          </li>
        ))}
      </ol>
    </div>
  )
}
