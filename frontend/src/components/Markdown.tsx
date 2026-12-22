import { Fragment, type ReactNode } from 'react'
import { parseBlocks } from '../lib/markdown'

// Minimal, safe Markdown subset rendered as React elements (never raw HTML):
// headings, bullet/numbered lists, paragraphs, **bold**, *italic*, `code`, and [S1] citations.

const INLINE_RE = /(\*\*[^*]+\*\*|`[^`]+`|\*[^*\s][^*]*\*|\[S\d+\])/g

function inline(text: string, onCite?: (id: string) => void): ReactNode[] {
  return text.split(INLINE_RE).map((part, i) => {
    if (!part) return null
    const cite = /^\[(S\d+)\]$/.exec(part)
    if (cite) {
      const id = cite[1]!
      return (
        <button
          key={i}
          type="button"
          onClick={() => onCite?.(id)}
          className="mx-0.5 inline-flex items-center rounded bg-indigo-50 px-1.5 align-baseline text-xs font-semibold text-indigo-700 hover:bg-indigo-100"
          aria-label={`Show source ${id}`}
        >
          {id}
        </button>
      )
    }
    if (part.startsWith('**') && part.endsWith('**')) return <strong key={i}>{part.slice(2, -2)}</strong>
    if (part.startsWith('`') && part.endsWith('`'))
      return (
        <code key={i} className="rounded bg-slate-100 px-1 text-[0.9em]">
          {part.slice(1, -1)}
        </code>
      )
    if (part.startsWith('*') && part.endsWith('*') && part.length > 2) return <em key={i}>{part.slice(1, -1)}</em>
    return <Fragment key={i}>{part}</Fragment>
  })
}

export function Markdown({ text, onCite }: { text: string; onCite?: (id: string) => void }) {
  return (
    <div className="space-y-3 text-[0.95rem] leading-relaxed">
      {parseBlocks(text).map((b, i) => {
        if (b.kind === 'h')
          return (
            <p key={i} className={b.level <= 2 ? 'text-base font-semibold' : 'font-semibold'}>
              {inline(b.text, onCite)}
            </p>
          )
        if (b.kind === 'p') return <p key={i}>{inline(b.text, onCite)}</p>
        const List = b.kind === 'ul' ? 'ul' : 'ol'
        return (
          <List key={i} className={`space-y-1 pl-5 ${b.kind === 'ul' ? 'list-disc' : 'list-decimal'}`}>
            {b.items.map((it, j) => (
              <li key={j}>{inline(it, onCite)}</li>
            ))}
          </List>
        )
      })}
    </div>
  )
}
