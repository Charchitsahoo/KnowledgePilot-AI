import type { DocumentItem } from '../api/types'

/** Optional multi-select that restricts a question or task to some documents. */
export function DocumentPicker({
  documents,
  selected,
  onChange,
  label = 'Limit to documents',
}: {
  documents: DocumentItem[]
  selected: string[]
  onChange: (ids: string[]) => void
  label?: string
}) {
  if (!documents.length) return null
  const toggle = (id: string) =>
    onChange(selected.includes(id) ? selected.filter((s) => s !== id) : [...selected, id])
  return (
    <fieldset>
      <legend className="mb-1.5 text-xs font-semibold tracking-wide text-slate-500 uppercase">
        {label} {selected.length > 0 && <span className="text-indigo-600">({selected.length})</span>}
      </legend>
      <div className="flex max-h-28 flex-wrap gap-1.5 overflow-y-auto">
        {documents.map((d) => {
          const on = selected.includes(d.id)
          return (
            <button
              key={d.id}
              type="button"
              aria-pressed={on}
              onClick={() => toggle(d.id)}
              className={`max-w-56 truncate rounded-full border px-2.5 py-1 text-xs ${on ? 'border-indigo-300 bg-indigo-50 text-indigo-700' : 'border-slate-200 bg-white text-slate-600 hover:bg-slate-50'}`}
              title={d.filename}
            >
              {d.title || d.filename}
            </button>
          )
        })}
      </div>
    </fieldset>
  )
}
