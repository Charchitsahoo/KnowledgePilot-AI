export function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`
  return `${(n / (1024 * 1024)).toFixed(1)} MB`
}

export function formatDate(iso: string): string {
  const d = new Date(iso)
  return Number.isNaN(d.getTime()) ? '' : d.toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' })
}

export function pages(start: number | null, end: number | null): string {
  if (start == null) return ''
  return end != null && end !== start ? `pp. ${start}–${end}` : `p. ${start}`
}

export const ACCEPTED_EXTENSIONS = ['.pdf', '.docx', '.html', '.htm', '.md', '.markdown', '.txt', '.csv', '.png', '.jpg', '.jpeg', '.webp']

export const MAX_UPLOAD_BYTES = (Number(import.meta.env.VITE_MAX_UPLOAD_MB) || 10) * 1024 * 1024

/** Client-side pre-check only; the server is authoritative. Returns an error or null. */
export function checkFile(file: File): string | null {
  const dot = file.name.lastIndexOf('.')
  const ext = dot >= 0 ? file.name.slice(dot).toLowerCase() : ''
  if (!ACCEPTED_EXTENSIONS.includes(ext)) return `${file.name}: unsupported file type`
  if (file.size === 0) return `${file.name}: file is empty`
  if (file.size > MAX_UPLOAD_BYTES) return `${file.name}: larger than ${formatBytes(MAX_UPLOAD_BYTES)}`
  return null
}
