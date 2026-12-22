// Line-based parser for the small Markdown subset the model is asked to produce.

export type Block =
  | { kind: 'h'; level: number; text: string }
  | { kind: 'ul' | 'ol'; items: string[] }
  | { kind: 'p'; text: string }

export function parseBlocks(src: string): Block[] {
  const blocks: Block[] = []
  let para: string[] = []
  const flush = () => {
    if (para.length) blocks.push({ kind: 'p', text: para.join(' ') })
    para = []
  }
  for (const raw of src.replace(/\r\n?/g, '\n').split('\n')) {
    const line = raw.trim()
    const h = /^(#{1,4})\s+(.*)$/.exec(line)
    const ul = /^[-*•]\s+(.*)$/.exec(line)
    const ol = /^\d+[.)]\s+(.*)$/.exec(line)
    if (!line) {
      flush()
    } else if (h) {
      flush()
      blocks.push({ kind: 'h', level: h[1]!.length, text: h[2]! })
    } else if (ul || ol) {
      flush()
      const kind = ul ? 'ul' : 'ol'
      const last = blocks.at(-1)
      const text = (ul ?? ol)![1]!
      if (last && last.kind === kind) last.items.push(text)
      else blocks.push({ kind, items: [text] })
    } else {
      para.push(line)
    }
  }
  flush()
  return blocks
}
