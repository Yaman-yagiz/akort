/**
 * Pieces of the text where the search term occurs (case-insensitive).
 *
 * Log search and highlighting use the SAME rule: a line stays in the list
 * only if it contains a match to be marked.
 */
export interface TextPart {
  text: string
  match: boolean
}

function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
}

/** Regular expression of the search term; null if empty. */
export function searchPattern(needle: string): RegExp | null {
  const trimmed = needle.trim()
  return trimmed ? new RegExp(escapeRegExp(trimmed), 'giu') : null
}

export function matchesSearch(text: string, pattern: RegExp | null): boolean {
  if (!pattern) return true
  pattern.lastIndex = 0
  const found = pattern.test(text)
  pattern.lastIndex = 0
  return found
}

export function splitMatches(text: string, pattern: RegExp | null): TextPart[] {
  if (!pattern) return [{ text, match: false }]
  const parts: TextPart[] = []
  let cursor = 0
  for (const found of text.matchAll(pattern)) {
    const start = found.index ?? 0
    if (found[0].length === 0) continue
    if (start > cursor) parts.push({ text: text.slice(cursor, start), match: false })
    parts.push({ text: found[0], match: true })
    cursor = start + found[0].length
  }
  if (cursor < text.length) parts.push({ text: text.slice(cursor), match: false })
  return parts.length ? parts : [{ text, match: false }]
}
