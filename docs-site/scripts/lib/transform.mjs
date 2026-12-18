/**
 * Pure Markdown transforms that turn a source document (docs/*.md or a guide chapter)
 * into a Starlight page. No file system access here; scripts/sync-content.mjs
 * supplies the link resolver. Tests: scripts/transform.test.mjs.
 */
import { plainHeading } from './anchors.mjs'

/**
 * Callout labels of the guide (frontend/src/content/guide.test.ts) and the Starlight
 * aside each one becomes. The label stays the aside's title.
 */
export const CALLOUTS = {
  'Tip:': 'tip',
  'Warning:': 'caution',
  'Note:': 'note',
  'Technical detail:': 'note',
  'İpucu:': 'tip',
  'Dikkat:': 'caution',
  'Not:': 'note',
  'Teknik ayrıntı:': 'note',
}

const FENCE_OPEN = /^\s*(`{3,}|~{3,})/

/**
 * Applies `transform` to the prose of a Markdown document and leaves fenced code blocks
 * as they are. `transform` gets and returns a block of whole lines.
 */
export function mapProse(markdown, transform) {
  const out = []
  let prose = []
  let fence = null
  const flush = () => {
    if (prose.length) out.push(transform(prose.join('\n')))
    prose = []
  }
  for (const line of markdown.split('\n')) {
    if (fence) {
      out.push(line)
      const close = new RegExp(`^\\s*${fence[0] === '`' ? '`' : '~'}{${fence.length},}\\s*$`)
      if (close.test(line)) fence = null
      continue
    }
    const open = FENCE_OPEN.exec(line)
    if (open) {
      flush()
      fence = open[1]
      out.push(line)
      continue
    }
    prose.push(line)
  }
  flush()
  return out.join('\n')
}

/**
 * Takes the first `# H1` off the document. Returns its plain text as `title` (null if
 * the document does not start with one) and the rest as `body`.
 */
export function splitTitle(markdown) {
  const lines = markdown.replace(/\r\n?/g, '\n').split('\n')
  const first = lines.findIndex((line) => line.trim() !== '')
  const match = first === -1 ? null : /^#\s+(.+?)\s*#*\s*$/.exec(lines[first])
  if (!match) return { title: null, body: lines.join('\n') }
  return {
    title: plainHeading(match[1]),
    body: lines
      .slice(first + 1)
      .join('\n')
      .replace(/^\s*\n/, ''),
  }
}

/**
 * Drops the language switch line that bilingual documents carry under their title
 * (`[Türkçe](install.tr.md)`, `[English](install.md)`): the site has a language picker.
 */
export function dropLanguageSwitch(body) {
  return body
    .replace(/^\[(?:Türkçe|English)\]\([^)\s]+\)[ \t]*\n(?:[ \t]*\n)*/m, '')
    .replace(/^\s*\n/, '')
}

/**
 * Turns guide callouts (`> **Tip:** …`, a whole blockquote) into Starlight asides
 * (`:::tip[Tip]`). Other blockquotes stay blockquotes. Call through `mapProse`.
 */
export function convertCallouts(prose) {
  const lines = prose.split('\n')
  const out = []
  for (let i = 0; i < lines.length; i += 1) {
    const match = /^>\s?\*\*([^*]+)\*\*[ \t]*(.*)$/.exec(lines[i])
    const variant = match && CALLOUTS[match[1]]
    if (!variant) {
      out.push(lines[i])
      continue
    }
    let end = i + 1
    while (end < lines.length && lines[end].startsWith('>')) end += 1
    const content = [match[2], ...lines.slice(i + 1, end).map((line) => line.replace(/^> ?/, ''))]
    while (content.length && content[0].trim() === '') content.shift()
    while (content.length && content.at(-1).trim() === '') content.pop()
    if (out.length && out.at(-1).trim() !== '') out.push('')
    out.push(`:::${variant}[${match[1].replace(/:$/, '')}]`, ...content, ':::')
    if (end < lines.length && lines[end].trim() !== '') out.push('')
    i = end - 1
  }
  return out.join('\n')
}

// Inline code, kept out of the link rewrite. A code span does not cross a blank line.
const CODE_SPAN = /(`+)(?!`)(?:(?!\n[ \t]*\n)[\s\S])*?[^`]\1(?!`)/g
// [text](target "title"); the text may hold one level of brackets and line breaks.
const LINK =
  /(!?)\[((?:[^[\]\n]|\n(?![ \t]*\n)|\[[^[\]\n]*\])*)\]\(\s*([^()\s]+(?:\([^()\s]*\))?)(\s+"[^"]*")?\s*\)/g

/**
 * Rewrites the targets of inline links in prose. `resolve(target)` returns
 * `{ href }` to point the link elsewhere, `{ unlink: true }` to keep only its text,
 * or null to leave it alone. Images and links inside inline code are not touched.
 * Call through `mapProse`.
 */
export function rewriteLinks(prose, resolve) {
  const spans = []
  const masked = prose.replace(CODE_SPAN, (span) => {
    spans.push(span)
    return `\u0000${spans.length - 1}\u0000`
  })
  const rewritten = masked.replace(LINK, (whole, bang, text, target, title = '') => {
    if (bang) return whole
    const result = resolve(target)
    if (!result) return whole
    if (result.unlink) return text
    return `[${text}](${result.href}${title})`
  })
  return rewritten.replace(/\u0000(\d+)\u0000/g, (_, index) => spans[Number(index)])
}

/** A YAML mapping (block style). Strings are written as JSON strings, which YAML reads. */
export function toYaml(value, indent = '') {
  const present = (item) =>
    item !== undefined &&
    item !== null &&
    (typeof item !== 'object' || Object.values(item).some(present))
  return Object.entries(value)
    .filter(([, item]) => present(item))
    .map(([key, item]) => {
      if (typeof item === 'object') return `${indent}${key}:\n${toYaml(item, `${indent}  `)}`
      const scalar = typeof item === 'string' ? JSON.stringify(item) : String(item)
      return `${indent}${key}: ${scalar}`
    })
    .join('\n')
}

/**
 * Full transform of one source document into a Starlight page.
 *
 * page: { source, title?, description?, sidebar?, editUrl? }; `title` overrides the H1.
 * resolve: link resolver, see `rewriteLinks`.
 * Returns { content, title } (title is null if the document had no H1 and none was given).
 */
export function transformPage(markdown, page, resolve) {
  const { title: h1, body } = splitTitle(markdown)
  const title = page.title ?? h1
  let text = dropLanguageSwitch(body)
  text = mapProse(text, convertCallouts)
  text = mapProse(text, (prose) => rewriteLinks(prose, resolve))
  const frontmatter = toYaml({
    title: title ?? page.fallbackTitle,
    description: page.description || undefined,
    sidebar: page.sidebar,
    editUrl: page.editUrl,
  })
  const header = `# Generated from ${page.source} by docs-site/scripts/sync-content.mjs. Edit the source.`
  return {
    title,
    content: `---\n${header}\n${frontmatter}\n---\n\n${text.trim()}\n`,
  }
}
