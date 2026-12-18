/**
 * Heading anchors of the in-app guide. The guide links to headings as
 * `/app/docs/<slug>#<anchor>` with anchors made by `headingSlug` and `HeadingSlugger`
 * in frontend/src/lib/docs.ts (Turkish letters folded to ASCII, duplicates numbered).
 * The site gives guide headings the same ids, so every existing link keeps working.
 * Keep this file in step with docs.ts; transform.test.mjs pins the examples that
 * frontend/src/lib/docs.test.ts uses.
 */
import { fileURLToPath } from 'node:url'

const TURKISH = {
  ç: 'c',
  ğ: 'g',
  ı: 'i',
  'i\u0307': 'i',
  ö: 'o',
  ş: 's',
  ü: 'u',
  â: 'a',
  î: 'i',
  û: 'u',
}

/** Anchor from heading text (same rule as `headingSlug` in docs.ts). */
export function headingSlug(text) {
  return text
    .replace(/İ/g, 'i')
    .replace(/I/g, 'ı')
    .toLowerCase()
    .replace(/i\u0307|[çğıöşüâîû]/g, (char) => TURKISH[char] ?? char)
    .normalize('NFKD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '')
}

/** Second and later headings with the same text get `-1`, `-2` (same as docs.ts). */
export class HeadingSlugger {
  #counts = new Map()

  slug(text) {
    const base = headingSlug(text)
    const seen = this.#counts.get(base) ?? 0
    this.#counts.set(base, seen + 1)
    return seen === 0 ? base : `${base}-${seen}`
  }
}

/** Plain text of a Markdown heading without inline markers (same as docs.ts). */
export function plainHeading(text) {
  return text
    .replace(/`([^`]*)`/g, '$1')
    .replace(/\*\*([^*]*)\*\*/g, '$1')
    .replace(/\*([^*]*)\*/g, '$1')
    .replace(/\[([^\]]*)\]\([^)]*\)/g, '$1')
    .trim()
}

/** Is this generated content file a guide chapter (`guide/…` or `tr/guide/…`)? */
export function isGuideFile(path) {
  return /[\\/]src[\\/]content[\\/]docs[\\/](?:tr[\\/])?guide[\\/][^\\/]+\.md$/.test(path)
}

/**
 * Sätteri hast plugin (Astro's Markdown pipeline) that gives the headings of guide
 * chapters their guide anchors. It runs before Starlight's own heading ids, which keep
 * an id that is already set. The page title (the removed `# H1`) is counted first, as
 * in the app, where the chapter's H1 is part of the page.
 */
export function guideHeadingIds({ fileURL } = {}) {
  if (!fileURL || !isGuideFile(fileURLToPath(fileURL))) return undefined
  const slugger = new HeadingSlugger()
  return {
    name: 'akort-guide-heading-ids',
    before(_root, ctx) {
      const title = ctx.data?.astro?.frontmatter?.title
      if (typeof title === 'string') slugger.slug(title)
    },
    element: {
      filter: ['h1', 'h2', 'h3', 'h4'],
      visit(node, ctx) {
        if (typeof node.properties?.id === 'string') return
        ctx.setProperty(node, 'id', slugger.slug(ctx.textContent(node).trim()))
      },
    },
  }
}
