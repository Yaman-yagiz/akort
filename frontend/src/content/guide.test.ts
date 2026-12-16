// @vitest-environment node
import { readdirSync, readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { describe, expect, it } from 'vitest'
import { DOC_CHAPTERS, chapterHeadings, headingIds } from '@/lib/docs'

/**
 * Integrity of the in-app guide, in both languages: the registry and the files
 * match, every chapter starts with its title, there is no raw HTML, callout
 * labels are one of the four known ones, and every internal link
 * (`/app/docs/<slug>#<anchor>`, `/app/...`) reaches a real chapter, heading or
 * route in the same language. A broken link would silently drop the reader on
 * an empty page or at the top of a chapter.
 */

const LANGUAGES = {
  tr: {
    dir: resolve(__dirname, 'kilavuz'),
    callouts: ['İpucu:', 'Dikkat:', 'Not:', 'Teknik ayrıntı:'],
  },
  en: {
    dir: resolve(__dirname, 'guide-en'),
    callouts: ['Tip:', 'Warning:', 'Note:', 'Technical detail:'],
  },
} as const

const slugOf = (name: string) => name.replace(/^\d+-/, '').replace(/\.md$/, '')

function load(dir: string) {
  const files = readdirSync(dir).filter((name) => name.endsWith('.md'))
  const bySlug = Object.fromEntries(
    files.map((name) => [slugOf(name), readFileSync(resolve(dir, name), 'utf-8')]),
  )
  return { files, bySlug }
}

const app = readFileSync(resolve(__dirname, '../App.tsx'), 'utf-8')
const routes = [...app.matchAll(/path="([^"]+)"/g)]
  .map((match) => match[1])
  .filter((path) => path !== '*' && path !== '/' && path !== '/login')
  .map((path) => (path === '/app' ? '/app' : `/app/${path}`))

function isRoute(target: string): boolean {
  return routes.some((route) =>
    new RegExp(`^${route.replace(/:[A-Za-z]+/g, '[^/]+')}$`).test(target),
  )
}

/** Text outside code blocks and inline code. */
function prose(markdown: string): string {
  return markdown.replace(/```[\s\S]*?```/g, '').replace(/`[^`\n]*`/g, '')
}

const slugs = DOC_CHAPTERS.map((c) => c.slug)

describe.each(Object.entries(LANGUAGES))('guide (%s)', (_language, { dir, callouts }) => {
  const { files, bySlug } = load(dir)

  it('has one file per registered chapter, in registry order', () => {
    expect(Object.keys(bySlug).sort()).toEqual([...slugs].sort())
    expect([...files].sort().map(slugOf)).toEqual(slugs)
  })

  it.each(slugs)('%s: starts with its title, no HTML', (slug) => {
    const markdown = bySlug[slug] ?? ''
    expect(markdown.split('\n')[0]).toMatch(/^# \S/)
    // `# comment` lines inside code blocks are not headings.
    expect(
      prose(markdown)
        .split('\n')
        .filter((line) => /^# /.test(line)),
    ).toHaveLength(1)
    expect(prose(markdown)).not.toMatch(/<\/?[a-zA-Z][a-zA-Z0-9-]*(\s[^>]*)?>/)
    expect(chapterHeadings(markdown).length).toBeGreaterThan(1)
  })

  it.each(slugs)('%s: callout labels are known', (slug) => {
    const labels = [...prose(bySlug[slug] ?? '').matchAll(/^>\s*\*\*([^*]+)\*\*/gm)].map(
      (match) => match[1],
    )
    for (const label of labels) expect(callouts).toContain(label)
  })

  it.each(slugs)('%s: internal links resolve', (slug) => {
    const broken: string[] = []
    for (const match of prose(bySlug[slug] ?? '').matchAll(/\]\((\/app[^)\s]*|#[^)\s]+)\)/g)) {
      const target = match[1]
      const [path, anchor] = target.startsWith('#')
        ? [`/app/docs/${slug}`, target.slice(1)]
        : target.split('#')
      const doc = /^\/app\/docs\/([^/]+)$/.exec(path)
      if (doc) {
        const markdown = bySlug[doc[1]]
        if (!markdown) {
          broken.push(target)
          continue
        }
        if (anchor && !headingIds(markdown).some((heading) => heading.id === anchor)) {
          broken.push(target)
        }
      } else if (!isRoute(path)) {
        broken.push(target)
      }
    }
    expect(broken).toEqual([])
  })
})
