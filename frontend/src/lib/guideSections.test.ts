// @vitest-environment node
import { readdirSync, readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { describe, expect, it } from 'vitest'
import { DOC_CHAPTERS, headingIds, type DocLanguage } from './docs'
import { GUIDE_SECTIONS, guidePath, type GuideSection } from './guideSections'

/**
 * The app's "Read more" links land on a section of the guide in the interface language.
 * English and Turkish headings differ, so a Turkish anchor in the English guide opens the
 * chapter at the top. Every section names its anchor in both guides; these tests check
 * they exist, and that no hand-written `/app/docs/<slug>#<anchor>` link remains in the code.
 */

const CONTENT = resolve(__dirname, '../content')
const DIRS: Record<DocLanguage, string> = { en: 'guide-en', tr: 'kilavuz' }

function chapter(slug: string, language: DocLanguage): string {
  const dir = resolve(CONTENT, DIRS[language])
  const file = readdirSync(dir).find((name) => name.replace(/^\d+-/, '') === `${slug}.md`)
  if (!file) throw new Error(`no ${language} chapter for ${slug}`)
  return readFileSync(resolve(dir, file), 'utf-8')
}

describe('guide sections the app links to', () => {
  const sections = Object.keys(GUIDE_SECTIONS) as GuideSection[]

  it.each(sections)('%s exists in both guides', (section) => {
    const { slug, anchors } = GUIDE_SECTIONS[section]
    expect(DOC_CHAPTERS.map((item) => item.slug)).toContain(slug)
    for (const language of ['en', 'tr'] as const) {
      const ids = headingIds(chapter(slug, language)).map((heading) => heading.id)
      expect(ids, `${language} ${slug}#${anchors[language]}`).toContain(anchors[language])
    }
  })

  it('the link follows the interface language', () => {
    expect(guidePath('chatWithDocuments', 'en')).toBe('/app/docs/rag#chat-with-documents')
    expect(guidePath('chatWithDocuments', 'en-US')).toBe('/app/docs/rag#chat-with-documents')
    expect(guidePath('chatWithDocuments', 'tr')).toBe('/app/docs/rag#belgelerle-sohbet')
  })

  it('no hand-written anchored guide link is left in the code', () => {
    const offenders: string[] = []
    const walk = (dir: string) => {
      for (const entry of readdirSync(dir, { withFileTypes: true })) {
        const path = resolve(dir, entry.name)
        if (entry.isDirectory()) {
          if (entry.name !== 'content') walk(path)
        } else if (/\.tsx?$/.test(entry.name) && !/\.test\.tsx?$/.test(entry.name)) {
          if (/\/app\/docs\/[a-z-]+#[a-z0-9]/.test(readFileSync(path, 'utf-8'))) {
            offenders.push(path.replace(`${resolve(__dirname, '..')}/`, ''))
          }
        }
      }
    }
    walk(resolve(__dirname, '..'))
    expect(offenders).toEqual([])
  })
})
