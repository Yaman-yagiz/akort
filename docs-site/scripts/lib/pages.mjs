/**
 * Which source documents become which site pages, and how links between them resolve.
 *
 * - Guide: frontend/src/content/guide-en/NN-<slug>.md -> guide/<slug> (English) and
 *   frontend/src/content/kilavuz/NN-<slug>.md -> tr/guide/<slug> (Turkish), in the order
 *   of the registry (DOC_CHAPTERS in frontend/src/lib/docs.ts).
 * - docs/**\/*.md -> the same path in lower case (docs/ADR/0001-x.md -> adr/0001-x,
 *   README.md -> the folder's index); `*.tr.md` -> the Turkish page under tr/.
 *   docs/api and docs/assets hold no pages.
 */
import { existsSync, readdirSync, statSync } from 'node:fs'
import { posix, relative, resolve, sep } from 'node:path'
import { REPO_BRANCH, REPO_DIR, REPO_URL, pageUrl } from './site.mjs'

export const GUIDE_SOURCES = {
  en: 'frontend/src/content/guide-en',
  tr: 'frontend/src/content/kilavuz',
}
export const DOCS_SOURCE = 'docs'
const DOCS_SKIPPED = new Set(['api', 'assets'])

const toPosix = (path) => path.split(sep).join('/')

function listMarkdown(dir) {
  const result = []
  for (const name of readdirSync(dir).sort()) {
    const path = resolve(dir, name)
    if (statSync(path).isDirectory()) result.push(...listMarkdown(path))
    else if (name.endsWith('.md')) result.push(path)
  }
  return result
}

/** Page id of a document under docs/ (path relative to docs/, POSIX separators). */
export function docPageId(relativePath) {
  const segments = relativePath
    .replace(/(\.tr)?\.md$/, '')
    .split('/')
    .map((segment) => segment.toLowerCase())
  if (segments.at(-1) === 'readme') segments.pop()
  return segments.join('/')
}

/** Every page of the site, built from the sources. Throws on registry mismatches. */
export function collectPages(chapters, repoDir = REPO_DIR) {
  const pages = []
  for (const [locale, dir] of Object.entries(GUIDE_SOURCES)) {
    const files = readdirSync(resolve(repoDir, dir)).filter((name) => name.endsWith('.md'))
    const slugOf = (name) => name.replace(/^\d+-/, '').replace(/\.md$/, '')
    const unknown = files.filter((name) => !chapters.some((c) => c.slug === slugOf(name)))
    if (unknown.length) {
      throw new Error(`${dir}: not in DOC_CHAPTERS (frontend/src/lib/docs.ts): ${unknown}`)
    }
    chapters.forEach((chapter, index) => {
      const file = files.find((name) => slugOf(name) === chapter.slug)
      if (!file) throw new Error(`${dir}: no file for the chapter "${chapter.slug}"`)
      pages.push({
        kind: 'guide',
        source: `${dir}/${file}`,
        id: `guide/${chapter.slug}`,
        locale,
        description: chapter[locale].summary,
        sidebar: { label: chapter[locale].title, order: index + 1 },
      })
    })
  }
  const docsDir = resolve(repoDir, DOCS_SOURCE)
  for (const path of listMarkdown(docsDir)) {
    const rel = toPosix(relative(docsDir, path))
    if (DOCS_SKIPPED.has(rel.split('/')[0])) continue
    const id = docPageId(rel)
    if (!id) throw new Error(`${DOCS_SOURCE}/${rel}: would replace the landing page`)
    pages.push({
      kind: 'doc',
      source: `${DOCS_SOURCE}/${rel}`,
      id,
      locale: rel.endsWith('.tr.md') ? 'tr' : 'en',
    })
  }
  const seen = new Set()
  for (const page of pages) {
    const key = `${page.locale}:${page.id}`
    if (seen.has(key)) throw new Error(`two sources for the page ${key} (${page.source})`)
    seen.add(key)
  }
  return pages
}

/** Output file of a page, relative to src/content/docs. */
export function outputPath(page) {
  const prefix = page.locale === 'en' ? '' : `${page.locale}/`
  const isIndex = page.kind === 'doc' && /(^|\/)readme(\.tr)?\.md$/i.test(page.source)
  return `${prefix}${page.id}${isIndex ? '/index' : ''}.md`
}

/**
 * Link resolver for one page (see `rewriteLinks` in transform.mjs). `issues` collects
 * links that cannot be mapped; the sync fails on them.
 *
 * - `/app/docs/<slug>#a` -> the chapter in the page's language;
 * - other `/app/...` routes -> plain text (they only work inside the app);
 * - relative links and github.com/<repo>/blob/main/... links to a document that is a
 *   page -> its site URL (a `.tr.md` target in Turkish, otherwise the page's language);
 * - relative links to other repository files -> their GitHub URL;
 * - in-page anchors and external URLs stay as they are.
 */
export function createResolver({ page, pages, chapters, issues, repoDir = REPO_DIR }) {
  const bySource = new Map(pages.map((p) => [p.source, p]))
  const slugs = new Set(chapters.map((c) => c.slug))
  const repoPattern = new RegExp(
    `^${REPO_URL.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}/(?:blob|tree)/${REPO_BRANCH}/([^?#]+)(?:#(.*))?$`,
    'i',
  )
  return (target) => {
    if (target.startsWith('#')) return null
    if (/^\/app(?=$|[/?#])/.test(target)) {
      const doc = /^\/app\/docs(?:\/([^/?#]+))?\/?(?:#(.*))?$/.exec(target)
      if (!doc) return { unlink: true }
      const slug = doc[1] ?? chapters[0].slug
      if (!slugs.has(slug)) {
        issues.push(`${page.source}: link to an unknown guide chapter: ${target}`)
        return null
      }
      return { href: pageUrl(`guide/${slug}`, page.locale, doc[2]) }
    }
    let repoPath
    let anchor
    const github = repoPattern.exec(target)
    if (github) {
      repoPath = posix.normalize(github[1])
      anchor = github[2]
    } else if (/^[a-z][a-z0-9+.-]*:/i.test(target) || target.startsWith('//')) {
      return null
    } else if (target.startsWith('/')) {
      issues.push(`${page.source}: absolute path that is not an app route: ${target}`)
      return null
    } else {
      const hash = target.indexOf('#')
      let path
      try {
        path = decodeURI(hash === -1 ? target : target.slice(0, hash))
      } catch {
        issues.push(`${page.source}: malformed link: ${target}`)
        return null
      }
      anchor = hash === -1 ? undefined : target.slice(hash + 1)
      repoPath = posix.normalize(posix.join(posix.dirname(page.source), path))
    }
    repoPath = repoPath.replace(/\/$/, '')
    if (repoPath === '..' || repoPath.startsWith('../')) {
      issues.push(`${page.source}: link leaves the repository: ${target}`)
      return null
    }
    const linked = bySource.get(repoPath) ?? bySource.get(`${repoPath}/README.md`)
    if (linked) {
      const locale = linked.locale === 'tr' ? 'tr' : page.locale
      return { href: pageUrl(linked.id, locale, anchor) }
    }
    if (github) return null
    const absolute = resolve(repoDir, repoPath)
    if (!existsSync(absolute)) {
      issues.push(`${page.source}: broken link: ${target}`)
      return null
    }
    const kind = statSync(absolute).isDirectory() ? 'tree' : 'blob'
    const suffix = anchor === undefined ? '' : `#${anchor}`
    return { href: `${REPO_URL}/${kind}/${REPO_BRANCH}/${encodeURI(repoPath)}${suffix}` }
  }
}
