#!/usr/bin/env node
/**
 * Content sync: builds the site's content from the repository's documents, which stay
 * the single source. Writes (all git-ignored):
 *   src/content/docs/   pages: the guide in both languages, docs/**, authored/**
 *   src/assets/generated/   logos for the header and the landing page
 *   public/             favicon, screenshots, the OpenAPI schema
 *
 * Runs on its own (`npm run sync`, `--watch` to follow changes) and from the
 * integration in astro.config.mjs before every `astro dev` and `astro build`.
 * Unmappable links, missing titles and registry mismatches fail the sync.
 */
import {
  cpSync,
  existsSync,
  mkdirSync,
  readFileSync,
  readdirSync,
  rmSync,
  statSync,
  watch,
  writeFileSync,
} from 'node:fs'
import { basename, dirname, relative, resolve, sep } from 'node:path'
import { fileURLToPath } from 'node:url'
import { REGISTRY_FILE, readChapters } from './lib/registry.mjs'
import {
  DOCS_SOURCE,
  GUIDE_SOURCES,
  collectPages,
  createResolver,
  outputPath,
} from './lib/pages.mjs'
import {
  AUTHORED_DIR,
  OUT_ASSETS_DIR,
  OUT_CONTENT_DIR,
  OUT_PUBLIC_DIR,
  REPO_BRANCH,
  REPO_DIR,
  REPO_URL,
} from './lib/site.mjs'
import { splitTitle, transformPage } from './lib/transform.mjs'
import { buildSidebar, sidebarGaps } from './lib/sidebar.mjs'

/** Repository files copied as they are: [source, destination]. */
const ASSETS = [
  ['docs/assets/logo-lockup.svg', resolve(OUT_ASSETS_DIR, 'logo-lockup.svg')],
  ['docs/assets/logo-lockup-white.svg', resolve(OUT_ASSETS_DIR, 'logo-lockup-white.svg')],
  ['docs/assets/logo-mark.svg', resolve(OUT_ASSETS_DIR, 'logo-mark.svg')],
  ['frontend/public/favicon.svg', resolve(OUT_ASSETS_DIR, 'logo-tile.svg')],
  ['frontend/public/favicon.svg', resolve(OUT_PUBLIC_DIR, 'favicon.svg')],
  ['docs/assets/screenshots', resolve(OUT_PUBLIC_DIR, 'screenshots')],
  ['docs/api/openapi.json', resolve(OUT_PUBLIC_DIR, 'openapi.json')],
]

/** Sidebar label of an architecture decision record: "0004 · In-app JWT instead of Keycloak". */
function adrSidebar(page, title) {
  if (page.id === 'adr')
    return { label: page.locale === 'tr' ? 'Genel bakış' : 'Overview', order: 0 }
  const match = /^adr\/(\d{4})-/.exec(page.id)
  if (!match || !title) return undefined
  return { label: `${match[1]} · ${title.replace(/^ADR-\d+:\s*/, '')}`, order: Number(match[1]) }
}

function listFiles(dir) {
  if (!existsSync(dir)) return []
  return readdirSync(dir).flatMap((name) => {
    const path = resolve(dir, name)
    return statSync(path).isDirectory() ? listFiles(path) : [path]
  })
}

/** Writes only when the content changed, so `astro dev` reloads only what changed. */
function writeIfChanged(path, content) {
  if (existsSync(path) && readFileSync(path, 'utf-8') === content) return false
  mkdirSync(dirname(path), { recursive: true })
  writeFileSync(path, content)
  return true
}

/**
 * Every page of the site in memory: `outputs` maps a path under src/content/docs to its
 * content; `issues` lists what could not be mapped. Writes nothing.
 */
export function buildPages() {
  const chapters = readChapters()
  const pages = collectPages(chapters)
  const issues = []
  const outputs = new Map()

  for (const page of pages) {
    const markdown = readFileSync(resolve(REPO_DIR, page.source), 'utf-8')
    const { title } = splitTitle(markdown)
    if (!title) issues.push(`${page.source}: does not start with a "# Title" line`)
    const resolveLink = createResolver({ page, pages, chapters, issues })
    const { content } = transformPage(
      markdown,
      {
        ...page,
        sidebar: page.sidebar ?? adrSidebar(page, title),
        editUrl: `${REPO_URL}/edit/${REPO_BRANCH}/${page.source}`,
      },
      resolveLink,
    )
    outputs.set(outputPath(page), content)
  }

  const englishIds = pages.filter((page) => page.locale === 'en').map((page) => page.id)
  for (const path of listFiles(AUTHORED_DIR)) {
    const rel = relative(AUTHORED_DIR, path).split(sep).join('/')
    if (outputs.has(rel) || outputs.has(rel.replace(/\.mdx$/, '.md'))) {
      issues.push(`authored/${rel}: a synced document already uses this page`)
    }
    outputs.set(rel, readFileSync(path, 'utf-8'))
    const id = rel.replace(/\.mdx?$/, '').replace(/(^|\/)index$/, '')
    if (id && id.split('/')[0] !== 'tr') englishIds.push(id)
  }

  const { unlisted, missing } = sidebarGaps(buildSidebar(chapters), englishIds)
  for (const id of unlisted)
    issues.push(`page "${id}" is in no sidebar group (scripts/lib/sidebar.mjs)`)
  for (const slug of missing)
    issues.push(`sidebar entry "${slug}" has no page (scripts/lib/sidebar.mjs)`)

  return { pages, outputs, issues }
}

/** Writes the site's content and assets. Returns a summary; throws on any issue. */
export function syncContent() {
  const { pages, outputs, issues } = buildPages()
  if (issues.length) {
    throw new Error(`content sync failed:\n  - ${issues.join('\n  - ')}`)
  }

  let changed = 0
  const expected = new Set()
  for (const [rel, content] of outputs) {
    const path = resolve(OUT_CONTENT_DIR, rel)
    expected.add(path)
    if (writeIfChanged(path, content)) changed += 1
  }
  for (const path of listFiles(OUT_CONTENT_DIR)) {
    if (!expected.has(path)) {
      rmSync(path)
      changed += 1
    }
  }
  for (const [source, destination] of ASSETS) {
    cpSync(resolve(REPO_DIR, source), destination, { recursive: true })
  }

  const english = new Set(pages.filter((p) => p.locale === 'en').map((p) => p.id))
  const turkish = pages.filter((p) => p.locale === 'tr').length
  return (
    `${outputs.size} pages (${english.size} English, ${turkish} Turkish; ` +
    `${english.size - turkish} English pages are the Turkish fallback), ${changed} changed`
  )
}

/** Re-runs the sync when a source changes. Returns a function that stops watching. */
export function watchSources(onSync, onError) {
  const roots = [
    resolve(REPO_DIR, DOCS_SOURCE),
    ...Object.values(GUIDE_SOURCES).map((dir) => resolve(REPO_DIR, dir)),
    AUTHORED_DIR,
  ]
  let timer
  const run = () => {
    clearTimeout(timer)
    timer = setTimeout(() => {
      try {
        onSync(syncContent())
      } catch (error) {
        onError(error)
      }
    }, 150)
  }
  const watchers = [
    ...roots.map((root) => watch(root, { recursive: true }, run)),
    // The registry: its folder is watched because editors replace files when saving.
    watch(dirname(REGISTRY_FILE), (_event, name) => {
      if (!name || name === basename(REGISTRY_FILE)) run()
    }),
  ]
  return () => {
    clearTimeout(timer)
    for (const watcher of watchers) watcher.close()
  }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try {
    console.log(`sync: ${syncContent()}`)
  } catch (error) {
    console.error(error.message)
    process.exit(1)
  }
  if (process.argv.includes('--watch')) {
    console.log('sync: watching docs/, the guide and authored/ (Ctrl+C to stop)')
    watchSources(
      (summary) => console.log(`sync: ${summary}`),
      (error) => console.error(error.message),
    )
  }
}
