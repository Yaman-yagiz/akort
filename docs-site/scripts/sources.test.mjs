// Tests against the real sources (node --test): page mapping, link resolution and a dry
// run of the whole sync. Nothing is written.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { describe, it } from 'node:test'
import { HeadingSlugger, plainHeading } from './lib/anchors.mjs'
import { collectPages, createResolver, docPageId, outputPath } from './lib/pages.mjs'
import { readChapters } from './lib/registry.mjs'
import { REPO_DIR } from './lib/site.mjs'
import { buildPages } from './sync-content.mjs'

const chapters = readChapters()
const pages = collectPages(chapters)
const page = (source) => pages.find((p) => p.source === source)

function resolverFor(source) {
  const issues = []
  return { issues, resolve: createResolver({ page: page(source), pages, chapters, issues }) }
}

describe('pages', () => {
  it('maps docs/ paths to page ids', () => {
    assert.equal(docPageId('install.md'), 'install')
    assert.equal(docPageId('install.tr.md'), 'install')
    assert.equal(docPageId('ADR/0013-oidc-sso.md'), 'adr/0013-oidc-sso')
    assert.equal(docPageId('ADR/README.md'), 'adr')
  })

  it('has every guide chapter in both languages, in registry order', () => {
    for (const locale of ['en', 'tr']) {
      const guide = pages.filter((p) => p.kind === 'guide' && p.locale === locale)
      assert.deepEqual(
        guide.map((p) => p.id),
        chapters.map((c) => `guide/${c.slug}`),
      )
    }
    const tr = page('frontend/src/content/kilavuz/04-egitim-parametreleri.md')
    assert.equal(tr.id, 'guide/egitim-parametreleri')
    assert.equal(tr.sidebar.label, 'Eğitim parametreleri')
    assert.equal(outputPath(tr), 'tr/guide/egitim-parametreleri.md')
  })

  it('pairs *.tr.md with its English page and skips docs/api', () => {
    assert.equal(outputPath(page('docs/install.tr.md')), 'tr/install.md')
    assert.equal(outputPath(page('docs/hardware/dgx-spark.tr.md')), 'tr/hardware/dgx-spark.md')
    assert.equal(outputPath(page('docs/ADR/README.md')), 'adr/index.md')
    assert.ok(!pages.some((p) => p.source.startsWith('docs/api/')))
  })
})

describe('link resolution', () => {
  it('points guide links at the chapter in the same language', () => {
    const en = resolverFor('frontend/src/content/guide-en/01-baslangic.md')
    assert.deepEqual(en.resolve('/app/docs/veri#splits'), { href: '/akort/guide/veri/#splits' })
    assert.deepEqual(en.resolve('/app/docs/rag'), { href: '/akort/guide/rag/' })
    const tr = resolverFor('frontend/src/content/kilavuz/01-baslangic.md')
    assert.deepEqual(tr.resolve('/app/docs/veri#bolme'), { href: '/akort/tr/guide/veri/#bolme' })
    assert.deepEqual(tr.resolve('/app/docs'), { href: '/akort/tr/guide/baslangic/' })
  })

  it('turns other app routes into plain text', () => {
    const { resolve: r } = resolverFor('frontend/src/content/guide-en/01-baslangic.md')
    assert.deepEqual(r('/app/settings'), { unlink: true })
    assert.deepEqual(r('/app/runs/new'), { unlink: true })
    assert.deepEqual(r('/app'), { unlink: true })
  })

  it('maps relative links between documents to site URLs, keeping the language', () => {
    const en = resolverFor('docs/security.md')
    assert.deepEqual(en.resolve('operations.md#rotating-keys'), {
      href: '/akort/operations/#rotating-keys',
    })
    assert.deepEqual(en.resolve('ADR/0017-rbac.md'), { href: '/akort/adr/0017-rbac/' })
    assert.deepEqual(en.resolve('ADR/'), { href: '/akort/adr/' })
    const tr = resolverFor('docs/hardware/dgx-spark.tr.md')
    assert.deepEqual(tr.resolve('../install.tr.md#tls'), { href: '/akort/tr/install/#tls' })
    // No Turkish version: the Turkish reader stays under /tr/ (Starlight's fallback page).
    assert.deepEqual(tr.resolve('../ADR/0019-mlflow-istege-bagli.md'), {
      href: '/akort/tr/adr/0019-mlflow-istege-bagli/',
    })
  })

  it('sends links to other repository files to GitHub', () => {
    const { resolve: r, issues } = resolverFor('docs/benchmarks.md')
    assert.deepEqual(r('../benchmarks/README.md'), {
      href: 'https://github.com/Yaman-yagiz/akort/blob/main/benchmarks/README.md',
    })
    assert.deepEqual(r('../benchmarks/'), {
      href: 'https://github.com/Yaman-yagiz/akort/tree/main/benchmarks',
    })
    assert.deepEqual(issues, [])
  })

  it('maps GitHub links to documents onto the site', () => {
    const { resolve: r } = resolverFor('frontend/src/content/kilavuz/11-donanim.md')
    assert.deepEqual(
      r('https://github.com/Yaman-yagiz/akort/blob/main/docs/install.tr.md#yerel-modeller'),
      { href: '/akort/tr/install/#yerel-modeller' },
    )
    assert.equal(r('https://github.com/Yaman-yagiz/akort/blob/main/Makefile'), null)
  })

  it('leaves anchors and external links alone', () => {
    const { resolve: r } = resolverFor('docs/install.md')
    assert.equal(r('#tls'), null)
    assert.equal(r('https://docs.docker.com/'), null)
    assert.equal(r('mailto:someone@example.com'), null)
  })

  it('reports links it cannot map', () => {
    const { resolve: r, issues } = resolverFor('docs/install.md')
    assert.equal(r('missing.md'), null)
    assert.equal(r('/app/docs/no-such-chapter'), null)
    assert.equal(r('/etc/passwd'), null)
    assert.equal(r('../../outside.md'), null)
    assert.equal(issues.length, 4)
  })
})

/** Heading ids of a guide chapter as the app makes them (h1-h4 outside code). */
function guideIds(markdown) {
  const slugger = new HeadingSlugger()
  const ids = new Set()
  let fenced = false
  for (const line of markdown.split('\n')) {
    if (/^\s*(```|~~~)/.test(line)) fenced = !fenced
    const match = fenced ? null : /^(#{1,4})\s+(.+?)\s*#*\s*$/.exec(line)
    if (match) ids.add(slugger.slug(plainHeading(match[2])))
  }
  return ids
}

describe('the real sources', () => {
  const { outputs, issues } = buildPages()

  it('sync without a single unmapped link, title or sidebar gap', () => {
    assert.deepEqual(issues, [])
  })

  it('leave no app routes, relative .md links or callout blockquotes in the pages', () => {
    for (const [path, content] of outputs) {
      const prose = content.replace(/```[\s\S]*?```/g, '').replace(/`[^`\n]*`/g, '')
      assert.doesNotMatch(prose, /\]\(\/app[/)#]/, path)
      assert.doesNotMatch(prose, /\]\((?!https?:)[^)\s]*\.md(#[^)]*)?\)/, path)
      assert.doesNotMatch(prose, /^>\s*\*\*(Tip|Note|Warning|İpucu|Not|Dikkat):\*\*/m, path)
    }
  })

  it('point every guide anchor at a heading of the target chapter', () => {
    const broken = []
    for (const [locale, dir] of [
      ['en', 'guide-en'],
      ['tr', 'kilavuz'],
    ]) {
      const prefix = locale === 'en' ? 'guide/' : 'tr/guide/'
      for (const chapter of chapters) {
        const file = pages.find((p) => p.locale === locale && p.id === `guide/${chapter.slug}`)
        const source = readFileSync(resolve(REPO_DIR, file.source), 'utf-8')
        if (!file.source.includes(dir)) broken.push(`${file.source}: wrong folder`)
        const content = outputs.get(`${prefix}${chapter.slug}.md`)
        const base = locale === 'en' ? '/akort/guide/' : '/akort/tr/guide/'
        for (const [, slug, anchor] of content.matchAll(
          new RegExp(`\\]\\(${base}([^/)]+)/#([^)\\s]+)\\)`, 'g'),
        )) {
          const target = pages.find((p) => p.locale === locale && p.id === `guide/${slug}`)
          const ids = guideIds(readFileSync(resolve(REPO_DIR, target.source), 'utf-8'))
          if (!ids.has(anchor)) broken.push(`${file.source} -> ${slug}#${anchor}`)
        }
        assert.ok(source.startsWith('# '), file.source)
      }
    }
    assert.deepEqual(broken, [])
  })
})
