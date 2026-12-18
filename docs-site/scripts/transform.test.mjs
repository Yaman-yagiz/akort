// Unit tests of the content transforms (node --test). No file system access except the
// registry test, which reads the real frontend/src/lib/docs.ts.
import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import {
  HeadingSlugger,
  guideHeadingIds,
  headingSlug,
  isGuideFile,
  plainHeading,
} from './lib/anchors.mjs'
import { evaluateLiteral, extractLiteral, readChapters } from './lib/registry.mjs'
import {
  convertCallouts,
  dropLanguageSwitch,
  mapProse,
  rewriteLinks,
  splitTitle,
  toYaml,
  transformPage,
} from './lib/transform.mjs'

describe('guide anchors (same rule as frontend/src/lib/docs.ts)', () => {
  // The examples of frontend/src/lib/docs.test.ts.
  for (const [text, slug] of [
    ['Öğrenme oranı (learning rate)', 'ogrenme-orani-learning-rate'],
    ['İlk modeliniz — adım adım', 'ilk-modeliniz-adim-adim'],
    ['LoRA r ve alpha', 'lora-r-ve-alpha'],
    ['KV cache: bellek nereye gider?', 'kv-cache-bellek-nereye-gider'],
    ['Şablon seçimi & Çıkış', 'sablon-secimi-cikis'],
    ['API ID', 'api-id'],
    ['  Boşluklar  ', 'bosluklar'],
  ]) {
    it(`${text} -> ${slug}`, () => assert.equal(headingSlug(text), slug))
  }

  it('drops inline markup from the heading text', () => {
    assert.equal(
      plainHeading('Sıcaklık (`temperature`) ve **top-p**'),
      'Sıcaklık (temperature) ve top-p',
    )
  })

  it('numbers repeated headings -1, -2', () => {
    const slugger = new HeadingSlugger()
    const ids = ['Şablonlar', 'Metin', 'Parametreler', 'Parametreler', 'Parametreler'].map((t) =>
      slugger.slug(t),
    )
    assert.deepEqual(ids, [
      'sablonlar',
      'metin',
      'parametreler',
      'parametreler-1',
      'parametreler-2',
    ])
  })

  it('knows which generated files are guide chapters', () => {
    assert.ok(isGuideFile('/x/docs-site/src/content/docs/guide/veri.md'))
    assert.ok(isGuideFile('/x/docs-site/src/content/docs/tr/guide/veri.md'))
    assert.ok(!isGuideFile('/x/docs-site/src/content/docs/install.md'))
    assert.ok(!isGuideFile('/x/docs-site/src/content/docs/tr/install.md'))
  })

  it('the Markdown plugin sets guide ids, counting the page title first', () => {
    const plugin = guideHeadingIds({ fileURL: 'file:///x/src/content/docs/tr/guide/sablonlar.md' })
    const ctx = {
      data: { astro: { frontmatter: { title: 'Parametreler' } } },
      textContent: (node) => node.text,
      setProperty: (node, key, value) => {
        node.properties[key] = value
      },
    }
    plugin.before(null, ctx)
    const nodes = ['Öğrenme oranı', 'Parametreler', 'Kendi id’si'].map((text) => ({
      text,
      properties: {},
    }))
    nodes[2].properties.id = 'kept'
    for (const node of nodes) plugin.element.visit(node, ctx)
    assert.deepEqual(
      nodes.map((node) => node.properties.id),
      ['ogrenme-orani', 'parametreler-1', 'kept'],
    )
  })

  it('the Markdown plugin leaves other pages to Starlight', () => {
    assert.equal(guideHeadingIds({ fileURL: 'file:///x/src/content/docs/install.md' }), undefined)
  })
})

describe('registry', () => {
  it('cuts a literal out of TypeScript, skipping strings and comments', () => {
    const source = [
      'export const OTHER = 1',
      'export const DOC_CHAPTERS: DocChapter[] = [',
      '  // a comment with ] and {',
      "  { slug: 'a', title: 'Köşeli ] parantez', summary: \"x [y]\", en: { title: 'A', summary: 'b' } },",
      '  /* block ] */',
      ']',
      'export const AFTER = []',
    ].join('\n')
    const chapters = evaluateLiteral(extractLiteral(source, 'DOC_CHAPTERS'))
    assert.equal(chapters.length, 1)
    assert.equal(chapters[0].title, 'Köşeli ] parantez')
  })

  it('reads the real DOC_CHAPTERS in order, with both languages', () => {
    const chapters = readChapters()
    assert.equal(chapters.length, 14)
    assert.equal(chapters[0].slug, 'baslangic')
    assert.equal(chapters.at(-1).slug, 'sss')
    for (const chapter of chapters) {
      assert.ok(chapter.en.title && chapter.en.summary, chapter.slug)
      assert.ok(chapter.tr.title && chapter.tr.summary, chapter.slug)
    }
  })

  it('rejects a registry it cannot read', () => {
    assert.throws(() => readChapters('export const OTHER = []'), /DOC_CHAPTERS/)
    assert.throws(() => readChapters('export const DOC_CHAPTERS = [{ slug: "x" }]'), /chapter 0/)
  })
})

describe('mapProse', () => {
  it('leaves fenced code blocks alone, backtick and tilde, longer fences too', () => {
    const markdown = [
      'a',
      '```bash',
      'a',
      '```',
      'a',
      '~~~~',
      '```',
      'a',
      '~~~~',
      '  ```',
      '  a',
      '  ```',
      'a',
    ].join('\n')
    const upper = mapProse(markdown, (prose) => prose.replace(/a/g, 'A'))
    assert.deepEqual(upper.split('\n'), [
      'A',
      '```bash',
      'a',
      '```',
      'A',
      '~~~~',
      '```',
      'a',
      '~~~~',
      '  ```',
      '  a',
      '  ```',
      'A',
    ])
  })
})

describe('splitTitle and dropLanguageSwitch', () => {
  it('takes the first H1 as plain text and removes it', () => {
    const { title, body } = splitTitle('\n# ADR-0008: A `local-process` provider\n\n## Context\n')
    assert.equal(title, 'ADR-0008: A local-process provider')
    assert.equal(body, '## Context\n')
  })

  it('returns no title when the document does not start with an H1', () => {
    assert.equal(splitTitle('Intro\n# Later').title, null)
  })

  it('drops the language switch line under the title', () => {
    assert.equal(dropLanguageSwitch('[Türkçe](install.tr.md)\n\nAkort runs.'), 'Akort runs.')
    assert.equal(dropLanguageSwitch('[English](install.md)\n\nAkort çalışır.'), 'Akort çalışır.')
    assert.equal(dropLanguageSwitch('See [Türkçe](x.md) here.'), 'See [Türkçe](x.md) here.')
  })
})

describe('convertCallouts', () => {
  it('turns guide callouts into asides titled with their label', () => {
    const prose = [
      'Text before.',
      '> **Tip:** First line',
      '> second line.',
      '>',
      '> - a list',
      'After.',
    ].join('\n')
    assert.equal(
      convertCallouts(prose),
      [
        'Text before.',
        '',
        ':::tip[Tip]',
        'First line',
        'second line.',
        '',
        '- a list',
        ':::',
        '',
        'After.',
      ].join('\n'),
    )
  })

  it('maps every label in both languages', () => {
    const cases = {
      'Warning:': ':::caution[Warning]',
      'Note:': ':::note[Note]',
      'Technical detail:': ':::note[Technical detail]',
      'İpucu:': ':::tip[İpucu]',
      'Dikkat:': ':::caution[Dikkat]',
      'Not:': ':::note[Not]',
      'Teknik ayrıntı:': ':::note[Teknik ayrıntı]',
    }
    for (const [label, opening] of Object.entries(cases)) {
      assert.equal(convertCallouts(`> **${label}** x`).split('\n')[0], opening)
    }
  })

  it('keeps other blockquotes', () => {
    const prose = '> **Status (2026-10-16):** installed.\n> More.'
    assert.equal(convertCallouts(prose), prose)
  })

  it('does not touch callouts inside code blocks (through mapProse)', () => {
    const markdown = '```md\n> **Tip:** inside code\n```'
    assert.equal(mapProse(markdown, convertCallouts), markdown)
  })
})

describe('rewriteLinks', () => {
  const resolve = (target) =>
    target === '/app/settings'
      ? { unlink: true }
      : target.startsWith('x')
        ? { href: `/akort/${target}/` }
        : null

  it('rewrites, unlinks or keeps links', () => {
    assert.equal(
      rewriteLinks('[A](x1) [**Settings**](/app/settings) [B](https://example.com)', resolve),
      '[A](/akort/x1/) **Settings** [B](https://example.com)',
    )
  })

  it('keeps the link title and handles link text across lines', () => {
    assert.equal(
      rewriteLinks('[the install\nguide](x2 "Install")', resolve),
      '[the install\nguide](/akort/x2/ "Install")',
    )
  })

  it('handles code and brackets inside the link text', () => {
    assert.equal(rewriteLinks('[`benchmarks/`](x3)', resolve), '[`benchmarks/`](/akort/x3/)')
    assert.equal(rewriteLinks('[a [b] c](x4)', resolve), '[a [b] c](/akort/x4/)')
  })

  it('leaves inline code and images alone', () => {
    const prose = 'Write `[a](x5)` or ``[b](x6)``; ![logo](x7)'
    assert.equal(rewriteLinks(prose, resolve), prose)
  })
})

describe('toYaml and transformPage', () => {
  it('writes nested mappings and skips empty values', () => {
    assert.equal(
      toYaml({
        title: 'A "quoted" title',
        description: undefined,
        sidebar: { label: 'x', order: 2 },
      }),
      'title: "A \\"quoted\\" title"\nsidebar:\n  label: "x"\n  order: 2',
    )
    assert.equal(toYaml({ sidebar: { label: undefined } }), '')
  })

  it('builds a page: frontmatter from the H1 and the registry, then the body', () => {
    const markdown = '# Evaluation\n\nIntro.\n\n> **Note:** see [RAG](/app/docs/rag#a).\n'
    const { content } = transformPage(
      markdown,
      {
        source: 'frontend/src/content/guide-en/07-degerlendirme.md',
        description: 'Metrics',
        sidebar: { label: 'Evaluation', order: 7 },
        editUrl: 'https://example.com/edit',
      },
      (target) => (target === '/app/docs/rag#a' ? { href: '/akort/guide/rag/#a' } : null),
    )
    assert.equal(
      content,
      [
        '---',
        '# Generated from frontend/src/content/guide-en/07-degerlendirme.md by docs-site/scripts/sync-content.mjs. Edit the source.',
        'title: "Evaluation"',
        'description: "Metrics"',
        'sidebar:',
        '  label: "Evaluation"',
        '  order: 7',
        'editUrl: "https://example.com/edit"',
        '---',
        '',
        'Intro.',
        '',
        ':::note[Note]',
        'see [RAG](/akort/guide/rag/#a).',
        ':::',
        '',
      ].join('\n'),
    )
  })
})
