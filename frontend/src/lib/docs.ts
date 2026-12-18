/**
 * The in-app guide: chapter registry and helpers.
 *
 * Chapters are Markdown files with the same name in two folders:
 * `src/content/kilavuz/NN-slug.md` (Turkish, the detailed reference) and
 * `src/content/guide-en/NN-slug.md` (English, a shorter guide). Slugs are shared,
 * so URLs and cross-chapter links are the same in both languages. Each chapter is
 * its own chunk and loads only when opened. Order and titles live here only;
 * `content/guide.test.ts` checks both folders against this list and
 * every internal link (`/app/docs/<slug>#<anchor>`).
 */

export type DocLanguage = 'tr' | 'en'

export interface DocChapter {
  slug: string
  /** Turkish title and the short description under it in the sidebar. */
  title: string
  summary: string
  en: { title: string; summary: string }
  group: DocGroup
}

export type DocGroup = 'start' | 'build' | 'operate' | 'reference'

export const DOC_GROUPS: { key: DocGroup; title: string; titleEn: string }[] = [
  { key: 'start', title: 'Başlangıç', titleEn: 'Getting started' },
  { key: 'build', title: 'Model geliştirme', titleEn: 'Building models' },
  { key: 'operate', title: 'Kullanım ve işletim', titleEn: 'Running the platform' },
  { key: 'reference', title: 'Başvuru', titleEn: 'Reference' },
]

/** Turkish interface -> Turkish guide; every other language -> English guide. */
export function docLanguage(language: string | undefined): DocLanguage {
  return language?.toLowerCase().startsWith('tr') ? 'tr' : 'en'
}

export function chapterTitle(chapter: DocChapter, language: DocLanguage): string {
  return language === 'en' ? chapter.en.title : chapter.title
}

export function groupTitle(
  group: { title: string; titleEn: string },
  language: DocLanguage,
): string {
  return language === 'en' ? group.titleEn : group.title
}

export const DOC_CHAPTERS: DocChapter[] = [
  {
    slug: 'baslangic',
    title: 'Başlarken',
    summary: 'Platform nedir, temel kavramlar, ilk modeliniz',
    en: { title: 'Getting started', summary: 'What Akort is, key ideas, your first model' },
    group: 'start',
  },
  {
    slug: 'veri',
    title: 'Veri setleri ve etiketleme',
    summary: 'Formatlar, versiyonlar, bölme, sızıntı, etiketleme',
    en: { title: 'Datasets and labeling', summary: 'Formats, versions, splits, leakage, labeling' },
    group: 'start',
  },
  {
    slug: 'egitim-nasil-calisir',
    title: 'Eğitim nasıl çalışır',
    summary: 'Kuyruk, konteyner, metrikler, checkpoint',
    en: { title: 'How training works', summary: 'Queue, containers, metrics, checkpoints' },
    group: 'build',
  },
  {
    slug: 'egitim-parametreleri',
    title: 'Eğitim parametreleri',
    summary: 'Öğrenme oranı, batch, LoRA, quantization ve dahası',
    en: {
      title: 'Training parameters',
      summary: 'Learning rate, batch, LoRA, quantization and more',
    },
    group: 'build',
  },
  {
    slug: 'sablonlar',
    title: 'Eğitim şablonları',
    summary: '12 şablon: ne zaman hangisi, parametreleri, metrikleri',
    en: {
      title: 'Training templates',
      summary: '12 templates: when to use which, parameters, metrics',
    },
    group: 'build',
  },
  {
    slug: 'taramalar',
    title: 'Hiperparametre taramaları',
    summary: 'Grid ve random arama, sonuçları okuma',
    en: { title: 'Hyperparameter sweeps', summary: 'Grid and random search, reading the results' },
    group: 'build',
  },
  {
    slug: 'degerlendirme',
    title: 'Değerlendirme',
    summary: 'Metrikler, baseline, gold set, LLM yargıç',
    en: { title: 'Evaluation', summary: 'Metrics, baselines, gold sets, LLM judge' },
    group: 'build',
  },
  {
    slug: 'rag',
    title: 'RAG — Bilgi erişimi',
    summary: 'Parçalama, embedding, getirme, yanıt üretimi',
    en: { title: 'RAG and retrieval', summary: 'Chunking, embeddings, retrieval, answers' },
    group: 'build',
  },
  {
    slug: 'cikarim',
    title: 'Çıkarım oturumları',
    summary: 'Bağlam, sıcaklık, bellek payı, API erişimi',
    en: { title: 'Inference sessions', summary: 'Context, temperature, memory share, API access' },
    group: 'operate',
  },
  {
    slug: 'modeller',
    title: 'Modeller ve yayın',
    summary: 'Registry, onay, dışa aktarım, Hugging Face',
    en: { title: 'Models and publishing', summary: 'Registry, approval, export, Hugging Face' },
    group: 'operate',
  },
  {
    slug: 'donanim',
    title: 'Donanım, bellek ve kapasite',
    summary: 'GPU belleği nereye gider, quantization',
    en: { title: 'Hardware, memory and capacity', summary: 'Where GPU memory goes, quantization' },
    group: 'operate',
  },
  {
    slug: 'yonetim',
    title: 'Yönetim ve güvenlik',
    summary: 'Roller, MFA, token’lar, denetim, izolasyon',
    en: { title: 'Administration and security', summary: 'Roles, MFA, tokens, audit, isolation' },
    group: 'operate',
  },
  {
    slug: 'sozluk',
    title: 'Sözlük',
    summary: 'Terimlerin kısa tanımları',
    en: { title: 'Glossary', summary: 'Short definitions of the terms' },
    group: 'reference',
  },
  {
    slug: 'sss',
    title: 'SSS ve sorun giderme',
    summary: 'Sık sorular, hata kodları, çözümler',
    en: { title: 'FAQ and troubleshooting', summary: 'Common questions, error codes, fixes' },
    group: 'reference',
  },
]

export const DEFAULT_DOC = DOC_CHAPTERS[0].slug

export function findChapter(slug: string | undefined): DocChapter | undefined {
  return DOC_CHAPTERS.find((chapter) => chapter.slug === slug)
}

const TURKISH: Record<string, string> = {
  ç: 'c',
  ğ: 'g',
  ı: 'i',
  i̇: 'i',
  ö: 'o',
  ş: 's',
  ü: 'u',
  â: 'a',
  î: 'i',
  û: 'u',
}

/**
 * Anchor from heading text: lower case, Turkish letters to ASCII, everything
 * other than letters/digits becomes a single `-`. Authors write links by the same rule.
 */
export function headingSlug(text: string): string {
  return text
    .replace(/İ/g, 'i')
    .replace(/I/g, 'ı')
    .toLowerCase()
    .replace(/i̇|[çğıöşüâîû]/g, (char) => TURKISH[char] ?? char)
    .normalize('NFKD')
    .replace(/[̀-ͯ]/g, '')
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '')
}

const loaders: Record<DocLanguage, Record<string, () => Promise<string>>> = {
  tr: import.meta.glob<string>('../content/kilavuz/*.md', { query: '?raw', import: 'default' }),
  en: import.meta.glob<string>('../content/guide-en/*.md', { query: '?raw', import: 'default' }),
}

function fileFor(slug: string, language: DocLanguage): string | undefined {
  return Object.keys(loaders[language]).find(
    (path) => path.replace(/^.*\/\d+-/, '') === `${slug}.md`,
  )
}

/** The chapter's Markdown in the given language; `null` if there is no such chapter. */
export async function loadChapter(
  slug: string,
  language: DocLanguage = 'tr',
): Promise<string | null> {
  const path = fileFor(slug, language)
  return path ? loaders[language][path]() : null
}

export interface DocHeading {
  depth: 2 | 3
  text: string
  id: string
}

/**
 * Headings with the same text (e.g. "Parametreler" in every template) must not
 * produce the same anchor: the second and later ones get `-1`, `-2` (GitHub rule).
 * The counter counts ALL headings (h1-h4) in document order; the page (rehype
 * plugin) and the table of contents see the same order.
 */
export class HeadingSlugger {
  private counts = new Map<string, number>()

  slug(text: string): string {
    const base = headingSlug(text)
    const seen = this.counts.get(base) ?? 0
    this.counts.set(base, seen + 1)
    return seen === 0 ? base : `${base}-${seen}`
  }
}

/** All headings (h1-h4) outside code blocks, in document order. */
export function headingIds(
  markdown: string,
): (DocHeading | { depth: 1 | 4; text: string; id: string })[] {
  const slugger = new HeadingSlugger()
  const result: (DocHeading | { depth: 1 | 4; text: string; id: string })[] = []
  let fenced = false
  for (const line of markdown.split('\n')) {
    if (/^\s*(```|~~~)/.test(line)) fenced = !fenced
    if (fenced) continue
    const match = /^(#{1,4})\s+(.+?)\s*#*\s*$/.exec(line)
    if (!match) continue
    const text = plainHeading(match[2])
    result.push({
      depth: match[1].length as 1 | 2 | 3 | 4,
      text,
      id: slugger.slug(text),
    } as DocHeading)
  }
  return result
}

/** In-page table of contents: `##`/`###` headings. */
export function chapterHeadings(markdown: string): DocHeading[] {
  return headingIds(markdown).filter(
    (heading): heading is DocHeading => heading.depth === 2 || heading.depth === 3,
  )
}

interface HastNode {
  type: string
  tagName?: string
  value?: string
  properties?: Record<string, unknown>
  children?: HastNode[]
}

function hastText(node: HastNode): string {
  if (node.type === 'text') return node.value ?? ''
  return (node.children ?? []).map(hastText).join('')
}

/** For react-markdown: gives headings unique `id`s (same order as `headingIds`). */
export function rehypeHeadingIds() {
  return (tree: HastNode) => {
    const slugger = new HeadingSlugger()
    const walk = (node: HastNode) => {
      if (node.type === 'element' && /^h[1-4]$/.test(node.tagName ?? '')) {
        node.properties = { ...node.properties, id: slugger.slug(hastText(node).trim()) }
      }
      for (const child of node.children ?? []) walk(child)
    }
    walk(tree)
  }
}

/** Plain text of the heading without inline Markdown markers. */
export function plainHeading(text: string): string {
  return text
    .replace(/`([^`]*)`/g, '$1')
    .replace(/\*\*([^*]*)\*\*/g, '$1')
    .replace(/\*([^*]*)\*/g, '$1')
    .replace(/\[([^\]]*)\]\([^)]*\)/g, '$1')
    .trim()
}

export interface DocSearchHit {
  slug: string
  chapter: string
  heading: DocHeading | null
  excerpt: string
}

/**
 * Simple full-text search: each chapter is split into pieces by headings;
 * a piece matches if all words of the query appear in it. Turkish upper/lower
 * case and accent differences are ignored.
 */
export function searchChapters(
  query: string,
  texts: Record<string, string>,
  limit = 30,
  language: DocLanguage = 'tr',
): DocSearchHit[] {
  const words = normalizeForSearch(query).split(/\s+/).filter(Boolean)
  if (words.length === 0) return []
  const hits: DocSearchHit[] = []
  for (const chapter of DOC_CHAPTERS) {
    const text = texts[chapter.slug]
    if (!text) continue
    for (const section of sections(text)) {
      const haystack = normalizeForSearch(`${section.heading?.text ?? ''}\n${section.body}`)
      if (!words.every((word) => haystack.includes(word))) continue
      hits.push({
        slug: chapter.slug,
        chapter: chapterTitle(chapter, language),
        heading: section.heading,
        excerpt: excerpt(section.body, words),
      })
      if (hits.length >= limit) return hits
    }
  }
  return hits
}

function normalizeForSearch(text: string): string {
  return text
    .replace(/İ/g, 'i')
    .replace(/I/g, 'ı')
    .toLowerCase()
    .replace(/i̇|[çğıöşüâîû]/g, (char) => TURKISH[char] ?? char)
}

function sections(markdown: string): { heading: DocHeading | null; body: string }[] {
  const result: { heading: DocHeading | null; body: string }[] = []
  const slugger = new HeadingSlugger()
  let current: { heading: DocHeading | null; lines: string[] } = { heading: null, lines: [] }
  let fenced = false
  for (const line of markdown.split('\n')) {
    if (/^\s*(```|~~~)/.test(line)) fenced = !fenced
    const match = fenced ? null : /^(#{1,4})\s+(.+?)\s*#*\s*$/.exec(line)
    if (!match) {
      current.lines.push(line)
      continue
    }
    // Every heading goes into the counter (so anchors match the page); only
    // `##`/`###` split pieces, and the chapter title (h1) is not part of the text.
    const text = plainHeading(match[2])
    const id = slugger.slug(text)
    const depth = match[1].length
    if (depth === 2 || depth === 3) {
      result.push({ heading: current.heading, body: current.lines.join('\n') })
      current = { heading: { depth, text, id }, lines: [] }
    } else if (depth === 4) {
      current.lines.push(line)
    }
  }
  result.push({ heading: current.heading, body: current.lines.join('\n') })
  return result.filter((section) => section.heading || section.body.trim())
}

function excerpt(body: string, words: string[]): string {
  const plain = body
    .replace(/```[\s\S]*?```/g, ' ')
    .replace(/[#>*`|_[\]()-]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
  const normalized = normalizeForSearch(plain)
  const at = Math.max(0, normalized.indexOf(words[0]))
  const start = Math.max(0, at - 60)
  const end = Math.min(plain.length, at + 140)
  return `${start > 0 ? '…' : ''}${plain.slice(start, end)}${end < plain.length ? '…' : ''}`
}
