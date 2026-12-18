import { useQuery } from '@tanstack/react-query'
import { ArrowLeft, ArrowRight, BookOpen, Search, X } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Link, Navigate, useLocation, useNavigate, useParams } from 'react-router-dom'
import { DocMarkdown } from '@/components/domain/DocMarkdown'
import { PageHeader } from '@/components/layout/AppShell'
import { Alert, Input, LoadingPanel, Select } from '@/components/ui'
import {
  DEFAULT_DOC,
  DOC_CHAPTERS,
  DOC_GROUPS,
  chapterHeadings,
  chapterTitle,
  docLanguage,
  findChapter,
  groupTitle,
  loadChapter,
  searchChapters,
  type DocSearchHit,
} from '@/lib/docs'
import { cn } from '@/lib/utils'

const MIN_QUERY = 2

/**
 * In-app Guide: chapters on the left, the chapter in the middle, "Bu sayfada" on the right.
 *
 * Chapters are Markdown files and are downloaded only when opened (`lib/docs`).
 * Search downloads all chapters once on the first letter; results come from
 * chapters split by heading, and a click goes to that heading.
 */
export default function DocsPage() {
  const { t, i18n } = useTranslation()
  const { slug } = useParams<{ slug: string }>()
  const navigate = useNavigate()
  const location = useLocation()
  const chapter = findChapter(slug ?? DEFAULT_DOC)
  const language = docLanguage(i18n.language)
  const scroller = useRef<HTMLDivElement>(null)
  const [query, setQuery] = useState('')
  const searching = query.trim().length >= MIN_QUERY

  const content = useQuery({
    queryKey: ['docs', language, chapter?.slug],
    queryFn: () => loadChapter(chapter!.slug, language),
    enabled: Boolean(chapter),
    staleTime: Infinity,
  })
  const everything = useQuery({
    queryKey: ['docs', language, 'all'],
    queryFn: async () => {
      const entries = await Promise.all(
        DOC_CHAPTERS.map(
          async (item) => [item.slug, (await loadChapter(item.slug, language)) ?? ''] as const,
        ),
      )
      return Object.fromEntries(entries)
    },
    enabled: searching,
    staleTime: Infinity,
  })

  const source = content.data ?? null
  const headings = useMemo(() => (source ? chapterHeadings(source) : []), [source])
  const hits = useMemo(
    () =>
      searching && everything.data ? searchChapters(query, everything.data, 30, language) : [],
    [searching, query, everything.data, language],
  )

  // When the chapter or anchor changes: scroll to the anchor if any, else to the top of the page.
  useEffect(() => {
    if (!source || searching) return
    const id = decodeURIComponent(location.hash.replace(/^#/, ''))
    const target = id ? document.getElementById(id) : null
    if (target) target.scrollIntoView?.({ block: 'start' })
    else scroller.current?.scrollTo?.({ top: 0 })
  }, [source, location.hash, location.pathname, searching])

  if (!chapter) return <Navigate to={`/app/docs/${DEFAULT_DOC}`} replace />

  const index = DOC_CHAPTERS.indexOf(chapter)
  const previous = index > 0 ? DOC_CHAPTERS[index - 1] : null
  const next = index < DOC_CHAPTERS.length - 1 ? DOC_CHAPTERS[index + 1] : null

  function openHit(hit: DocSearchHit) {
    setQuery('')
    navigate(`/app/docs/${hit.slug}${hit.heading ? `#${hit.heading.id}` : ''}`)
  }

  return (
    <>
      <PageHeader
        title={t('docs.title')}
        description={t('docs.subtitle')}
        actions={
          <div className="relative w-64 max-w-full">
            <Search
              className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-ink-faint"
              aria-hidden
            />
            <Input
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder={t('docs.searchPlaceholder')}
              aria-label={t('docs.searchLabel')}
              className="pl-8 pr-8"
              onKeyDown={(event) => {
                if (event.key === 'Escape') setQuery('')
                if (event.key === 'Enter' && hits[0]) openHit(hits[0])
              }}
            />
            {query && (
              <button
                type="button"
                aria-label={t('app.close')}
                onClick={() => setQuery('')}
                className="absolute right-2 top-1/2 -translate-y-1/2 text-ink-faint hover:text-ink"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            )}
          </div>
        }
      />
      <div ref={scroller} className="relative flex-1 overflow-y-auto">
        <div className="mx-auto flex max-w-7xl gap-8 px-4 py-6 sm:px-6">
          <nav
            aria-label={t('docs.chapters')}
            className="sticky top-6 hidden max-h-[calc(100vh-10rem)] w-56 shrink-0 self-start overflow-y-auto lg:block"
          >
            {DOC_GROUPS.map((group) => (
              <div key={group.key} className="mb-5">
                <p className="label-caps mb-1.5 px-2">{groupTitle(group, language)}</p>
                <ul className="space-y-0.5">
                  {DOC_CHAPTERS.filter((item) => item.group === group.key).map((item) => (
                    <li key={item.slug}>
                      <Link
                        to={`/app/docs/${item.slug}`}
                        aria-current={item.slug === chapter.slug ? 'page' : undefined}
                        className={cn(
                          'block rounded-panel px-2 py-1.5 text-xs transition-colors',
                          item.slug === chapter.slug
                            ? 'bg-signal/10 font-medium text-signal'
                            : 'text-ink-muted hover:bg-surface-raised hover:text-ink',
                        )}
                      >
                        {chapterTitle(item, language)}
                      </Link>
                    </li>
                  ))}
                </ul>
              </div>
            ))}
          </nav>

          <article className="min-w-0 flex-1">
            <div className="mb-4 lg:hidden">
              <Select
                aria-label={t('docs.chapter')}
                value={chapter.slug}
                onChange={(event) => navigate(`/app/docs/${event.target.value}`)}
              >
                {DOC_CHAPTERS.map((item) => (
                  <option key={item.slug} value={item.slug}>
                    {chapterTitle(item, language)}
                  </option>
                ))}
              </Select>
            </div>

            {searching ? (
              <SearchResults
                loading={everything.isLoading}
                hits={hits}
                onOpen={openHit}
                labels={{
                  searching: t('docs.searching'),
                  none: t('docs.noResults'),
                  count: t('docs.results', { count: hits.length }),
                }}
              />
            ) : content.isLoading ? (
              <LoadingPanel rows={10} />
            ) : source === null ? (
              <Alert tone="warn">{t('docs.missing')}</Alert>
            ) : (
              <>
                <div className="max-w-3xl">
                  <DocMarkdown source={source} />
                </div>
                <div className="mt-12 flex max-w-3xl items-stretch justify-between gap-3 border-t border-line pt-5">
                  {previous ? (
                    <PagerLink
                      to={previous.slug}
                      label={t('docs.previous')}
                      title={chapterTitle(previous, language)}
                      direction="previous"
                    />
                  ) : (
                    <span />
                  )}
                  {next && (
                    <PagerLink
                      to={next.slug}
                      label={t('docs.next')}
                      title={chapterTitle(next, language)}
                      direction="next"
                    />
                  )}
                </div>
              </>
            )}
          </article>

          {!searching && headings.length > 0 && (
            <aside
              aria-label={t('docs.onThisPage')}
              className="sticky top-6 hidden max-h-[calc(100vh-10rem)] w-52 shrink-0 self-start overflow-y-auto xl:block"
            >
              <p className="label-caps mb-2">{t('docs.onThisPage')}</p>
              <ul className="space-y-1 border-l border-line">
                {headings.map((heading) => (
                  <li key={`${heading.id}-${heading.depth}`}>
                    <a
                      href={`#${heading.id}`}
                      onClick={(event) => {
                        event.preventDefault()
                        navigate({ hash: heading.id }, { replace: true })
                        document.getElementById(heading.id)?.scrollIntoView?.({ block: 'start' })
                      }}
                      className={cn(
                        '-ml-px block border-l border-transparent py-0.5 text-2xs leading-snug text-ink-muted hover:border-line-strong hover:text-ink',
                        heading.depth === 2 ? 'pl-3' : 'pl-6',
                      )}
                    >
                      {heading.text}
                    </a>
                  </li>
                ))}
              </ul>
            </aside>
          )}
        </div>
      </div>
    </>
  )
}

function SearchResults({
  loading,
  hits,
  onOpen,
  labels,
}: {
  loading: boolean
  hits: DocSearchHit[]
  onOpen: (hit: DocSearchHit) => void
  labels: { searching: string; none: string; count: string }
}) {
  if (loading) return <p className="text-xs text-ink-faint">{labels.searching}</p>
  if (hits.length === 0) return <p className="text-xs text-ink-faint">{labels.none}</p>
  return (
    <div className="max-w-3xl space-y-2">
      <p className="text-2xs text-ink-faint">{labels.count}</p>
      <ul className="space-y-2">
        {hits.map((hit, position) => (
          <li key={`${hit.slug}-${hit.heading?.id ?? 'top'}-${position}`}>
            <button
              type="button"
              onClick={() => onOpen(hit)}
              className="w-full rounded-panel border border-line bg-surface px-3 py-2.5 text-left transition-colors hover:border-line-strong hover:bg-surface-raised"
            >
              <p className="flex items-center gap-1.5 text-2xs text-ink-faint">
                <BookOpen className="h-3 w-3" aria-hidden />
                {hit.chapter}
              </p>
              <p className="mt-0.5 text-sm font-medium text-ink">
                {hit.heading?.text ?? hit.chapter}
              </p>
              <p className="mt-1 text-xs leading-relaxed text-ink-muted">{hit.excerpt}</p>
            </button>
          </li>
        ))}
      </ul>
    </div>
  )
}

function PagerLink({
  to,
  label,
  title,
  direction,
}: {
  to: string
  label: string
  title: string
  direction: 'previous' | 'next'
}) {
  const Icon = direction === 'previous' ? ArrowLeft : ArrowRight
  return (
    <Link
      to={`/app/docs/${to}`}
      className={cn(
        'group flex min-w-0 flex-1 flex-col rounded-panel border border-line px-3 py-2.5 transition-colors hover:border-line-strong hover:bg-surface-raised sm:max-w-[50%]',
        direction === 'next' && 'items-end text-right',
      )}
    >
      <span className="flex items-center gap-1 text-2xs text-ink-faint">
        {direction === 'previous' && <Icon className="h-3 w-3" aria-hidden />}
        {label}
        {direction === 'next' && <Icon className="h-3 w-3" aria-hidden />}
      </span>
      <span className="truncate text-sm font-medium text-ink group-hover:text-signal">{title}</span>
    </Link>
  )
}
