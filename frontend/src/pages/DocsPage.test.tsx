import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { Route, Routes, useLocation } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import i18n from '@/i18n'
import { DOC_CHAPTERS, chapterTitle, groupTitle, DOC_GROUPS, loadChapter } from '@/lib/docs'
import { findRawKeys } from '@/test/rawKeys'
import { renderWithProviders } from '@/test/utils'
import DocsPage from './DocsPage'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

function mount(route: string) {
  return renderWithProviders(
    <Routes>
      <Route path="/app/docs" element={<DocsPage />} />
      <Route path="/app/docs/:slug" element={<DocsPage />} />
    </Routes>,
    { route },
  )
}

function LocationProbe() {
  const location = useLocation()
  return <p data-testid="location">{`${location.pathname}${location.hash}`}</p>
}

function mountWithProbe(route: string) {
  return renderWithProviders(
    <>
      <Routes>
        <Route path="/app/docs/:slug" element={<DocsPage />} />
      </Routes>
      <LocationProbe />
    </>,
    { route },
  )
}

describe('Guide page', () => {
  beforeEach(async () => {
    await i18n.changeLanguage('tr')
  })

  it('the chapter list shows all registered chapters; the first chapter opens', async () => {
    mount('/app/docs')
    const nav = screen.getByRole('navigation', { name: t('docs.chapters') })
    for (const chapter of DOC_CHAPTERS) {
      expect(within(nav).getByRole('link', { name: chapter.title })).toBeInTheDocument()
    }
    const first = (await loadChapter(DOC_CHAPTERS[0].slug)) ?? ''
    const title = first.split('\n')[0].replace(/^#\s+/, '')
    expect(await screen.findByRole('heading', { level: 1, name: title })).toBeInTheDocument()
    expect(within(nav).getByRole('link', { name: DOC_CHAPTERS[0].title })).toHaveAttribute(
      'aria-current',
      'page',
    )
    expect(findRawKeys(document.body)).toEqual([])
  })

  it('chapter headings have anchors; one can move to the next chapter', async () => {
    const chapter = DOC_CHAPTERS[3]
    mount(`/app/docs/${chapter.slug}`)
    const headings = await screen.findAllByRole('heading', { level: 2 })
    expect(headings.length).toBeGreaterThan(1)
    for (const heading of headings) expect(heading.id).toMatch(/^[a-z0-9-]+$/)

    const next = DOC_CHAPTERS[4]
    await userEvent.click(
      screen.getByRole('link', { name: new RegExp(`${t('docs.next')}.*${next.title}`) }),
    )
    const nav = screen.getByRole('navigation', { name: t('docs.chapters') })
    await waitFor(() =>
      expect(within(nav).getByRole('link', { name: next.title })).toHaveAttribute(
        'aria-current',
        'page',
      ),
    )
  })

  it('search finds results in all chapters and goes to the result', async () => {
    mount('/app/docs/baslangic')
    await screen.findByRole('heading', { level: 1 })
    await userEvent.type(screen.getByRole('textbox', { name: t('docs.searchLabel') }), 'LoRA')
    const results = await screen.findAllByRole('button', { name: /LoRA|lora/i })
    expect(results.length).toBeGreaterThan(0)
    await userEvent.click(results[0])
    expect(screen.getByRole('textbox', { name: t('docs.searchLabel') })).toHaveValue('')
  })

  it('an unknown chapter redirects to the first chapter', async () => {
    mount('/app/docs/yok-boyle-bir-bolum')
    const nav = screen.getByRole('navigation', { name: t('docs.chapters') })
    await waitFor(() =>
      expect(within(nav).getByRole('link', { name: DOC_CHAPTERS[0].title })).toHaveAttribute(
        'aria-current',
        'page',
      ),
    )
  })

  // The query is pasted in one go: typing it letter by letter searched the 14 chapters
  // again on every key and pushed the test past the 5-second limit on a slow CI machine.
  async function typeQuery(input: HTMLElement, query: string) {
    await userEvent.click(input)
    await userEvent.paste(query)
  }

  it('search box: the clear button and Escape close the search, Enter goes to the first result', async () => {
    mountWithProbe('/app/docs/baslangic')
    await screen.findAllByRole('heading', { level: 2 })
    const search = screen.getByRole('textbox', { name: t('docs.searchLabel') })

    await typeQuery(search, 'LoRA')
    expect(await screen.findAllByRole('button', { name: /LoRA|lora/i })).not.toHaveLength(0)
    await userEvent.click(screen.getByRole('button', { name: t('app.close') }))
    expect(search).toHaveValue('')
    // When the search closes, the chapter content comes back.
    expect((await screen.findAllByRole('heading', { level: 2 })).length).toBeGreaterThan(0)

    await typeQuery(search, 'LoRA')
    await screen.findAllByRole('button', { name: /LoRA|lora/i })
    await userEvent.keyboard('{Escape}')
    expect(search).toHaveValue('')

    await typeQuery(search, 'LoRA')
    const [first] = await screen.findAllByRole('button', { name: /LoRA|lora/i })
    expect(first).toBeDefined()
    await userEvent.keyboard('{Enter}')
    expect(search).toHaveValue('')
    // The first result opens: the address goes to the chapter (and to the heading, if any).
    await waitFor(() =>
      expect(screen.getByTestId('location').textContent).toMatch(/^\/app\/docs\/[a-z0-9-]+/),
    )
  })

  it('the narrow-screen chapter picker opens the chosen chapter', async () => {
    mountWithProbe(`/app/docs/${DOC_CHAPTERS[0].slug}`)
    await screen.findAllByRole('heading', { level: 2 })
    const target = DOC_CHAPTERS[2]
    await userEvent.click(screen.getByRole('button', { name: t('docs.chapter') }))
    await userEvent.click(await screen.findByRole('option', { name: target.title }))
    expect(screen.getByTestId('location')).toHaveTextContent(`/app/docs/${target.slug}`)
    const nav = screen.getByRole('navigation', { name: t('docs.chapters') })
    expect(within(nav).getByRole('link', { name: target.title })).toHaveAttribute(
      'aria-current',
      'page',
    )
  })

  it('the "On this page" link scrolls to the heading and writes the anchor into the address', async () => {
    const scrollIntoView = vi.fn()
    const original = Element.prototype.scrollIntoView
    Element.prototype.scrollIntoView = scrollIntoView
    try {
      mountWithProbe(`/app/docs/${DOC_CHAPTERS[3].slug}`)
      await screen.findAllByRole('heading', { level: 2 })
      const aside = screen.getByRole('complementary', { name: t('docs.onThisPage') })
      const link = within(aside).getAllByRole('link')[0]!
      const hash = link.getAttribute('href')!
      expect(hash).toMatch(/^#[a-z0-9-]+$/)
      // The target heading is on the page.
      expect(document.getElementById(hash.slice(1))).not.toBeNull()
      scrollIntoView.mockClear()
      await userEvent.click(link)
      expect(screen.getByTestId('location')).toHaveTextContent(hash)
      expect(scrollIntoView).toHaveBeenCalled()
    } finally {
      Element.prototype.scrollIntoView = original
    }
  })

  it('raw HTML is not rendered; Markdown links are safe', async () => {
    const { DocMarkdown } = await import('@/components/domain/DocMarkdown')
    renderWithProviders(
      <DocMarkdown
        source={
          '# Başlık\n\n<script>window.hacked = true</script><b>kalin</b>\n\n[x](javascript:alert(1)) [iç](/app/runs) [dış](https://huggingface.co)\n\n> **Dikkat:** kutucuk'
        }
      />,
    )
    expect(document.querySelector('script')).toBeNull()
    expect(document.querySelector('b')).toBeNull()
    expect(screen.queryByRole('link', { name: 'x' })).toBeNull()
    expect(document.body.innerHTML).not.toContain('javascript:')
    expect(screen.getByText('<b>kalin</b>', { exact: false })).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'iç' })).toHaveAttribute('href', '/app/runs')
    expect(screen.getByRole('link', { name: 'dış' })).toHaveAttribute('target', '_blank')
    expect(document.querySelector('[data-callout="warn"]')).not.toBeNull()
  })
})

describe('Guide page in English', () => {
  beforeEach(async () => {
    await i18n.changeLanguage('en')
  })

  it('lists English chapter and group titles and opens the English chapter', async () => {
    mount('/app/docs')
    const nav = screen.getByRole('navigation', { name: t('docs.chapters') })
    for (const chapter of DOC_CHAPTERS) {
      expect(
        within(nav).getByRole('link', { name: chapterTitle(chapter, 'en') }),
      ).toBeInTheDocument()
    }
    for (const group of DOC_GROUPS) {
      // "Getting started" is both a group and a chapter title.
      expect(within(nav).getAllByText(groupTitle(group, 'en')).length).toBeGreaterThan(0)
    }
    const first = (await loadChapter(DOC_CHAPTERS[0].slug, 'en')) ?? ''
    const title = first.split('\n')[0].replace(/^#\s+/, '')
    expect(await screen.findByRole('heading', { level: 1, name: title })).toBeInTheDocument()
    expect(screen.queryByText(t('docs.missing'))).toBeNull()
    expect(findRawKeys(document.body)).toEqual([])
  })

  it('search covers the English chapters and names them in English', async () => {
    mount('/app/docs/baslangic')
    await screen.findByRole('heading', { level: 1 })
    await userEvent.type(
      screen.getByRole('textbox', { name: t('docs.searchLabel') }),
      'confidence interval',
    )
    const results = await screen.findAllByRole('button', { name: /confidence interval/i })
    expect(results.length).toBeGreaterThan(0)
    const chapterNames = DOC_CHAPTERS.map((chapter) => chapterTitle(chapter, 'en'))
    expect(chapterNames.some((name) => results[0].textContent?.includes(name))).toBe(true)
  })

  it('renders English callouts with their tone', async () => {
    const { DocMarkdown } = await import('@/components/domain/DocMarkdown')
    renderWithProviders(
      <DocMarkdown source={'# Title\n\n> **Warning:** careful\n\n> **Tip:** try this'} />,
    )
    expect(document.querySelector('[data-callout="warn"]')).not.toBeNull()
    expect(document.querySelectorAll('[data-callout]')).toHaveLength(2)
  })
})
