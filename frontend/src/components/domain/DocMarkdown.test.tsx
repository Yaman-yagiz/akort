import { screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { Route, Routes } from 'react-router-dom'
import { describe, expect, it } from 'vitest'
import { DocMarkdown } from './DocMarkdown'
import { renderWithProviders } from '@/test/utils'

const SOURCE = [
  '# Baslik',
  '',
  'Giris paragrafi.',
  '',
  '---',
  '',
  '## Kurulum',
  '',
  '> **İpucu:** Once projeyi secin.',
  '',
  '> Siradan alinti.',
  '',
  '[Veri setleri](/app/datasets) · [Dis kaynak](https://example.com/rehber) · [Kurulum](#kurulum)',
].join('\n')

describe('Guide Markdown view', () => {
  it('divider, callout box and blockquote are drawn separately', () => {
    const { container } = renderWithProviders(<DocMarkdown source={SOURCE} />)
    expect(screen.getByRole('heading', { level: 1, name: 'Baslik' })).toBeInTheDocument()
    expect(container.querySelector('hr')).not.toBeNull()
    expect(container.querySelector('[data-callout="tip"]')).toHaveTextContent('Once projeyi secin.')
    expect(container.querySelector('blockquote')).toHaveTextContent('Siradan alinti.')
  })

  it('an in-app link goes through the router, an external link opens in a new tab', async () => {
    renderWithProviders(
      <Routes>
        <Route path="/app/docs" element={<DocMarkdown source={SOURCE} />} />
        <Route path="/app/datasets" element={<p>veri setleri sayfasi</p>} />
      </Routes>,
      { route: '/app/docs' },
    )
    const external = screen.getByRole('link', { name: 'Dis kaynak' })
    expect(external).toHaveAttribute('target', '_blank')
    expect(external).toHaveAttribute('rel', 'noreferrer noopener')
    const anchor = screen.getByRole('link', { name: 'Kurulum' })
    expect(anchor).toHaveAttribute('href', '#kurulum')
    expect(anchor).not.toHaveAttribute('target')

    await userEvent.click(screen.getByRole('link', { name: 'Veri setleri' }))
    expect(screen.getByText('veri setleri sayfasi')).toBeInTheDocument()
  })
})
