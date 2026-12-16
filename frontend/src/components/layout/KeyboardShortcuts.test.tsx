import { screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { Route, Routes, useLocation } from 'react-router-dom'
import { renderWithProviders } from '@/test/utils'
import { NAV_SHORTCUTS, createSequenceMatcher, isTypingTarget, shortcutFor } from '@/lib/shortcuts'
import { CommandPalette } from './CommandPalette'
import { KeyboardShortcuts } from './KeyboardShortcuts'

function Where() {
  const location = useLocation()
  return <p data-testid="where">{location.pathname}</p>
}

function Harness() {
  return (
    <>
      <KeyboardShortcuts />
      <Routes>
        <Route path="*" element={<Where />} />
      </Routes>
      <input aria-label="alan" />
    </>
  )
}

afterEach(() => vi.unstubAllGlobals())

describe('kisayol eslestirici', () => {
  it('g ardindan harf gezinme hedefini verir', () => {
    const matcher = createSequenceMatcher()
    expect(matcher.handle('g', 0)).toBe('pending')
    expect(matcher.handle('r', 300)).toMatchObject({ to: '/app/runs' })
  })

  it('ikinci tus gecikirse dizi dusurulur', () => {
    const matcher = createSequenceMatcher(NAV_SHORTCUTS, 1000)
    matcher.handle('g', 0)
    expect(matcher.handle('r', 5000)).toBeNull()
  })

  it('bilinmeyen harf bir sey yapmaz', () => {
    const matcher = createSequenceMatcher()
    matcher.handle('g', 0)
    expect(matcher.handle('z', 10)).toBeNull()
  })

  it('her gezinme kisayolu tekildir', () => {
    const combos = NAV_SHORTCUTS.map((item) => item.keys.join(' '))
    expect(new Set(combos).size).toBe(combos.length)
    expect(shortcutFor('/app/models')).toEqual(['g', 'm'])
    expect(shortcutFor('/app')).toEqual(['g', 'd'])
  })

  it('yazma alanlari kisayol tetiklemez', () => {
    const input = document.createElement('input')
    const div = document.createElement('div')
    expect(isTypingTarget(input)).toBe(true)
    expect(isTypingTarget(div)).toBe(false)
  })
})

describe('global kisayollar', () => {
  it('g r egitimlere, g m modellere gider', async () => {
    const user = userEvent.setup()
    renderWithProviders(<Harness />, { route: '/app' })
    await user.keyboard('gr')
    await waitFor(() => expect(screen.getByTestId('where')).toHaveTextContent('/app/runs'))
    await user.keyboard('gm')
    await waitFor(() => expect(screen.getByTestId('where')).toHaveTextContent('/app/models'))
  })

  it('bir alana yazarken gezinme yapmaz', async () => {
    const user = userEvent.setup()
    renderWithProviders(<Harness />, { route: '/app' })
    await user.click(screen.getByLabelText('alan'))
    await user.keyboard('gr')
    expect(screen.getByTestId('where')).toHaveTextContent('/app')
    expect(screen.getByTestId('where')).not.toHaveTextContent('/app/runs')
  })

  it('? aranabilir kisayol penceresini acar', async () => {
    const user = userEvent.setup()
    renderWithProviders(<Harness />, { route: '/app' })
    await user.keyboard('?')
    const dialog = await screen.findByRole('dialog')
    expect(dialog).toHaveTextContent(/keyboard shortcuts|klavye kisayollari/i)
    const search = screen.getByRole('textbox', { name: /search shortcuts|kisayol ara/i })
    await user.type(search, 'models')
    expect(screen.getByText(/go to models|modeller sayfasina git/i)).toBeInTheDocument()
    expect(screen.queryByText(/go to exports|disa aktarimlar sayfasina git/i)).toBeNull()
  })

  it('komut paleti sayfalarin kisayolunu ipucu olarak gosterir', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(
        async () =>
          new Response(JSON.stringify({ items: [], total: 0 }), {
            status: 200,
            headers: { 'content-type': 'application/json' },
          }),
      ),
    )
    const user = userEvent.setup()
    renderWithProviders(<CommandPalette />)
    await user.keyboard('{Meta>}k{/Meta}')
    const option = await screen.findByRole('option', { name: /^(models|modeller)/i })
    expect(option).toHaveTextContent(/g m/i)
  })
})
