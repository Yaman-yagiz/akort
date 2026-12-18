import { act, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import i18n from '@/i18n'
import { en } from '@/i18n/en'
import { tr } from '@/i18n/tr'
import LandingPage from '@/pages/LandingPage'
import { renderWithProviders } from '@/test/utils'
import { NumberField, Select } from './controls'
import { ToastViewport, toast, useToastStore } from './feedback'

/**
 * Real bug (BUG-ui-14): accessible names were hard-coded. In the Turkish
 * UI the screen reader read "Filter options", "Clear", "+"; in the English
 * UI the notification close button was "Kapat". The landing page wrote a
 * fixed "local-docker / mock" regardless of the running provider.
 */

beforeEach(async () => {
  await act(async () => {
    await i18n.changeLanguage('tr')
  })
})

afterEach(async () => {
  vi.unstubAllGlobals()
  useToastStore.setState({ toasts: [] })
  await act(async () => {
    await i18n.changeLanguage('en')
  })
})

describe('accessible names come from i18n', () => {
  it('Select search box and clear button', async () => {
    const items = Array.from({ length: 12 }, (_, index) => ({
      value: `v${index}`,
      label: `Secenek ${index}`,
      text: `Secenek ${index}`,
    }))
    render(<Select aria-label="Uzun" value="v0" items={items} onChange={() => {}} />)
    await userEvent.click(screen.getByRole('button', { name: /Uzun/ }))

    const search = screen.getByLabelText(tr.app.filterOptions)
    await userEvent.type(search, '11')
    expect(screen.getByRole('button', { name: tr.app.clear })).toBeInTheDocument()
    expect(screen.queryByLabelText('Filter options')).toBeNull()
  })

  it('NumberField increment/decrement buttons', () => {
    render(<NumberField aria-label="Sayi" value={4} onValueChange={() => {}} />)
    expect(screen.getByRole('button', { name: tr.app.increase })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: tr.app.decrease })).toBeInTheDocument()
  })

  it('the notification close button in the UI language', async () => {
    await act(async () => {
      await i18n.changeLanguage('en')
    })
    render(<ToastViewport />)
    act(() => toast('ok', 'Kaydedildi'))
    expect(screen.getByRole('button', { name: en.app.close })).toBeInTheDocument()
  })
})

describe('landing page', () => {
  it('does not write an invented fixed value for the provider', () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response(JSON.stringify({ status: 'ready', checks: {} }))),
    )
    renderWithProviders(<LandingPage />, { route: '/' })
    expect(screen.queryByText(/local-docker \/ mock/)).toBeNull()
    expect(screen.getByText(tr.app.computeProviderPublic)).toBeInTheDocument()
  })
})
