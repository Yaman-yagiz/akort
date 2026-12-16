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
 * Gercek hata (BUG-ui-14): erisilebilir adlar koda gomuluydu. Turkce
 * arayuzde ekran okuyucu "Filter options", "Clear", "+" okuyordu; Ingilizce
 * arayuzde bildirim kapatma dugmesi "Kapat" idi. Karsilama sayfasi ise
 * calisan saglayicidan bagimsiz olarak sabit "local-docker / mock" yaziyordu.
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

describe('erisilebilir adlar i18n den gelir', () => {
  it('Select arama kutusu ve temizle dugmesi', async () => {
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

  it('NumberField artir/azalt dugmeleri', () => {
    render(<NumberField aria-label="Sayi" value={4} onValueChange={() => {}} />)
    expect(screen.getByRole('button', { name: tr.app.increase })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: tr.app.decrease })).toBeInTheDocument()
  })

  it('bildirim kapatma dugmesi arayuz dilinde', async () => {
    await act(async () => {
      await i18n.changeLanguage('en')
    })
    render(<ToastViewport />)
    act(() => toast('ok', 'Kaydedildi'))
    expect(screen.getByRole('button', { name: en.app.close })).toBeInTheDocument()
  })
})

describe('karsilama sayfasi', () => {
  it('saglayici icin uydurma sabit deger yazmaz', () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response(JSON.stringify({ status: 'ready', checks: {} }))),
    )
    renderWithProviders(<LandingPage />, { route: '/' })
    expect(screen.queryByText(/local-docker \/ mock/)).toBeNull()
    expect(screen.getByText(tr.app.computeProviderPublic)).toBeInTheDocument()
  })
})
