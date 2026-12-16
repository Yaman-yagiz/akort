import { renderHook } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { formatPageTitle, usePageTitle } from './usePageTitle'

describe('formatPageTitle', () => {
  it('"Sayfa adi · Urun adi" bicimi', () => {
    expect(formatPageTitle('Eğitimler', 'Akort')).toBe('Eğitimler · Akort')
  })

  it('sayfa adi yoksa ya da urun adiyla ayniysa yalnizca urun adi', () => {
    expect(formatPageTitle(undefined, 'Akort')).toBe('Akort')
    expect(formatPageTitle('  ', 'Akort')).toBe('Akort')
    expect(formatPageTitle('Akort', 'Akort')).toBe('Akort')
  })
})

describe('usePageTitle', () => {
  it('document.title i gunceller', () => {
    const { rerender } = renderHook(({ page }) => usePageTitle(page), {
      initialProps: { page: 'Datasets' },
    })
    expect(document.title).toBe('Datasets · Akort')
    rerender({ page: 'Models' })
    expect(document.title).toBe('Models · Akort')
  })
})
