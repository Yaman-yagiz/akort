import { renderHook } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { formatPageTitle, usePageTitle } from './usePageTitle'

describe('formatPageTitle', () => {
  it('"Page name · Product name" format', () => {
    expect(formatPageTitle('Eğitimler', 'Akort')).toBe('Eğitimler · Akort')
  })

  it('only the product name when there is no page name or it equals the product name', () => {
    expect(formatPageTitle(undefined, 'Akort')).toBe('Akort')
    expect(formatPageTitle('  ', 'Akort')).toBe('Akort')
    expect(formatPageTitle('Akort', 'Akort')).toBe('Akort')
  })
})

describe('usePageTitle', () => {
  it('updates document.title', () => {
    const { rerender } = renderHook(({ page }) => usePageTitle(page), {
      initialProps: { page: 'Datasets' },
    })
    expect(document.title).toBe('Datasets · Akort')
    rerender({ page: 'Models' })
    expect(document.title).toBe('Models · Akort')
  })
})
