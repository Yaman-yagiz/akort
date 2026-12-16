import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { ConfusionMatrix } from './SimpleCharts'

describe('Karisiklik matrisi', () => {
  it('her hucrenin yazisi ink, zemini en cok %55 (her yogunlukta AA)', () => {
    render(
      <ConfusionMatrix
        labels={['normal', 'saldiri']}
        matrix={[
          [28, 2],
          [7, 8],
        ]}
      />,
    )
    for (const value of ['28', '2', '7', '8']) {
      const cell = screen.getByRole('button', { name: value })
      expect(cell.style.color).toBe('hsl(var(--ink))')
      const alpha = Number(/\/ ([\d.]+)\)/.exec(cell.style.background)?.[1])
      expect(alpha).toBeLessThanOrEqual(0.55)
    }
  })
})
