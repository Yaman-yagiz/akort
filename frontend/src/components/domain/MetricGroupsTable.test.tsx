import { screen, within } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { MetricGroupsTable } from './MetricGroupsTable'
import { renderWithProviders } from '@/test/utils'

// The version from the screenshot (Qwen2.5-1.5B SOC Triyaj v1).
const METRICS = {
  'eval/loss': 0.017060138285160065,
  'train/loss': 0.0003,
  'train/total_flos': 3422138925081600.0,
  'eval/steps_per_second': 0.829,
  'eval/samples_per_second': 0.829,
}

describe('MetricGroupsTable', () => {
  it('does not squeeze metric names; writes a large number in scientific notation', () => {
    renderWithProviders(<MetricGroupsTable metrics={METRICS} primaryKey="eval/loss" />)
    const groups = screen.getByTestId('metric-groups')
    // The name cell used to become "t…" / "e…" with `max-w-0`.
    expect(groups.querySelector('.max-w-0')).toBeNull()
    for (const key of Object.keys(METRICS)) {
      const name = within(groups).getByText(key)
      expect(name).toHaveAttribute('title', key)
      // The name is in the grid column that takes the remaining width.
      expect(name.closest('[class*="grid-cols-[minmax(0,1fr)_auto]"]')).not.toBeNull()
    }
    const flops = within(groups).getByTitle(String(METRICS['train/total_flos']))
    expect(flops.textContent).toMatch(/e15/)
    expect(flops.textContent).not.toMatch(/081/)
  })
})
