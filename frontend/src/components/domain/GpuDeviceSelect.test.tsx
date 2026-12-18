import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import i18n from '@/i18n'
import { GpuDeviceSelect } from './GpuDeviceSelect'
import { formatVram } from '@/lib/format'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

const CARDS = [
  { index: 0, name: 'NVIDIA GeForce RTX 4090', memory_total_mb: 24_564, memory_used_mb: 900 },
  { index: 1, name: 'NVIDIA GeForce RTX 3060', memory_total_mb: 12_288 },
]

describe('GpuDeviceSelect', () => {
  it('is not drawn at all on a single-card machine (Arch RTX 4060, Spark GB10)', () => {
    const { container } = render(
      <GpuDeviceSelect devices={[CARDS[0]!]} value={null} onChange={() => {}} />,
    )
    expect(container).toBeEmptyDOMElement()
  })

  it('offers Automatic and each card with its name, memory and utilization', async () => {
    const onChange = vi.fn()
    render(<GpuDeviceSelect devices={CARDS} value={null} onChange={onChange} />)
    const trigger = screen.getByRole('button')
    expect(trigger).toHaveTextContent(t('gpuDevices.auto'))
    await userEvent.click(trigger)
    const labels = screen.getAllByRole('option').map((option) => option.textContent)
    expect(labels[1]).toBe(
      [
        'GPU 0',
        'NVIDIA GeForce RTX 4090',
        formatVram(24_564),
        t('gpuDevices.inUse', { used: formatVram(900) }),
      ].join(' · '),
    )
    expect(labels[2]).toBe(`GPU 1 · NVIDIA GeForce RTX 3060 · ${formatVram(12_288)}`)
    await userEvent.click(screen.getAllByRole('option')[2]!)
    expect(onChange).toHaveBeenLastCalledWith(1)
  })

  it('sets the card choice back to Automatic', async () => {
    const onChange = vi.fn()
    render(<GpuDeviceSelect devices={CARDS} value={1} onChange={onChange} />)
    await userEvent.click(screen.getByRole('button'))
    await userEvent.click(screen.getAllByRole('option')[0]!)
    expect(onChange).toHaveBeenLastCalledWith(null)
  })
})
