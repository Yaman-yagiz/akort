import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import { VramGauge } from './VramGauge'

const RED_ESTIMATE = {
  total_mb: 9800,
  capacity_mb: 8188,
  zone: 'red' as const,
  utilization: 1.19,
  fits: false,
  method: 'calibrated',
  breakdown: {
    model_weights_mb: 4200,
    activations_mb: 3200,
    optimizer_state_mb: 600,
    gradients_mb: 300,
    lora_params_mb: 300,
    overhead_mb: 800,
  },
  suggestions: [
    {
      code: 'reduce_seq_len',
      message: "max_seq_length'i 512'e dusurun.",
      field: 'max_seq_length',
      value: 512,
    },
  ],
}

describe('VramGauge', () => {
  it('shows the host RAM need for an Unsloth estimate, not for others', () => {
    const { rerender } = render(
      <VramGauge estimate={{ ...RED_ESTIMATE, zone: 'green', host_ram_mb: 4492 }} />,
    )
    expect(screen.getByText(/Estimated host RAM \(Unsloth\): 4\.39 GiB/)).toBeInTheDocument()
    rerender(<VramGauge estimate={{ ...RED_ESTIMATE, zone: 'green', host_ram_mb: null }} />)
    expect(screen.queryByText(/host RAM/)).toBeNull()
  })

  it('breakdown labels in the UI language', () => {
    // The labels were fixed ASCII Turkish ("Agirliklar", "Ek yuk").
    render(<VramGauge estimate={RED_ESTIMATE} />)
    expect(screen.getByText(/^Weights/)).toBeInTheDocument()
    expect(screen.getByText(/^Overhead/)).toBeInTheDocument()
    expect(screen.queryByText(/Agirliklar|Ek yuk/)).toBeNull()
  })

  it('shows an estimate above capacity as a red zone', () => {
    render(<VramGauge estimate={RED_ESTIMATE} />)
    expect(screen.getByText(/Over capacity/)).toBeInTheDocument()
    expect(screen.getByText(/9.57 GiB/)).toBeInTheDocument()
  })

  it('shows a concrete suggestion that can be applied', async () => {
    const onApply = vi.fn()
    render(<VramGauge estimate={RED_ESTIMATE} onApplySuggestion={onApply} />)
    // The suggestion comes from the server in ASCII Turkish; it is built in the UI
    // language from the code and the suggested value.
    expect(screen.getByText('Lower max_seq_length to 512.')).toBeInTheDocument()
    expect(screen.queryByText(/dusurun/)).not.toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: /Apply/ }))
    expect(onApply).toHaveBeenCalledWith({ max_seq_length: 512 })
  })

  it("a batch suggestion raises accumulation by the same ratio (the server's patch)", async () => {
    const onApply = vi.fn()
    const estimate = {
      ...RED_ESTIMATE,
      suggestions: [
        {
          code: 'reduce_batch',
          message: '.',
          field: 'per_device_batch_size',
          value: 1,
          fix: { per_device_batch_size: 1, gradient_accumulation_steps: 16 },
        },
      ],
    }
    render(<VramGauge estimate={estimate} onApplySuggestion={onApply} />)
    await userEvent.click(screen.getByRole('button', { name: /Apply/ }))
    expect(onApply).toHaveBeenCalledWith({
      per_device_batch_size: 1,
      gradient_accumulation_steps: 16,
    })
  })

  it('shows no suggestion in the safe zone', () => {
    render(
      <VramGauge
        estimate={{ ...RED_ESTIMATE, zone: 'green', utilization: 0.5, suggestions: [] }}
      />,
    )
    expect(screen.getByText(/Safe/)).toBeInTheDocument()
    expect(screen.queryByText(/Suggestions/)).not.toBeInTheDocument()
  })
})
