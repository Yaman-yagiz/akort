import { screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { useState } from 'react'
import { afterEach, describe, expect, it } from 'vitest'
import { ConfigForm } from './ConfigForm'
import i18n from '@/i18n'
import { en } from '@/i18n/en'
import { tr } from '@/i18n/tr'
import { renderWithProviders } from '@/test/utils'

const SCHEMA = {
  properties: {
    learning_rate: { type: 'number', title: 'Learning Rate', default: 0.0002, minimum: 0 },
    max_steps: { type: 'integer', title: 'Max Steps', default: null },
    lora_dropout: { type: 'number', title: 'Lora Dropout', default: 0.05 },
  },
}

function mount() {
  renderWithProviders(
    <ConfigForm
      schema={SCHEMA as never}
      values={{ learning_rate: 0.0002, max_steps: null, lora_dropout: 0.05 }}
      onChange={() => {}}
      showAdvanced
    />,
  )
}

describe('ConfigForm: labels and help texts from the i18n file', () => {
  afterEach(async () => {
    await i18n.changeLanguage('en')
  })

  it('shows the translated label and Turkish help, not the raw schema title', async () => {
    await i18n.changeLanguage('tr')
    mount()

    expect(screen.getByText(tr.trainingForm.params.max_steps)).toBeInTheDocument()
    expect(screen.getByText(tr.trainingForm.params.lora_dropout)).toBeInTheDocument()
    expect(screen.queryByText('Max Steps')).toBeNull()
    expect(screen.queryByText('Lora Dropout')).toBeNull()

    // Hint under the row: the first sentence of the description, in correct Turkish spelling.
    const firstSentence = tr.hyper.learning_rate.what.split('. ')[0]!
    expect(screen.getByText(new RegExp(firstSentence.slice(0, 30)))).toBeInTheDocument()

    // The (i) button opens the effect and the note.
    await userEvent.click(screen.getByRole('button', { name: /^learning_rate:/ }))
    expect(screen.getByText(tr.hyper.learning_rate.effect)).toBeInTheDocument()
    expect(screen.getByText(tr.hyper.learning_rate.note)).toBeInTheDocument()
  })

  it('shows English help text in the English UI', async () => {
    mount()
    await userEvent.click(screen.getByRole('button', { name: /^lora_dropout:/ }))
    expect(screen.getByText(en.hyper.lora_dropout.effect)).toBeInTheDocument()
  })

  it('an empty field the server fills says "automatic", the others say "optional"', async () => {
    // An empty lora_dropout is chosen by the backend (Unsloth 0, HF 0.05).
    await i18n.changeLanguage('tr')
    renderWithProviders(
      <ConfigForm
        schema={
          {
            properties: {
              max_steps: { anyOf: [{ type: 'integer' }, { type: 'null' }], default: null },
              lora_dropout: {
                anyOf: [{ type: 'number', minimum: 0, maximum: 0.5 }, { type: 'null' }],
                default: null,
              },
            },
          } as never
        }
        values={{ max_steps: null, lora_dropout: null }}
        onChange={() => {}}
        showAdvanced
      />,
    )
    expect(screen.getByPlaceholderText(tr.trainingForm.autoPlaceholders.lora_dropout)).toHaveValue(
      null,
    )
    expect(screen.getByPlaceholderText(tr.app.optional)).toBeInTheDocument()
  })

  it('shows a fixed enum value with a readable label; the submitted value does not change', async () => {
    // In the Turkish UI `quantization: none` showed as "none", like an untranslated
    // word. The label is translated; the option's value stays the same.
    await i18n.changeLanguage('tr')
    renderWithProviders(
      <ConfigForm
        schema={
          {
            properties: {
              quantization: { enum: ['4bit-nf4', '8bit', 'none'], default: '4bit-nf4' },
              optim: { enum: ['adamw_torch', 'paged_adamw_8bit'], default: 'adamw_torch' },
            },
          } as never
        }
        values={{ quantization: 'none', optim: 'adamw_torch' }}
        onChange={() => {}}
        showAdvanced
      />,
    )
    // A technical id without a mapping stays as it is.
    const optim = screen.getByRole('button', {
      name: new RegExp(`^${tr.trainingForm.params.optim}`),
    })
    expect(optim).toHaveTextContent('adamw_torch')
    // Selected value: its label on the button; the option list shows the label, same value.
    const trigger = screen.getByRole('button', { name: tr.trainingForm.params.quantization })
    expect(trigger).toHaveTextContent(tr.configValue.quantization.none)
    await userEvent.click(trigger)
    const none = await screen.findByRole('option', { name: tr.configValue.quantization.none })
    expect(none).toHaveAttribute('aria-selected', 'true')
    expect(screen.queryByRole('option', { name: 'none' })).toBeNull()
  })

  it('the automatic quantization default of LLM templates is preselected with a readable label', async () => {
    // Default `auto`: bf16 LoRA if it fits, QLoRA if not (the preflight check decides).
    await i18n.changeLanguage('tr')
    renderWithProviders(
      <ConfigForm
        schema={
          {
            properties: {
              quantization: { enum: ['auto', '4bit-nf4', '8bit', 'none'], default: 'auto' },
            },
          } as never
        }
        values={{ quantization: 'auto' }}
        onChange={() => {}}
        showAdvanced
      />,
    )
    const trigger = screen.getByRole('button', { name: tr.trainingForm.params.quantization })
    expect(trigger).toHaveTextContent(tr.configValue.quantization.auto)
  })

  it('training backend options are labeled with their meaning', async () => {
    // auto / hf / unsloth abbreviations; the label says what will run.
    await i18n.changeLanguage('tr')
    renderWithProviders(
      <ConfigForm
        schema={
          {
            properties: {
              training_backend: { enum: ['auto', 'hf', 'unsloth'], default: 'auto' },
            },
          } as never
        }
        values={{ training_backend: 'auto' }}
        onChange={() => {}}
        showAdvanced
      />,
    )
    // The technical key is written next to the label ("Egitim arka ucu training_backend").
    const trigger = screen.getByRole('button', {
      name: new RegExp(`^${tr.trainingForm.params.training_backend}`),
    })
    expect(trigger).toHaveTextContent(tr.configValue.training_backend.auto)
    await userEvent.click(trigger)
    expect(
      await screen.findByRole('option', { name: tr.configValue.training_backend.unsloth }),
    ).toBeInTheDocument()
    // There is help text too (hyper.training_backend).
    expect(tr.hyper.training_backend.what.length).toBeGreaterThan(20)
  })
})

describe('ConfigForm: text lists', () => {
  const LIST_SCHEMA = {
    properties: {
      target_modules_preset: {
        enum: ['attention', 'attention+mlp', 'all-linear', 'custom'],
        default: 'attention+mlp',
      },
      target_modules: { type: 'array', items: { type: 'string' }, default: [], maxItems: 32 },
      sample_prompts: {
        type: 'array',
        items: { type: 'string' },
        default: ['Bu log satirinda hangi saldiri var?'],
        maxItems: 20,
      },
    },
  }

  function Harness({ initial }: { initial: Record<string, unknown> }) {
    const [values, setValues] = useState(initial)
    return (
      <>
        <ConfigForm
          schema={LIST_SCHEMA as never}
          values={values}
          onChange={(key, value) => setValues((previous) => ({ ...previous, [key]: value }))}
          showAdvanced
        />
        <output data-testid="values">{JSON.stringify(values)}</output>
      </>
    )
  }

  function current(): Record<string, unknown> {
    return JSON.parse(screen.getByTestId('values').textContent ?? '{}')
  }

  it('sample prompts are edited as one value per line', async () => {
    renderWithProviders(
      <Harness
        initial={{
          target_modules_preset: 'attention+mlp',
          target_modules: [],
          sample_prompts: ['Bu log satirinda hangi saldiri var?'],
        }}
      />,
    )
    const box = screen.getByDisplayValue('Bu log satirinda hangi saldiri var?')
    // A new line must be possible; empty lines are not sent.
    await userEvent.type(box, '{enter}{enter}Bu e-posta oltalama mi?')
    expect(current().sample_prompts).toEqual([
      'Bu log satirinda hangi saldiri var?',
      'Bu e-posta oltalama mi?',
    ])
    expect(
      screen.getByText(new RegExp(i18n.t('trainingForm.listMax', { max: 20 }))),
    ).toBeInTheDocument()
  })

  it('target modules are shown only when the custom preset is selected', async () => {
    renderWithProviders(
      <Harness
        initial={{ target_modules_preset: 'attention+mlp', target_modules: [], sample_prompts: [] }}
      />,
    )
    expect(screen.queryByText('target_modules')).toBeNull()
    await userEvent.click(
      screen.getByRole('button', {
        name: new RegExp(`^${i18n.t('trainingForm.params.target_modules_preset')}`),
      }),
    )
    await userEvent.click(await screen.findByRole('option', { name: 'custom' }))
    expect(screen.getByText('target_modules')).toBeInTheDocument()
    const boxes = screen.getAllByPlaceholderText(i18n.t('trainingForm.listPlaceholder'))
    await userEvent.type(boxes[0]!, 'q_proj{enter}v_proj')
    expect(current().target_modules).toEqual(['q_proj', 'v_proj'])
  })
})

describe('ConfigForm: value fields', () => {
  const VALUE_SCHEMA = {
    properties: {
      packing: { type: 'boolean', default: false },
      num_epochs: { type: 'number', default: 3 },
      max_steps: { anyOf: [{ type: 'integer' }, { type: 'null' }], default: null },
      system_prompt: { anyOf: [{ type: 'string' }, { type: 'null' }], default: null },
    },
  }

  function Harness() {
    const [values, setValues] = useState<Record<string, unknown>>({
      packing: false,
      num_epochs: 3,
      max_steps: null,
      system_prompt: null,
    })
    return (
      <>
        <ConfigForm
          schema={VALUE_SCHEMA as never}
          values={values}
          onChange={(key, value) => setValues((previous) => ({ ...previous, [key]: value }))}
          showAdvanced
        />
        <output data-testid="values">{JSON.stringify(values)}</output>
      </>
    )
  }

  const current = () => JSON.parse(screen.getByTestId('values').textContent ?? '{}')

  it('a switch writes a boolean, a number field a number, an empty field null, a text field text', async () => {
    renderWithProviders(<Harness />)

    await userEvent.click(screen.getByRole('switch', { name: /packing/ }))
    expect(current().packing).toBe(true)

    const epochs = screen.getByRole('spinbutton', { name: /num_epochs/ })
    await userEvent.clear(epochs)
    expect(current().num_epochs).toBeNull()
    await userEvent.type(epochs, '5')
    expect(current().num_epochs).toBe(5)

    await userEvent.type(screen.getByRole('spinbutton', { name: /max_steps/ }), '200')
    expect(current().max_steps).toBe(200)

    await userEvent.type(screen.getByRole('textbox', { name: /system_prompt/ }), 'Kisa cevap ver')
    expect(current().system_prompt).toBe('Kisa cevap ver')
  })
})
