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

describe('ConfigForm: etiket ve yardim metinleri i18n dosyasindan', () => {
  afterEach(async () => {
    await i18n.changeLanguage('en')
  })

  it('ham sema basligini degil cevrili etiketi ve Turkce yardimi gosterir', async () => {
    await i18n.changeLanguage('tr')
    mount()

    expect(screen.getByText(tr.trainingForm.params.max_steps)).toBeInTheDocument()
    expect(screen.getByText(tr.trainingForm.params.lora_dropout)).toBeInTheDocument()
    expect(screen.queryByText('Max Steps')).toBeNull()
    expect(screen.queryByText('Lora Dropout')).toBeNull()

    // Satir alti ipucu: aciklamanin ilk cumlesi, dogru Turkce yazimla.
    const firstSentence = tr.hyper.learning_rate.what.split('. ')[0]!
    expect(screen.getByText(new RegExp(firstSentence.slice(0, 30)))).toBeInTheDocument()

    // (i) dugmesi etkiyi ve notu acar.
    await userEvent.click(screen.getByRole('button', { name: /^learning_rate:/ }))
    expect(screen.getByText(tr.hyper.learning_rate.effect)).toBeInTheDocument()
    expect(screen.getByText(tr.hyper.learning_rate.note)).toBeInTheDocument()
  })

  it('Ingilizce arayuzde Ingilizce yardim metni gosterir', async () => {
    mount()
    await userEvent.click(screen.getByRole('button', { name: /^lora_dropout:/ }))
    expect(screen.getByText(en.hyper.lora_dropout.effect)).toBeInTheDocument()
  })

  it('sunucunun dolduracagi bos alan "otomatik", digerleri "istege bagli" der', async () => {
    // lora_dropout bos birakilinca arka uca gore secilir (Unsloth 0, HF 0.05).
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

  it('sabit enum degerini okunur etiketle gosterir; gonderilen deger degismez', async () => {
    // Turkce arayuzde `quantization: none` "none" olarak, cevrilmemis bir
    // kelime gibi gorunuyordu. Etiket cevrilir; secenegin degeri ayni kalir.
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
    // Eslemesi olmayan teknik kimlik oldugu gibi kalir.
    const optim = screen.getByRole('button', {
      name: new RegExp(`^${tr.trainingForm.params.optim}`),
    })
    expect(optim).toHaveTextContent('adamw_torch')
    // Secili deger dugmede etiketiyle; secenek listesinde de etiket, deger ayni.
    const trigger = screen.getByRole('button', { name: tr.trainingForm.params.quantization })
    expect(trigger).toHaveTextContent(tr.configValue.quantization.none)
    await userEvent.click(trigger)
    const none = await screen.findByRole('option', { name: tr.configValue.quantization.none })
    expect(none).toHaveAttribute('aria-selected', 'true')
    expect(screen.queryByRole('option', { name: 'none' })).toBeNull()
  })

  it('LLM sablonlarinin otomatik quantization varsayilani okunur etiketle secili gelir', async () => {
    // Varsayilan `auto`: sigarsa bf16 LoRA, sigmazsa QLoRA (on kontrol cozer).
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

  it('egitim arka ucu secenekleri anlamlariyla etiketlenir', async () => {
    // auto / hf / unsloth kisaltmalari; etiket neyin kosacagini soyler.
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
    // Etiketin yaninda teknik anahtar da yazar ("Egitim arka ucu training_backend").
    const trigger = screen.getByRole('button', {
      name: new RegExp(`^${tr.trainingForm.params.training_backend}`),
    })
    expect(trigger).toHaveTextContent(tr.configValue.training_backend.auto)
    await userEvent.click(trigger)
    expect(
      await screen.findByRole('option', { name: tr.configValue.training_backend.unsloth }),
    ).toBeInTheDocument()
    // Yardim metni de var (hyper.training_backend).
    expect(tr.hyper.training_backend.what.length).toBeGreaterThan(20)
  })
})

describe('ConfigForm: metin listeleri', () => {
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

  it('ornek istemler satir basina bir deger olarak duzenlenir', async () => {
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
    // Yeni satir acilabilmeli; bos satirlar gonderilmez.
    await userEvent.type(box, '{enter}{enter}Bu e-posta oltalama mi?')
    expect(current().sample_prompts).toEqual([
      'Bu log satirinda hangi saldiri var?',
      'Bu e-posta oltalama mi?',
    ])
    expect(
      screen.getByText(new RegExp(i18n.t('trainingForm.listMax', { max: 20 }))),
    ).toBeInTheDocument()
  })

  it('hedef moduller yalnizca custom preset secilince gorunur', async () => {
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

describe('ConfigForm: deger alanlari', () => {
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

  it('anahtar mantiksal deger, sayi alani sayi, bos alan null, metin alani metin yazar', async () => {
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
