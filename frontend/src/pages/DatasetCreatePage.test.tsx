import { screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { Route, Routes, useLocation } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import DatasetCreatePage from './DatasetCreatePage'
import { apiError, stubApi as stubRoutes } from '@/components/domain/lifecycle.testing'
import { useToastStore } from '@/components/ui/feedback'
import i18n from '@/i18n'
import { renderWithProviders } from '@/test/utils'
import { useUiStore } from '@/store/ui'

const PROJECT_ID = '11111111-1111-1111-1111-111111111111'
const VERSION_ID = '33333333-3333-3333-3333-333333333333'

const FORMATS = [
  {
    format: 'instruction',
    modality: 'text',
    task_type: 'llm-sft',
    required_keys: ['instruction', 'output'],
    example: '{"instruction": "...", "input": "... | null", "output": "..."}',
    templates: [{ key: 'llm-sft-lora', name: 'LLM SFT (QLoRA/LoRA)' }],
    sample_available: true,
  },
  {
    format: 'messages',
    modality: 'text',
    task_type: 'llm-sft',
    required_keys: ['messages'],
    example: '{"messages": [{"role": "user", "content": "..."}]}',
    templates: [{ key: 'llm-sft-lora', name: 'LLM SFT (QLoRA/LoRA)' }],
    sample_available: true,
  },
  {
    format: 'text-classification',
    modality: 'text',
    task_type: 'text-classification',
    required_keys: ['label', 'text'],
    example: '{"text": "...", "label": "..."}',
    templates: [{ key: 'text-classification', name: 'Metin Siniflandirma' }],
    sample_available: false,
  },
]

const MESSAGES_DETECTION = {
  detected: 'messages',
  candidates: [
    {
      format: 'messages',
      matched_rows: 2,
      match_ratio: 1,
      specificity: 1,
      valid_rows: 2,
      checked_rows: 2,
      errors: [],
      templates: [{ key: 'llm-sft-lora', name: 'LLM SFT (QLoRA/LoRA)' }],
    },
  ],
  sampled_rows: 2,
  parse_errors: [],
  columns: ['messages'],
  preview: [
    { messages: '[{"role": "user", "content": "Merhaba"}]' },
    { messages: '[{"role": "user", "content": "Nasilsin"}]' },
  ],
}

interface Call {
  path: string
  method: string
  body: unknown
}

function apiMock(routes: Record<string, unknown | ((body: unknown) => unknown)>, calls: Call[]) {
  return vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = new URL(typeof input === 'string' ? input : input.toString(), 'http://test')
    let body: unknown = init?.body
    if (typeof init?.body === 'string') body = JSON.parse(init.body)
    calls.push({ path: url.pathname, method: init?.method ?? 'GET', body })
    const match = Object.keys(routes).find((pattern) => url.pathname.endsWith(pattern))
    if (!match) {
      return new Response(JSON.stringify({ code: 'not_found', message: 'yok', detail: {} }), {
        status: 404,
        headers: { 'content-type': 'application/json' },
      })
    }
    const handler = routes[match]
    const payload = typeof handler === 'function' ? handler(body) : handler
    if (typeof payload === 'string') {
      return new Response(payload, {
        status: 200,
        headers: { 'content-type': 'application/x-ndjson' },
      })
    }
    return new Response(JSON.stringify(payload), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    })
  })
}

const MESSAGES_FILE = [
  '{"messages": [{"role": "user", "content": "Merhaba"}, {"role": "assistant", "content": "Selam"}]}',
  '{"messages": [{"role": "user", "content": "Nasilsin"}, {"role": "assistant", "content": "Iyiyim"}]}',
].join('\n')

describe('Dataset creation: file first', () => {
  beforeEach(() => {
    useUiStore.setState({ activeProjectId: PROJECT_ID })
  })
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('choosing a file detects the format, previews it and fills the form', async () => {
    const calls: Call[] = []
    vi.stubGlobal(
      'fetch',
      apiMock(
        {
          '/v1/dataset-formats/detect': MESSAGES_DETECTION,
          '/v1/dataset-formats': FORMATS,
          '/v1/datasets': { id: 'd1', latest_version: { id: VERSION_ID } },
          [`/v1/dataset-versions/${VERSION_ID}/files`]: { id: 'f1' },
          [`/v1/dataset-versions/${VERSION_ID}/validate`]: { status: 'validating' },
        },
        calls,
      ),
    )
    renderWithProviders(<DatasetCreatePage />)

    const file = new File([MESSAGES_FILE], 'soc_triage.jsonl', { type: 'application/x-ndjson' })
    await userEvent.upload(screen.getByLabelText('Upload file'), file)

    expect(await screen.findByText('Detected format: messages')).toBeInTheDocument()
    expect(screen.getByText(/2\/2 sample lines pass/)).toBeInTheDocument()
    expect(screen.getByText('First 2 lines')).toBeInTheDocument()
    expect(screen.getAllByText(/Merhaba/).length).toBeGreaterThan(0)

    // Only the head of the file is sent to the server.
    const detect = calls.find((call) => call.path.endsWith('/v1/dataset-formats/detect'))
    expect((detect?.body as { sample: string }).sample).toContain('"role": "user"')

    // The name is filled from the file name, the format from detection.
    expect(screen.getByDisplayValue('soc_triage')).toBeInTheDocument()
    await waitFor(() => expect(screen.getByText(/messages · LLM SFT/)).toBeInTheDocument())

    await userEvent.click(screen.getByRole('button', { name: 'Start validation' }))
    await waitFor(() => {
      const created = calls.find((call) => call.path.endsWith('/v1/datasets'))
      expect(created?.body).toMatchObject({
        dataset_format: 'messages',
        modality: 'text',
        task_type: 'llm-sft',
        name: 'soc_triage',
      })
    })
  })

  it('asks for the format to be chosen by hand for a file that cannot be detected', async () => {
    const calls: Call[] = []
    vi.stubGlobal(
      'fetch',
      apiMock(
        {
          '/v1/dataset-formats/detect': {
            ...MESSAGES_DETECTION,
            detected: null,
            candidates: [],
            columns: ['foo'],
            preview: [{ foo: 1 }],
          },
          '/v1/dataset-formats': FORMATS,
        },
        calls,
      ),
    )
    renderWithProviders(<DatasetCreatePage />)

    const file = new File(['{"foo": 1}'], 'x.jsonl', { type: 'application/x-ndjson' })
    await userEvent.upload(screen.getByLabelText('Upload file'), file)

    expect(await screen.findByText('Format could not be detected')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Start validation' })).toBeDisabled()
  })

  it('validates the sum of the split ratios live', async () => {
    vi.stubGlobal('fetch', apiMock({ '/v1/dataset-formats': FORMATS }, []))
    renderWithProviders(<DatasetCreatePage />)

    expect(await screen.findByTestId('split-sum')).toHaveTextContent('Total 1.00')
    expect(
      screen.getByText(/Reproducible split: the same seed and the same content/),
    ).toBeInTheDocument()
    expect(screen.queryByText('Split hash')).toBeNull()

    const [train] = screen.getAllByRole('spinbutton')
    await userEvent.clear(train!)
    await userEvent.type(train!, '0.9')
    expect(screen.getByTestId('split-sum')).toHaveTextContent(
      'The ratios must add up to 1 (currently 1.10).',
    )
  })

  it('the format list comes from the server: all 13 formats with their required fields and sample row', async () => {
    // The form used to offer 7 fixed formats (with Turkish labels); the preference,
    // raw text, token, rerank, table and image formats that the templates accept
    // could not be created from the UI.
    const extra = [
      ['preference', 'text', ['chosen', 'prompt', 'rejected'], 'llm-orpo-lora'],
      ['raw-text', 'text', ['text'], 'llm-continued-pretrain'],
      ['token-classification', 'text', ['labels', 'tokens'], 'token-classification'],
      ['rerank-pair', 'text', ['document', 'label', 'query'], 'cross-encoder-rerank'],
      ['tabular', 'tabular', ['label'], 'tabular-classification'],
      ['image-classification', 'image', ['image_path', 'label'], 'vision-classification'],
    ].map(([format, modality, keys, template]) => ({
      format,
      modality,
      task_type: template,
      required_keys: keys,
      example: `{"ornek": "${format}"}`,
      templates: [{ key: template, name: `Sablon ${format}` }],
      sample_available: false,
    }))
    vi.stubGlobal('fetch', apiMock({ '/v1/dataset-formats': [...FORMATS, ...extra] }, []))
    renderWithProviders(<DatasetCreatePage />)

    await waitFor(() => expect(screen.getByText(/Select a format/)).toBeInTheDocument())
    await userEvent.click(
      screen
        .getAllByRole('button')
        .find((button) => button.getAttribute('aria-haspopup') === 'listbox')!,
    )
    for (const format of [
      'instruction',
      'messages',
      'text-classification',
      'preference',
      'raw-text',
      'token-classification',
      'rerank-pair',
      'tabular',
      'image-classification',
    ]) {
      expect(
        await screen.findByRole('option', { name: new RegExp(`^${format}\\b`) }),
      ).toBeInTheDocument()
    }
    await userEvent.click(screen.getByRole('option', { name: /^preference/ }))
    for (const key of ['chosen', 'prompt', 'rejected']) {
      expect(screen.getByText(key)).toBeInTheDocument()
    }
    expect(screen.getByText('{"ornek": "preference"}')).toBeInTheDocument()
  })

  it('downloads the sample file for a format', async () => {
    const calls: Call[] = []
    // jsdom lacks `URL.createObjectURL`; the original is restored at the end of the test.
    const original = { create: URL.createObjectURL, revoke: URL.revokeObjectURL }
    const createObjectURL = vi.fn(() => 'blob:ornek')
    URL.createObjectURL = createObjectURL
    URL.revokeObjectURL = vi.fn()
    // jsdom does not support navigation; it is enough that the download link was clicked.
    const click = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {})
    vi.stubGlobal(
      'fetch',
      apiMock(
        {
          '/v1/dataset-formats/instruction/sample': '{"instruction": "a", "output": "b"}\n',
          '/v1/dataset-formats': FORMATS,
        },
        calls,
      ),
    )
    renderWithProviders(<DatasetCreatePage />)

    await waitFor(() => expect(screen.getByText(/Select a format/)).toBeInTheDocument())
    await userEvent.click(
      screen
        .getAllByRole('button')
        .find((button) => button.getAttribute('aria-haspopup') === 'listbox')!,
    )
    await userEvent.click(await screen.findByRole('option', { name: /^instruction/ }))

    await userEvent.click(await screen.findByRole('button', { name: /Download sample file/ }))
    await waitFor(() => expect(createObjectURL).toHaveBeenCalled())
    expect(click).toHaveBeenCalled()
    expect(calls.some((call) => call.path.endsWith('/v1/dataset-formats/instruction/sample'))).toBe(
      true,
    )
    click.mockRestore()
    URL.createObjectURL = original.create
    URL.revokeObjectURL = original.revoke
  })
})

/* -------------------- Info, chunked upload and rejection paths -------------------- */

const t = (key: string, options?: Record<string, unknown>) => String(i18n.t(key, options))
const named = (label: string) => (name: string) => name.startsWith(label)

const TC_DETECTION = {
  ...MESSAGES_DETECTION,
  detected: 'text-classification',
  candidates: [
    {
      ...MESSAGES_DETECTION.candidates[0]!,
      format: 'text-classification',
      templates: [{ key: 'text-classification', name: 'Metin Siniflandirma' }],
    },
  ],
  columns: ['text', 'label'],
  preview: [{ text: 'saldiri', label: 'xss' }],
}

function DatasetPath() {
  const location = useLocation()
  return <p data-testid="dataset-path">{location.pathname + location.search}</p>
}

function mountCreate(extra: Record<string, unknown> = {}) {
  const api = stubRoutes({
    'GET /v1/dataset-formats': FORMATS,
    'POST /v1/dataset-formats/detect': TC_DETECTION,
    'POST /v1/datasets': { id: 'd1', latest_version: { id: VERSION_ID } },
    [`POST /v1/dataset-versions/${VERSION_ID}/files`]: { id: 'f1' },
    [`POST /v1/dataset-versions/${VERSION_ID}/validate`]: { status: 'validating' },
    ...extra,
  })
  renderWithProviders(
    <Routes>
      <Route path="/app/datasets/new" element={<DatasetCreatePage />} />
      <Route path="/app/datasets/:datasetId" element={<DatasetPath />} />
    </Routes>,
    { route: '/app/datasets/new' },
  )
  return api
}

async function chooseFile(file: File) {
  await userEvent.upload(screen.getByLabelText(t('datasets.upload')), file)
  await screen.findByText(t('trainingForm.dataset.detected', { format: 'text-classification' }))
  // Filled by format detection; the template name is in the UI language (not the server's name).
  const formatSelect = screen.getByRole('button', { name: named(t('datasets.format')) })
  await waitFor(() =>
    expect(formatSelect).toHaveTextContent(
      `text-classification · ${t('trainingForm.templateNames.text-classification')}`,
    ),
  )
  expect(formatSelect).not.toHaveTextContent('Metin Siniflandirma')
}

describe('Dataset creation: details, upload and rejections', () => {
  beforeEach(() => {
    useUiStore.setState({ activeProjectId: PROJECT_ID })
    useToastStore.setState({ toasts: [] })
  })
  afterEach(() => vi.unstubAllGlobals())

  it('details and split settings are sent; a file over 8 MiB is chunked; it goes to the dataset', async () => {
    const UPLOAD = 'up-1'
    const { calls } = mountCreate({
      [`POST /v1/dataset-versions/${VERSION_ID}/uploads`]: { id: UPLOAD },
      [`PUT /v1/dataset-versions/${VERSION_ID}/uploads/${UPLOAD}/chunks/1`]: {},
      [`PUT /v1/dataset-versions/${VERSION_ID}/uploads/${UPLOAD}/chunks/2`]: {},
      [`POST /v1/dataset-versions/${VERSION_ID}/uploads/${UPLOAD}/complete`]: {},
    })
    const line = '{"text": "saldiri girisimi", "label": "xss"}\n'
    const big = new File(
      [line.repeat(Math.ceil((8 * 1024 * 1024 + 10) / line.length))],
      'soc.jsonl',
    )
    await chooseFile(big)

    const name = screen.getByRole('textbox', { name: named(t('datasets.name')) })
    expect(name).toHaveValue('soc')
    await userEvent.clear(name)
    await userEvent.type(name, 'SOC loglari')
    await userEvent.type(
      screen.getByRole('textbox', { name: t('datasets.description') }),
      'Web logu',
    )
    await userEvent.click(screen.getByRole('button', { name: named(t('datasets.classification')) }))
    await userEvent.click(
      await screen.findByRole('option', { name: t('datasets.classifications.confidential') }),
    )
    await userEvent.type(screen.getByRole('textbox', { name: t('datasets.license') }), 'CC-BY-4.0')
    await userEvent.type(
      screen.getByRole('textbox', { name: t('datasets.retentionNote') }),
      '1 yil',
    )
    await userEvent.click(screen.getByRole('switch', { name: t('datasets.deidentified') }))
    const seed = screen.getByRole('spinbutton', { name: t('datasets.seed') })
    await userEvent.clear(seed)
    await userEvent.type(seed, '7')
    // Stratification by label is turned off.
    await userEvent.click(
      screen.getByRole('switch', { name: t('trainingForm.dataset.stratifyLabel') }),
    )

    await userEvent.click(screen.getByRole('button', { name: t('datasets.validate') }))
    expect(await screen.findByTestId('dataset-path')).toHaveTextContent('/app/datasets/d1')
    expect(useToastStore.getState().toasts.at(-1)?.title).toBe(t('datasets.created'))

    const post = (path: string) => calls.find((call) => call.path === path)
    expect(post('/v1/datasets')?.body).toEqual({
      project_id: PROJECT_ID,
      name: 'SOC loglari',
      description: 'Web logu',
      modality: 'text',
      task_type: 'text-classification',
      dataset_format: 'text-classification',
      license: 'CC-BY-4.0',
      classification: 'confidential',
      retention_note: '1 yil',
      deidentified: true,
      tags: [],
    })
    // A large file goes in chunks, in order, not in a single request.
    expect(post(`/v1/dataset-versions/${VERSION_ID}/files`)).toBeUndefined()
    expect(post(`/v1/dataset-versions/${VERSION_ID}/uploads`)?.body).toMatchObject({
      filename: 'soc.jsonl',
      role: 'raw',
      total_chunks: 2,
      total_size_bytes: big.size,
    })
    const order = calls
      .filter((call) => call.path.includes('/uploads/'))
      .map((call) => `${call.method} ${call.path.split(`${UPLOAD}/`)[1]}`)
    expect(order).toEqual(['PUT chunks/1', 'PUT chunks/2', 'POST complete'])
    expect(post(`/v1/dataset-versions/${VERSION_ID}/validate`)?.body).toEqual({
      split_config: {
        train_ratio: 0.8,
        validation_ratio: 0.1,
        test_ratio: 0.1,
        seed: 7,
        stratify_by: null,
        group_by: null,
      },
      leakage_threshold: 0.8,
    })
  })

  it('a save rejection is written above the button and the form stays', async () => {
    mountCreate({
      'POST /v1/datasets': apiError(
        409,
        'dataset_name_taken',
        'Bu projede ayni isimde veri seti var.',
      ),
    })
    await chooseFile(new File(['{"text":"a","label":"b"}\n'], 'soc.jsonl'))
    const submit = screen.getByRole('button', { name: t('datasets.validate') })
    await userEvent.click(submit)
    const alert = await screen.findByText(t('errors.dataset_name_taken'))
    // The rejection shows right above the pressed button (it used to be at the top of the form).
    expect(alert.closest('[role="alert"]')!.nextElementSibling).toContainElement(submit)
    expect(screen.queryByTestId('dataset-path')).toBeNull()
  })

  it('if the upload fails after the dataset is created it goes to the Files tab and reports the reason', async () => {
    const { calls } = mountCreate({
      [`POST /v1/dataset-versions/${VERSION_ID}/files`]: apiError(
        409,
        'conflict',
        'Nesne deposuna yazilamadi',
      ),
    })
    await chooseFile(new File(['{"text":"a","label":"b"}\n'], 'soc.jsonl'))
    await userEvent.click(screen.getByRole('button', { name: t('datasets.validate') }))

    // Staying in the form and retrying would request a second record with the same name
    // (dataset_name_taken).
    expect(await screen.findByTestId('dataset-path')).toHaveTextContent(
      '/app/datasets/d1?tab=files',
    )
    expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
      tone: 'danger',
      title: t('datasets.createdUploadFailed'),
      description: 'Nesne deposuna yazilamadi',
    })
    expect(calls.some((call) => call.path.endsWith('/validate'))).toBe(false)
  })

  it('if the sample file cannot be downloaded the reason is reported', async () => {
    mountCreate({
      'GET /v1/dataset-formats/instruction/sample': apiError(404, 'not_found', 'Ornek yok'),
    })
    await userEvent.click(await screen.findByRole('button', { name: named(t('datasets.format')) }))
    await userEvent.click(await screen.findByRole('option', { name: /^instruction/ }))
    await userEvent.click(
      screen.getByRole('button', { name: t('trainingForm.dataset.downloadSample') }),
    )
    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        tone: 'danger',
        title: 'Ornek yok',
      }),
    )
  })
})
