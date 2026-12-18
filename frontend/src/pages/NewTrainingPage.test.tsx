import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { Route, Routes, useParams } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import NewTrainingPage from './NewTrainingPage'
import { useToastStore } from '@/components/ui/feedback'
import i18n from '@/i18n'
import { renderWithProviders } from '@/test/utils'
import { useUiStore } from '@/store/ui'

const PROJECT_ID = '11111111-1111-1111-1111-111111111111'
const DATASET_ID = '22222222-2222-2222-2222-222222222222'
const VERSION_ID = '33333333-3333-3333-3333-333333333333'
const MODEL_ID = '44444444-4444-4444-4444-444444444444'
const JOB_ID = '55555555-5555-5555-5555-555555555555'
const PREF_DATASET_ID = '66666666-6666-6666-6666-666666666666'

const SFT_TEMPLATE = {
  key: 'llm-sft-lora',
  name: 'LLM SFT (QLoRA/LoRA)',
  description: 'Talimat verisiyle LLM ince ayari.',
  modality: 'text',
  task_type: 'llm-sft',
  version: '1',
  accepted_formats: ['instruction', 'messages', 'sharegpt'],
  requires_base_model: true,
  requires_tokenization_preview: true,
  supports_resume: true,
  supports_generation_samples: true,
  supports_init_from: false,
  tags: ['llm'],
  config_schema: {
    properties: {
      dataset_format: {
        enum: ['instruction', 'messages', 'sharegpt'],
        title: 'Dataset Format',
        default: 'instruction',
      },
      max_seq_length: {
        type: 'integer',
        title: 'Max Seq Length',
        default: 1024,
        minimum: 128,
        maximum: 4096,
      },
      num_epochs: { type: 'number', title: 'Num Epochs', default: 3, minimum: 0.1, maximum: 20 },
      per_device_batch_size: {
        type: 'integer',
        title: 'Per Device Batch Size',
        default: 1,
        minimum: 1,
        maximum: 8,
      },
      quantization: {
        enum: ['4bit-nf4', '8bit', 'none'],
        title: 'Quantization',
        default: '4bit-nf4',
      },
      optim: {
        enum: ['paged_adamw_8bit', 'adamw_torch'],
        title: 'Optim',
        default: 'paged_adamw_8bit',
      },
      seed: { type: 'integer', title: 'Seed', default: 42 },
    },
  },
  hardware_defaults: {},
}

const ORPO_TEMPLATE = {
  ...SFT_TEMPLATE,
  key: 'llm-orpo-lora',
  name: 'LLM Tercih Optimizasyonu (ORPO / DPO / KTO)',
  task_type: 'llm-preference',
  accepted_formats: ['preference'],
  config_schema: {
    properties: {
      max_seq_length: SFT_TEMPLATE.config_schema.properties.max_seq_length,
      seed: SFT_TEMPLATE.config_schema.properties.seed,
    },
  },
}

const DATASET = {
  id: DATASET_ID,
  project_id: PROJECT_ID,
  name: 'Demo veri seti',
  description: null,
  modality: 'text',
  task_type: 'llm-sft',
  dataset_format: 'instruction',
  license: null,
  tags: [],
  classification: 'internal',
  retention_note: null,
  deidentified: null,
  created_at: '2026-01-01T00:00:00Z',
  updated_at: '2026-01-01T00:00:00Z',
}

const PREF_DATASET = {
  ...DATASET,
  id: PREF_DATASET_ID,
  name: 'Tercih verisi',
  task_type: 'llm-preference',
  dataset_format: 'preference',
}

const VERSION = {
  id: VERSION_ID,
  dataset_id: DATASET_ID,
  version_no: 1,
  status: 'ready',
  content_hash: 'abc',
  split_hash: 'def',
  row_count: 200,
  size_bytes: 1000,
  is_immutable: true,
  notes: null,
  derived_from_version_id: null,
  created_at: '2026-01-01T00:00:00Z',
}

const MODEL = {
  id: MODEL_ID,
  key: 'qwen2.5-1.5b-instruct',
  display_name: 'Qwen2.5 1.5B Instruct',
  hf_id: 'Qwen/Qwen2.5-1.5B-Instruct',
  local_path: null,
  family: 'qwen2',
  modality: 'text',
  task_types: ['llm-sft'],
  param_count: 1540000000,
  context_length: 32768,
  license: 'Apache-2.0',
  requires_hf_token: false,
  supported_quantizations: ['4bit-nf4', 'none'],
  is_verified_on_this_gpu: false,
  is_verified: true,
  verified_gpu_model: 'NVIDIA Test GPU',
  notes: null,
}

const DISK = {
  total_bytes: 1,
  used_bytes: 0,
  free_bytes: 1,
  used_percent: 10,
  threshold_percent: 85,
  over_threshold: false,
  checkpoint_bytes: 0,
  artifact_bytes: 0,
}

const RED_PREFLIGHT = {
  ok: false,
  can_queue: false,
  vram: {
    total_mb: 9800,
    capacity_mb: 8188,
    zone: 'red',
    utilization: 1.19,
    fits: false,
    method: 'analytic',
    breakdown: { model_weights_mb: 5000, activations_mb: 4000, overhead_mb: 800 },
    suggestions: [],
  },
  disk: DISK,
  issues: [
    {
      code: 'vram_exceeded',
      severity: 'error',
      message: 'Tahmini VRAM 9800 MB, kapasite 8188 MB. Bu konfigurasyon kuyruga alinamaz.',
      field: null,
      detail: {},
      fix: null,
    },
  ],
  resolved_config: {},
  requires_tokenization_preview: true,
  estimated_total_steps: 75,
  duration_estimate: { measured: false, reason: 'no_history', n: 0 },
  hardware: {},
}

const GREEN_PREFLIGHT = {
  ...RED_PREFLIGHT,
  ok: true,
  can_queue: true,
  issues: [],
  vram: { ...RED_PREFLIGHT.vram, zone: 'green', total_mb: 4000, utilization: 0.49, fits: true },
}

/** Untouched form: the server returns only problems of the "secmelisiniz" kind. */
const UNTOUCHED_PREFLIGHT = {
  ...GREEN_PREFLIGHT,
  ok: false,
  can_queue: false,
  vram: {},
  estimated_total_steps: null,
  duration_estimate: { measured: false, reason: 'no_steps', n: 0 },
  issues: [
    {
      code: 'dataset_required',
      severity: 'error',
      message: 'Bu sablon icin bir veri seti versiyonu secmelisiniz.',
      field: 'dataset_version_id',
      detail: {},
      fix: null,
    },
    {
      code: 'base_model_required',
      severity: 'error',
      message: 'Bu sablon icin bir taban model secmelisiniz.',
      field: 'base_model_id',
      detail: {},
      fix: null,
    },
  ],
}

type Handler = (context: { url: URL; body: Record<string, unknown> | undefined }) => unknown

interface Call {
  path: string
  url: URL
  body: Record<string, unknown> | undefined
}

/** fetch mock that answers by path suffix; records every request. */
function apiMock(routes: Record<string, unknown | Handler>, calls: Call[] = []) {
  return vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = new URL(typeof input === 'string' ? input : input.toString(), 'http://test')
    const body = init?.body ? (JSON.parse(String(init.body)) as Record<string, unknown>) : undefined
    calls.push({ path: url.pathname, url, body })
    const match = Object.keys(routes).find((pattern) => url.pathname.endsWith(pattern))
    if (!match) {
      return new Response(JSON.stringify({ code: 'not_found', message: 'yok', detail: {} }), {
        status: 404,
        headers: { 'content-type': 'application/json' },
      })
    }
    const handler = routes[match]
    const payload = typeof handler === 'function' ? (handler as Handler)({ url, body }) : handler
    if (payload instanceof Response) return payload
    return new Response(JSON.stringify(payload), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    })
  })
}

function page<T>(items: T[]) {
  return { items, total: items.length, limit: 100, offset: 0 }
}

function baseRoutes(overrides: Record<string, unknown | Handler> = {}) {
  return {
    '/v1/templates': [SFT_TEMPLATE, ORPO_TEMPLATE],
    '/v1/datasets': page([DATASET, PREF_DATASET]),
    [`/v1/datasets/${DATASET_ID}/versions`]: [VERSION],
    [`/v1/datasets/${PREF_DATASET_ID}`]: {
      ...PREF_DATASET,
      latest_version: null,
      version_count: 0,
    },
    [`/v1/base-models/${MODEL_ID}`]: MODEL,
    '/v1/base-models': page([MODEL]),
    '/v1/hardware/detected': { name: 'Apple M5 Pro', backend: 'mps' },
    '/v1/training/preflight': GREEN_PREFLIGHT,
    '/v1/training/run-preview': null,
    ...overrides,
  }
}

/** Custom Select trigger bound to a Field label. */
function selectTrigger(label: string): HTMLElement {
  const trigger = screen
    .getAllByRole('button')
    .find(
      (button) =>
        button.getAttribute('aria-haspopup') === 'listbox' &&
        document
          .getElementById(button.getAttribute('aria-labelledby') ?? '')
          ?.textContent?.startsWith(label),
    )
  if (!trigger) throw new Error(`no '${label}' picker`)
  return trigger
}

function lastPreflight(calls: Call[]) {
  return [...calls].reverse().find((call) => call.path.endsWith('/v1/training/preflight'))
}

describe('New training form', () => {
  beforeEach(() => {
    useUiStore.setState({ activeProjectId: PROJECT_ID })
  })
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('locks the queue button for a configuration that exceeds capacity', async () => {
    vi.stubGlobal('fetch', apiMock(baseRoutes({ '/v1/training/preflight': RED_PREFLIGHT })))
    renderWithProviders(<NewTrainingPage />)

    await screen.findByRole('radio', { name: /LLM SFT/ })
    await waitFor(() =>
      expect(screen.getByText(/Bu konfigurasyon kuyruga alinamaz/)).toBeInTheDocument(),
    )
    expect(screen.getByRole('button', { name: /Queue run/ })).toBeDisabled()
  })

  it("writes a preflight issue in the UI language from the server's code and numbers", async () => {
    // The server text is ASCII Turkish; it showed in Turkish in the English UI
    // too. When the numbers arrive in `detail`, the sentence is built in the UI
    // language and memory values in the UI's format.
    const coded = {
      ...RED_PREFLIGHT,
      issues: [{ ...RED_PREFLIGHT.issues[0], detail: { estimate_mb: 9800, capacity_mb: 8188 } }],
    }
    vi.stubGlobal('fetch', apiMock(baseRoutes({ '/v1/training/preflight': coded })))
    renderWithProviders(<NewTrainingPage />)

    await screen.findByRole('radio', { name: /LLM SFT/ })
    await waitFor(() =>
      expect(
        screen.getByText(
          'Estimated VRAM is 9.57 GiB against a capacity of 8 GiB. This configuration cannot be queued.',
        ),
      ).toBeInTheDocument(),
    )
    expect(screen.queryByText(/kuyruga alinamaz/)).toBeNull()
  })

  it('for an invalid configuration writes which field is invalid and why', async () => {
    // The preflight 422 used to be swallowed: the user was left with a disabled
    // "Kuyruga al" button without seeing why.
    const invalid = () =>
      new Response(
        JSON.stringify({
          code: 'template_config_invalid',
          message: 'Sablon konfigurasyonu gecersiz.',
          detail: {
            template: 'llm-sft-lora',
            fields: [
              { field: 'learning_rate', type: 'less_than_equal', context: { le: '0.001' } },
              { field: 'lora_r', type: 'int_parsing', context: {} },
            ],
          },
        }),
        { status: 422, headers: { 'content-type': 'application/json' } },
      )
    vi.stubGlobal('fetch', apiMock(baseRoutes({ '/v1/training/preflight': invalid })))
    renderWithProviders(<NewTrainingPage />)

    await screen.findByRole('radio', { name: /LLM SFT/ })
    expect(
      await screen.findByText('The configuration cannot be queued: fix these fields'),
    ).toBeInTheDocument()
    expect(screen.getByText(/must be at most 0.001/)).toBeInTheDocument()
    expect(screen.getByText(/must be a whole number/)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Queue run/ })).toBeDisabled()
  })

  it('shows the training backend the job will run on and the Unsloth note', async () => {
    // The resolution of auto is written to the job record; the user should see
    // which engine will run before queueing.
    const unsloth = {
      ...GREEN_PREFLIGHT,
      training_backend: { requested: 'auto', backend: 'unsloth', reasons: [] },
      issues: [
        {
          code: 'training_backend_unsloth',
          severity: 'info',
          message: 'Egitim Unsloth ile kosacak.',
          field: 'training_backend',
          detail: {},
          fix: null,
        },
      ],
    }
    vi.stubGlobal('fetch', apiMock(baseRoutes({ '/v1/training/preflight': unsloth })))
    renderWithProviders(<NewTrainingPage />)

    await screen.findByRole('radio', { name: /LLM SFT/ })
    expect(await screen.findByTestId('training-backend')).toHaveTextContent('Unsloth')
    expect(
      await screen.findByText(i18n.t('preflight.training_backend_unsloth') as string),
    ).toBeInTheDocument()
    expect(screen.queryByText(/Egitim Unsloth ile kosacak/)).toBeNull()
  })

  it('cannot be queued before the preview is confirmed even if preflight passes', async () => {
    vi.stubGlobal('fetch', apiMock(baseRoutes()))
    renderWithProviders(<NewTrainingPage />)

    await screen.findByRole('radio', { name: /LLM SFT/ })
    await userEvent.type(screen.getByPlaceholderText('qlora-v1'), 'deneme-1')

    await waitFor(() => expect(screen.getByText(/Checks passed/)).toBeInTheDocument())
    // Still locked because the tokenization preview is not approved (Section 7.3b).
    expect(screen.getByRole('button', { name: /Queue run/ })).toBeDisabled()
    const checklist = screen.getByRole('list', { name: 'Before queueing' })
    expect(within(checklist).getByText('Tokenization preview approved')).toBeInTheDocument()
  })

  it('on an untouched form shows a neutral missing list instead of a red error', async () => {
    vi.stubGlobal('fetch', apiMock(baseRoutes({ '/v1/training/preflight': UNTOUCHED_PREFLIGHT })))
    const { container } = renderWithProviders(<NewTrainingPage />)

    await screen.findByRole('radio', { name: /LLM SFT/ })
    await waitFor(() => expect(screen.getByText(/missing/)).toBeInTheDocument())

    // Problems of the "Secmelisiniz" kind are not printed as errors.
    expect(screen.queryByText('Cannot queue')).toBeNull()
    expect(screen.queryByText(/secmelisiniz/)).toBeNull()
    const checklist = screen.getByRole('list', { name: 'Before queueing' })
    for (const item of ['Dataset version', 'Base model', 'Run name']) {
      expect(within(checklist).getByText(item)).toBeInTheDocument()
    }
    expect(within(checklist).getAllByText(/Missing:/).length).toBeGreaterThanOrEqual(3)

    // The "Arkada ne calisiyor" JSON panel is closed by default.
    const details = container.querySelector('details')
    expect(details).not.toBeNull()
    expect(details!.open).toBe(false)

    // Labels are translated; Pydantic's Title Case title is not shown.
    expect(screen.getByText('Max sequence length (tokens)')).toBeInTheDocument()
    expect(screen.queryByText('Max Seq Length')).toBeNull()
    // No duration is made up.
    expect(screen.getByTestId('duration-estimate')).toHaveTextContent('Not measured')
  })

  it('applies the preflight fix as a config patch in one click', async () => {
    const calls: Call[] = []
    const fixable = {
      ...RED_PREFLIGHT,
      issues: [
        {
          code: 'bitsandbytes_unavailable',
          severity: 'error',
          message: "bitsandbytes CUDA cekirdeklerine baglidir; bu makinede 'mps' arka ucu var.",
          field: 'quantization',
          detail: {},
          fix: { quantization: 'none', optim: 'adamw_torch' },
        },
      ],
    }
    const preflight: Handler = ({ body }) => {
      const config = (body?.config ?? {}) as Record<string, unknown>
      return config.quantization === 'none' ? GREEN_PREFLIGHT : fixable
    }
    vi.stubGlobal('fetch', apiMock(baseRoutes({ '/v1/training/preflight': preflight }), calls))
    renderWithProviders(<NewTrainingPage />)

    const apply = await screen.findByRole('button', {
      name: 'Apply: quantization = none · optim = adamw_torch',
    })
    await userEvent.click(apply)

    await waitFor(() => {
      const config = lastPreflight(calls)?.body?.config as Record<string, unknown>
      expect(config.quantization).toBe('none')
      expect(config.optim).toBe('adamw_torch')
    })
    await waitFor(() => expect(screen.queryByText(/bitsandbytes CUDA/)).toBeNull())
  })

  it("clones a job's configuration with ?from=", async () => {
    const calls: Call[] = []
    const job = {
      id: JOB_ID,
      project_id: PROJECT_ID,
      name: 'qlora-v1',
      template_key: 'llm-sft-lora',
      template_version: '1',
      status: 'failed',
      stage: 'training',
      priority: 100,
      dataset_version_id: VERSION_ID,
      base_model_id: MODEL_ID,
      fine_tuned_model_id: null,
      estimated_vram_mb: 4000,
      queued_at: null,
      started_at: null,
      finished_at: null,
      error_code: 'oom',
      error_message: null,
      provider_kind: 'mock',
      is_mock: false,
      tags: [],
      retry_of_job_id: null,
      created_at: '2026-01-01T00:00:00Z',
      config_json: { max_seq_length: 512, num_epochs: 1, quantization: 'none', seed: 7 },
      vram_estimate_json: {},
      run: null,
      queue_position: null,
      dataset_name: 'Demo veri seti v1',
      base_model_name: 'Qwen2.5 1.5B Instruct',
    }
    vi.stubGlobal(
      'fetch',
      apiMock(
        baseRoutes({
          [`/v1/training/jobs/${JOB_ID}`]: job,
          [`/v1/dataset-versions/${VERSION_ID}`]: { ...VERSION, files: [], stats_json: {} },
        }),
        calls,
      ),
    )
    renderWithProviders(<NewTrainingPage />, { route: `/app/runs/new?from=${JOB_ID}` })

    expect(await screen.findByText('Clone of qlora-v1')).toBeInTheDocument()
    await waitFor(() =>
      expect(screen.getByPlaceholderText('qlora-v1')).toHaveValue('qlora-v1-clone'),
    )
    await waitFor(() => {
      const body = lastPreflight(calls)?.body
      expect(body?.template_key).toBe('llm-sft-lora')
      expect(body?.dataset_version_id).toBe(VERSION_ID)
      expect(body?.base_model_id).toBe(MODEL_ID)
      const config = body?.config as Record<string, unknown>
      expect(config.max_seq_length).toBe(512)
      expect(config.seed).toBe(7)
      // Fields missing from the clone come from the template default.
      expect(config.optim).toBe('paged_adamw_8bit')
    })
  })

  it('if the verified list is empty it falls back to all models and writes the reason', async () => {
    const calls: Call[] = []
    const baseModels: Handler = ({ url }) =>
      url.searchParams.get('verified_only') === 'true' ? page([]) : page([MODEL])
    vi.stubGlobal('fetch', apiMock(baseRoutes({ '/v1/base-models': baseModels }), calls))
    renderWithProviders(<NewTrainingPage />)

    expect(
      await screen.findByText(/No model is verified on this machine \(Apple M5 Pro\)/),
    ).toBeInTheDocument()
    expect(screen.getByText(/NVIDIA Test GPU/)).toBeInTheDocument()

    // Filtering by task is done with the API's task_type parameter.
    const modelCalls = calls.filter((call) => call.path.endsWith('/v1/base-models'))
    expect(modelCalls.some((call) => call.url.searchParams.get('task_type') === 'llm-sft')).toBe(
      true,
    )

    await userEvent.click(selectTrigger('Base model'))
    const option = await screen.findByRole('option', { name: /Qwen2\.5 1\.5B Instruct/ })
    // Validation was done on OTHER hardware; it does not say "on this machine".
    expect(option).toHaveTextContent('measured on NVIDIA Test GPU')
    expect(option).not.toHaveTextContent('verified on this machine')
  })

  it('without a verified model the filter starts off; if it is turned on and stays empty it can be turned off in one click', async () => {
    const baseModels: Handler = ({ url }) =>
      url.searchParams.get('verified_only') === 'true' ? page([]) : page([MODEL])
    vi.stubGlobal('fetch', apiMock(baseRoutes({ '/v1/base-models': baseModels })))
    renderWithProviders(<NewTrainingPage />)

    const filter = await screen.findByRole('switch', {
      name: 'Only models verified on this machine',
    })
    await waitFor(() => expect(filter).toHaveAttribute('aria-checked', 'false'))
    expect(filter).toBeEnabled()

    // The user turns the filter on: the list is empty; the reason and a one-click off are shown.
    await userEvent.click(filter)
    expect(filter).toHaveAttribute('aria-checked', 'true')
    expect(
      await screen.findByText(/No model is verified on this GPU \(Apple M5 Pro\)/),
    ).toBeInTheDocument()
    await userEvent.click(selectTrigger('Base model'))
    expect(screen.queryByRole('option', { name: /Qwen2\.5 1\.5B Instruct/ })).toBeNull()
    await userEvent.keyboard('{Escape}')

    await userEvent.click(screen.getByRole('button', { name: 'Turn off the filter' }))
    expect(filter).toHaveAttribute('aria-checked', 'false')
    expect(screen.queryByText(/No model is verified on this GPU/)).toBeNull()
    await userEvent.click(selectTrigger('Base model'))
    expect(
      await screen.findByRole('option', { name: /Qwen2\.5 1\.5B Instruct/ }),
    ).toBeInTheDocument()
  })

  it('the filter starts on if there is a verified model on this machine', async () => {
    const verifiedModel = {
      ...MODEL,
      is_verified_on_this_gpu: true,
      verified_gpu_model: 'Apple M5 Pro',
    }
    const other = {
      ...MODEL,
      id: '88888888-8888-8888-8888-888888888888',
      key: 'baska-model',
      display_name: 'Baska Model 7B',
    }
    const baseModels: Handler = ({ url }) =>
      url.searchParams.get('verified_only') === 'true'
        ? page([verifiedModel])
        : page([verifiedModel, other])
    vi.stubGlobal('fetch', apiMock(baseRoutes({ '/v1/base-models': baseModels })))
    renderWithProviders(<NewTrainingPage />)

    const filter = await screen.findByRole('switch', {
      name: 'Only models verified on this machine',
    })
    await waitFor(() => expect(filter).toHaveAttribute('aria-checked', 'true'))
    await userEvent.click(selectTrigger('Base model'))
    expect(
      await screen.findByRole('option', { name: /verified on this machine/ }),
    ).toBeInTheDocument()
    expect(screen.queryByRole('option', { name: /Baska Model 7B/ })).toBeNull()
  })

  it('the preflight and the config preview refresh when "start from the previous version" changes', async () => {
    const calls: Call[] = []
    const chainVersion = '99999999-9999-9999-9999-999999999999'
    const chainable = { ...SFT_TEMPLATE, supports_init_from: true }
    vi.stubGlobal(
      'fetch',
      apiMock(
        baseRoutes({
          '/v1/templates': [chainable],
          '/v1/training/init-from-candidates': [
            {
              id: chainVersion,
              model_name: 'sft-adaptor',
              version_no: 2,
              source_template_key: 'llm-sft-lora',
              status: 'validated',
              created_at: '2026-01-01T00:00:00Z',
            },
          ],
        }),
        calls,
      ),
    )
    renderWithProviders(<NewTrainingPage />)

    await waitFor(() => expect(lastPreflight(calls)).toBeDefined())
    expect(lastPreflight(calls)?.body?.init_from_model_version_id).toBeNull()

    await userEvent.click(selectTrigger('Start from a previous version'))
    await userEvent.click(await screen.findByRole('option', { name: 'sft-adaptor v2' }))

    await waitFor(() =>
      expect(lastPreflight(calls)?.body?.init_from_model_version_id).toBe(chainVersion),
    )
    const lastRunPreview = [...calls]
      .reverse()
      .find((call) => call.path.endsWith('/v1/training/run-preview'))
    expect(lastRunPreview?.body?.init_from_model_version_id).toBe(chainVersion)
  })

  it('?dataset= chooses the dataset and a template that accepts it', async () => {
    const calls: Call[] = []
    vi.stubGlobal('fetch', apiMock(baseRoutes(), calls))
    renderWithProviders(<NewTrainingPage />, {
      route: `/app/runs/new?dataset=${PREF_DATASET_ID}`,
    })

    await waitFor(() =>
      expect(screen.getByRole('radio', { name: /ORPO/ })).toHaveAttribute('aria-checked', 'true'),
    )
    expect(selectTrigger('Datasets')).toHaveTextContent('Tercih verisi')
    // Same project: the active project does not change.
    expect(useUiStore.getState().activeProjectId).toBe(PROJECT_ID)
    expect(screen.queryByText(/active project was switched/)).toBeNull()
  })

  it("for a dataset in another project opens the form in that project's context", async () => {
    const otherProject = '77777777-7777-7777-7777-777777777777'
    vi.stubGlobal(
      'fetch',
      apiMock(
        baseRoutes({
          [`/v1/datasets/${PREF_DATASET_ID}`]: {
            ...PREF_DATASET,
            project_id: otherProject,
            latest_version: null,
            version_count: 0,
          },
        }),
      ),
    )
    renderWithProviders(<NewTrainingPage />, {
      route: `/app/runs/new?dataset=${PREF_DATASET_ID}`,
    })

    expect(await screen.findByText(/active project was switched/)).toBeInTheDocument()
    expect(useUiStore.getState().activeProjectId).toBe(otherProject)
  })

  it('shows the defaults the server changed for the hardware and the reason', async () => {
    const calls: Call[] = []
    const mpsTemplate = {
      ...SFT_TEMPLATE,
      config_schema: {
        properties: {
          ...SFT_TEMPLATE.config_schema.properties,
          quantization: { ...SFT_TEMPLATE.config_schema.properties.quantization, default: 'none' },
          optim: { ...SFT_TEMPLATE.config_schema.properties.optim, default: 'adamw_torch' },
        },
      },
      hardware_defaults: {
        overrides: { quantization: 'none', optim: 'adamw_torch' },
        backend: 'mps',
        gpu_model: 'Apple M5 Pro',
      },
    }
    vi.stubGlobal('fetch', apiMock(baseRoutes({ '/v1/templates': [mpsTemplate] }), calls))
    renderWithProviders(<NewTrainingPage />)

    expect(await screen.findByText(/This machine is Apple M5 Pro \(mps\)/)).toBeInTheDocument()
    await waitFor(() => {
      const config = lastPreflight(calls)?.body?.config as Record<string, unknown>
      expect(config.quantization).toBe('none')
      expect(config.optim).toBe('adamw_torch')
    })
  })

  it('shows the measured duration estimate with its range and basis', async () => {
    const measured = {
      ...GREEN_PREFLIGHT,
      duration_estimate: {
        measured: true,
        n: 4,
        config_matched: true,
        steps_per_second: 0.5,
        seconds_p50: 420,
        seconds_low: 300,
        seconds_high: 600,
        overhead_seconds: 20,
      },
    }
    vi.stubGlobal('fetch', apiMock(baseRoutes({ '/v1/training/preflight': measured })))
    renderWithProviders(<NewTrainingPage />)

    await waitFor(() => expect(screen.getByTestId('duration-estimate')).toHaveTextContent('≈'))
    expect(screen.getByText(/n=4 similar runs measured on this hardware/)).toBeInTheDocument()
  })

  it('the configuration and model suggested by the Hardware page are filled from the address', async () => {
    // The recommended values used to be entered into the form by hand.
    const calls: Call[] = []
    vi.stubGlobal('fetch', apiMock(baseRoutes(), calls))
    const config = encodeURIComponent(JSON.stringify({ lora_r: 8, max_seq_length: 512 }))
    renderWithProviders(<NewTrainingPage />, {
      route: `/app/runs/new?template=llm-sft-lora&base_model=${MODEL_ID}&config=${config}`,
    })
    await waitFor(() => {
      const preflight = calls.filter((call) => call.path.endsWith('/v1/training/preflight')).at(-1)
      expect(preflight?.body).toMatchObject({
        template_key: 'llm-sft-lora',
        base_model_id: MODEL_ID,
        config: expect.objectContaining({ lora_r: 8, max_seq_length: 512 }),
      })
    })
  })

  it('queue priority in the form; an invalid value gives an error, a valid one goes into the body', async () => {
    // `priority` used to be API-only.
    vi.stubGlobal('fetch', apiMock(baseRoutes()))
    renderWithProviders(<NewTrainingPage />)

    await screen.findByRole('radio', { name: /LLM SFT/ })
    const field = screen.getByLabelText(i18n.t('training.priority'))
    expect(field).toHaveValue(100)
    await userEvent.clear(field)
    await userEvent.type(field, '0')
    expect(screen.getByText(i18n.t('training.priorityInvalid'))).toBeInTheDocument()
    await userEvent.clear(field)
    await userEvent.type(field, '5')
    expect(screen.queryByText(i18n.t('training.priorityInvalid'))).toBeNull()

    await userEvent.click(screen.getByRole('button', { name: /Get code/ }))
    const dialog = await screen.findByRole('dialog')
    expect(within(dialog).getByTestId('get-code-snippet')).toHaveTextContent('"priority": 5')
  })

  it('Get code: gives the body as curl and Python, does not write the token value', async () => {
    localStorage.setItem('akort.access_token', 'GIZLI-TOKEN-DEGERI')
    vi.stubGlobal('fetch', apiMock(baseRoutes()))
    renderWithProviders(<NewTrainingPage />)

    await screen.findByRole('radio', { name: /LLM SFT/ })
    await userEvent.type(screen.getByPlaceholderText('qlora-v1'), 'api-kosusu')
    await userEvent.click(screen.getByRole('button', { name: /Get code/ }))

    const dialog = await screen.findByRole('dialog')
    const snippet = within(dialog).getByTestId('get-code-snippet')
    expect(snippet).toHaveTextContent('$AKORT_TOKEN')
    expect(snippet).toHaveTextContent('/v1/training/jobs')
    expect(snippet).toHaveTextContent('"name": "api-kosusu"')
    expect(snippet).not.toHaveTextContent('GIZLI-TOKEN-DEGERI')

    await userEvent.click(within(dialog).getByRole('radio', { name: /Python/ }))
    expect(within(dialog).getByTestId('get-code-snippet')).toHaveTextContent(
      'os.environ["AKORT_TOKEN"]',
    )
    expect(within(dialog).getByRole('link', { name: /Create API token/ })).toHaveAttribute(
      'href',
      '/app/settings',
    )
    localStorage.removeItem('akort.access_token')
  })

  it('with several GPU cards the chosen card goes to the preflight and the job', async () => {
    const calls: Call[] = []
    const card = (index: number, name: string, total: number) => ({
      index,
      name,
      memory_total_mb: total,
      unified_memory: false,
      uuid: `GPU-${index}`,
      compute_capability: '8.9',
      memory_used_mb: null,
      utilization_percent: null,
      temperature_c: null,
      power_watts: null,
    })
    vi.stubGlobal(
      'fetch',
      apiMock(
        baseRoutes({
          '/v1/infrastructure/devices': {
            node: 'iki-kart',
            multi_gpu: true,
            devices: [
              card(0, 'NVIDIA GeForce RTX 4090', 24_564),
              card(1, 'NVIDIA GeForce RTX 3060', 12_288),
            ],
          },
        }),
        calls,
      ),
    )
    renderWithProviders(<NewTrainingPage />)

    await waitFor(() => expect(lastPreflight(calls)).toBeDefined())
    // Automatic: the field is not sent at all (the server picks the best card).
    expect(lastPreflight(calls)?.body).not.toHaveProperty('device_index')

    await userEvent.click(selectTrigger(i18n.t('gpuDevices.label') as string))
    await userEvent.click(
      await screen.findByRole('option', { name: /GPU 1 · NVIDIA GeForce RTX 3060/ }),
    )
    await waitFor(() => expect(lastPreflight(calls)?.body?.device_index).toBe(1))
  })

  it('no card picker on a single-card machine', async () => {
    vi.stubGlobal(
      'fetch',
      apiMock(
        baseRoutes({
          '/v1/infrastructure/devices': { node: 'arch', multi_gpu: false, devices: [] },
        }),
      ),
    )
    renderWithProviders(<NewTrainingPage />)
    await screen.findByRole('radio', { name: /LLM SFT/ })
    expect(screen.queryByTestId('gpu-device-select')).toBeNull()
  })
})

/* ------------------------------ Form actions ------------------------------ */

const t = (key: string, options?: Record<string, unknown>) => String(i18n.t(key, options))

const PREVIEW = {
  base_model: 'Qwen2.5 1.5B Instruct',
  chat_template_source: 'base_model',
  pad_token: '<pad>',
  eos_token: '<eos>',
  bos_token: null,
  padding_side: 'right',
  vocab_size: 151936,
  max_seq_length: 1024,
  train_on_completions_only: true,
  warnings: [],
  fingerprint: 'onizleme-izi',
  length_stats: { sampled_rows: 3, histogram: [] },
  samples: [],
}

function refusal(status: number, message: string) {
  return new Response(JSON.stringify({ code: 'conflict', message, detail: {} }), {
    status,
    headers: { 'content-type': 'application/json' },
  })
}

function RunPath() {
  const { jobId } = useParams()
  return <p data-testid="run-path">{jobId}</p>
}

function mountForm(overrides: Record<string, unknown | Handler>, calls: Call[] = []) {
  vi.stubGlobal('fetch', apiMock(baseRoutes(overrides), calls))
  renderWithProviders(
    <Routes>
      <Route path="/app/runs/new" element={<NewTrainingPage />} />
      <Route path="/app/runs/:jobId" element={<RunPath />} />
    </Routes>,
    { route: '/app/runs/new' },
  )
  return calls
}

describe('New training form: actions', () => {
  beforeEach(() => {
    useUiStore.setState({ activeProjectId: PROJECT_ID })
    useToastStore.setState({ toasts: [] })
    // The preview's length chart (ResponsiveContainer) needs ResizeObserver;
    // earlier tests' `unstubAllGlobals` call removes the mock from setup.
    vi.stubGlobal(
      'ResizeObserver',
      class {
        observe(): void {}
        unobserve(): void {}
        disconnect(): void {}
      },
    )
  })
  afterEach(() => vi.unstubAllGlobals())

  it('the checklist and step rail lead to the section; preflight warning and config preview error', async () => {
    const scrolled: string[] = []
    const original = Element.prototype.scrollIntoView
    Element.prototype.scrollIntoView = function (this: Element) {
      scrolled.push(this.id)
    }
    try {
      mountForm({
        '/v1/training/preflight': {
          ...UNTOUCHED_PREFLIGHT,
          issues: [
            ...UNTOUCHED_PREFLIGHT.issues,
            {
              code: 'ozel_uyari',
              severity: 'warning',
              message: 'Veri seti kucuk.',
              field: null,
              detail: {},
              fix: null,
            },
          ],
        },
        // If the config preview cannot be fetched the panel stays empty; the form keeps working.
        '/v1/training/run-preview': () => new Response('bozuk', { status: 502 }),
      })
      await screen.findByRole('radio', { name: /LLM SFT/ })
      expect(await screen.findByText('Veri seti kucuk.')).toBeInTheDocument()

      const checklist = screen.getByRole('list', { name: t('trainingForm.checklist.title') })
      await userEvent.click(
        within(checklist).getByRole('button', { name: t('trainingForm.checklist.name') }),
      )
      expect(document.activeElement?.id).toBe('training-job-name')
      await userEvent.click(
        within(checklist).getByRole('button', { name: t('trainingForm.checklist.dataset') }),
      )
      expect(document.getElementById('training-section-data')).toContainElement(
        document.activeElement as HTMLElement,
      )
      const [rail] = screen.getAllByRole('navigation', { name: t('trainingForm.stepNav') })
      await userEvent.click(
        within(rail!).getByRole('button', { name: new RegExp(t('trainingForm.sections.config')) }),
      )
      expect(scrolled).toEqual([
        'training-section-task',
        'training-section-data',
        'training-section-config',
      ])
    } finally {
      Element.prototype.scrollIntoView = original
    }
  })

  it('choices and settings go into the body; preview and queue rejections are written beside them; after queuing it goes to the run', async () => {
    let previews = 0
    let creates = 0
    const calls = mountForm({
      // An advanced field (warmup ratio) brings the advanced settings switch.
      '/v1/templates': [
        {
          ...SFT_TEMPLATE,
          config_schema: {
            properties: {
              ...SFT_TEMPLATE.config_schema.properties,
              warmup_ratio: { type: 'number', default: 0.03 },
            },
          },
        },
        ORPO_TEMPLATE,
      ],
      '/v1/training/tokenization-preview': () =>
        ++previews === 1 ? refusal(409, 'Tokenizer indirilemedi') : PREVIEW,
      '/v1/training/jobs': () =>
        ++creates === 1 ? refusal(409, 'Kuyruk dolu') : { id: JOB_ID, name: 'sft-1' },
    })
    await screen.findByRole('radio', { name: /LLM SFT/ })
    await userEvent.type(screen.getByPlaceholderText('qlora-v1'), 'sft-1')
    await userEvent.type(screen.getByLabelText(t('training.modelName')), 'destek-modeli')
    await userEvent.click(selectTrigger(t('datasets.title')))
    await userEvent.click(await screen.findByRole('option', { name: /Demo veri seti/ }))
    await waitFor(() => expect(selectTrigger(t('datasets.version'))).toBeEnabled())
    await userEvent.click(selectTrigger(t('datasets.version')))
    await userEvent.click(await screen.findByRole('option', { name: /^v1/ }))
    await userEvent.click(selectTrigger(t('training.baseModel')))
    await userEvent.click(await screen.findByRole('option', { name: /Qwen2.5 1.5B Instruct/ }))

    // Advanced settings open; a setting change goes to preflight.
    const advanced = t('trainingForm.advancedToggle', { count: 0 }).split('(')[0]!.trim()
    expect(screen.queryByRole('spinbutton', { name: /warmup_ratio/ })).toBeNull()
    await userEvent.click(screen.getByRole('switch', { name: (name) => name.startsWith(advanced) }))
    const warmup = screen.getByRole('spinbutton', { name: /warmup_ratio/ })
    await userEvent.clear(warmup)
    await userEvent.type(warmup, '0.1')
    const epochs = screen.getByRole('spinbutton', { name: /num_epochs/ })
    await userEvent.clear(epochs)
    await userEvent.type(epochs, '2')
    await waitFor(() =>
      expect(lastPreflight(calls)?.body?.config).toMatchObject({
        num_epochs: 2,
        warmup_ratio: 0.1,
        dataset_format: 'instruction',
      }),
    )

    const previewPanel = document.getElementById('training-section-preview')!
    const generate = within(previewPanel).getByRole('button', {
      name: t('training.tokenization.generate'),
    })
    await userEvent.click(generate)
    // The preview rejection is in the preview panel (it used to be at the top of the form).
    expect(await within(previewPanel).findByText('Tokenizer indirilemedi')).toBeInTheDocument()
    await userEvent.click(generate)
    const approve = await within(previewPanel).findByRole('button', {
      name: t('training.tokenization.approve'),
    })
    expect(within(previewPanel).queryByText('Tokenizer indirilemedi')).toBeNull()
    await userEvent.click(approve)
    expect(
      within(previewPanel).getByRole('button', { name: t('training.tokenization.approved') }),
    ).toBeDisabled()

    const submit = screen.getByRole('button', { name: new RegExp(t('training.submit')) })
    await waitFor(() => expect(submit).toBeEnabled())
    await userEvent.click(submit)
    // The queue rejection is next to "Kuyruga al", in the sticky summary.
    expect(await within(submit.closest('aside')!).findByText('Kuyruk dolu')).toBeInTheDocument()
    await userEvent.click(submit)
    expect(await screen.findByTestId('run-path')).toHaveTextContent(JOB_ID)
    expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
      title: t('training.queued'),
      description: 'sft-1',
    })
    const created = calls.filter((call) => call.path.endsWith('/v1/training/jobs')).at(-1)?.body
    expect(created).toMatchObject({
      name: 'sft-1',
      fine_tuned_model_name: 'destek-modeli',
      dataset_version_id: VERSION_ID,
      base_model_id: MODEL_ID,
      tokenization_preview_fingerprint: 'onizleme-izi',
      config: { num_epochs: 2 },
    })
  })

  it('the dataset format is also synced in a field with choices (anyOf); the code dialog is closed', async () => {
    const calls = mountForm({
      '/v1/templates': [
        {
          ...SFT_TEMPLATE,
          config_schema: {
            properties: {
              ...SFT_TEMPLATE.config_schema.properties,
              dataset_format: {
                anyOf: [{ enum: ['instruction', 'messages', 'sharegpt'] }, { type: 'null' }],
                default: null,
              },
            },
          },
        },
      ],
    })
    await screen.findByRole('radio', { name: /LLM SFT/ })
    await userEvent.click(selectTrigger(t('datasets.title')))
    await userEvent.click(await screen.findByRole('option', { name: /Demo veri seti/ }))
    await waitFor(() =>
      expect(lastPreflight(calls)?.body?.config).toMatchObject({ dataset_format: 'instruction' }),
    )
    expect(
      screen.getByText(t('trainingForm.formatSynced', { format: 'instruction' })),
    ).toBeInTheDocument()

    await userEvent.click(screen.getByRole('button', { name: /Get code/ }))
    const dialog = await screen.findByRole('dialog')
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.close') }))
    expect(screen.queryByRole('dialog')).toBeNull()
  })
})
