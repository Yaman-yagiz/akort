import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { Route, Routes, useLocation } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import NewSweepPage from './NewSweepPage'
import {
  apiError,
  signInAsMaintainer,
  stubApi as stubRoutes,
  type RecordedCall,
} from '@/components/domain/lifecycle.testing'
import { useToastStore } from '@/components/ui/feedback'
import i18n from '@/i18n'
import { renderWithProviders } from '@/test/utils'
import { useUiStore } from '@/store/ui'

const PROJECT_ID = '11111111-1111-1111-1111-111111111111'
const DATASET_ID = '22222222-2222-2222-2222-222222222222'
const VERSION_ID = '33333333-3333-3333-3333-333333333333'
const SWEEP_ID = '77777777-7777-7777-7777-777777777777'

const TC_TEMPLATE = {
  key: 'text-classification',
  name: 'Text classification',
  description: 'Etiketli metin.',
  modality: 'text',
  task_type: 'text-classification',
  version: '1',
  accepted_formats: ['text-classification'],
  requires_base_model: true,
  requires_tokenization_preview: false,
  supports_resume: true,
  supports_generation_samples: false,
  supports_init_from: false,
  tags: [],
  config_schema: {
    properties: {
      learning_rate: { type: 'number', default: 0.00005, minimum: 0.000001 },
      num_epochs: { type: 'number', default: 3 },
      per_device_batch_size: { type: 'integer', default: 16, minimum: 1 },
      class_weighting: { enum: ['none', 'balanced'], default: 'none' },
      seed: { type: 'integer', default: 42 },
    },
  },
  hardware_defaults: {},
}

const SFT_TEMPLATE = {
  ...TC_TEMPLATE,
  key: 'llm-sft-lora',
  name: 'LLM SFT (QLoRA/LoRA)',
  task_type: 'llm-sft',
  accepted_formats: ['instruction'],
  requires_tokenization_preview: true,
  config_schema: {
    properties: {
      learning_rate: { type: 'number', default: 0.0002 },
      lora_r: { type: 'integer', default: 16, minimum: 4 },
      packing: { type: 'boolean', default: false },
      system_prompt: { anyOf: [{ type: 'string' }, { type: 'null' }], default: null },
    },
  },
}

const EVAL_TEMPLATE = { ...TC_TEMPLATE, key: 'evaluation-only', name: 'Evaluation only' }

const DATASET = {
  id: DATASET_ID,
  project_id: PROJECT_ID,
  name: 'Log classification',
  description: null,
  modality: 'text',
  task_type: 'text-classification',
  dataset_format: 'text-classification',
  license: null,
  tags: [],
  classification: 'internal',
  retention_note: null,
  deidentified: null,
  created_at: '2026-01-01T00:00:00Z',
  updated_at: '2026-01-01T00:00:00Z',
}

const VERSION = {
  id: VERSION_ID,
  dataset_id: DATASET_ID,
  version_no: 1,
  status: 'ready',
  row_count: 120,
  created_at: '2026-01-01T00:00:00Z',
}

const VRAM_ISSUE = {
  code: 'vram_exceeded',
  severity: 'error',
  message: 'Tahmini VRAM 9800 MB, kapasite 8188 MB.',
  field: null,
  detail: { estimate_mb: 9800, capacity_mb: 8188 },
  fix: null,
}

const PLAN = {
  requested: 2,
  viable: 1,
  trials: [
    {
      overrides: { learning_rate: 0.000025 },
      can_queue: true,
      issues: [],
      vram_mb: 2100,
      vram_capacity_mb: 8188,
      duration_seconds: 90,
    },
    {
      overrides: { learning_rate: 0.00005 },
      can_queue: false,
      issues: [VRAM_ISSUE],
      vram_mb: 9800,
      vram_capacity_mb: 8188,
      duration_seconds: null,
    },
  ],
  common_issues: [],
  metric_key: 'eval/f1_macro',
  lower_is_better: false,
  metric_options: ['eval/f1_macro', 'eval/accuracy', 'eval/loss'],
  requires_tokenization_preview: false,
  estimated_seconds: 90,
  estimated_trials: 1,
}

interface Call {
  path: string
  method: string
  body: Record<string, unknown> | undefined
}

function apiMock(routes: Record<string, unknown>, calls: Call[]) {
  return vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = new URL(typeof input === 'string' ? input : input.toString(), 'http://test')
    const body = init?.body ? (JSON.parse(String(init.body)) as Record<string, unknown>) : undefined
    calls.push({ path: url.pathname, method: init?.method ?? 'GET', body })
    const match = Object.keys(routes).find((pattern) => url.pathname.endsWith(pattern))
    const payload = match ? routes[match] : { code: 'not_found', message: 'yok', detail: {} }
    return new Response(JSON.stringify(payload), {
      status: match ? 200 : 404,
      headers: { 'content-type': 'application/json' },
    })
  })
}

const page = <T,>(items: T[]) => ({ items, total: items.length, limit: 100, offset: 0 })

function mount(calls: Call[], plan: unknown = PLAN) {
  vi.stubGlobal(
    'fetch',
    apiMock(
      {
        '/v1/templates': [SFT_TEMPLATE, TC_TEMPLATE, EVAL_TEMPLATE],
        '/v1/datasets': page([DATASET]),
        [`/v1/datasets/${DATASET_ID}/versions`]: [VERSION],
        '/v1/base-models': page([]),
        '/v1/hardware/detected': { name: 'Test', backend: 'cuda' },
        '/v1/training/sweeps/plan': plan,
        '/v1/training/sweeps': { id: SWEEP_ID, name: 'lr', project_id: PROJECT_ID },
      },
      calls,
    ),
  )
  return renderWithProviders(<NewSweepPage />)
}

const planCalls = (calls: Call[]) => calls.filter((call) => call.path.endsWith('/sweeps/plan'))

describe('New sweep', () => {
  beforeEach(() => useUiStore.setState({ activeProjectId: PROJECT_ID }))
  afterEach(() => vi.unstubAllGlobals())

  it('does not offer an evaluation template as sweepable', async () => {
    mount([])
    await screen.findByRole('radio', {
      name: new RegExp(i18n.t('trainingForm.templateNames.text-classification')),
    })
    expect(
      screen.queryByRole('radio', {
        name: new RegExp(i18n.t('trainingForm.templateNames.evaluation-only')),
      }),
    ).toBeNull()
  })

  it('builds the search space from the rows and plans the trials before starting', async () => {
    const calls: Call[] = []
    mount(calls)
    await userEvent.click(
      await screen.findByRole('radio', {
        name: new RegExp(i18n.t('trainingForm.templateNames.text-classification')),
      }),
    )

    // The learning rate is suggested as half the default, the default itself and double it.
    await waitFor(() => expect(planCalls(calls).length).toBeGreaterThan(0))
    const body = planCalls(calls).at(-1)!.body!
    expect(body.template_key).toBe('text-classification')
    expect(body.search_space).toEqual({ learning_rate: [0.000025, 0.00005, 0.0001] })
    // In a grid, the search space determines the number of trials.
    expect(body.max_trials).toBe(50)
    expect(body.base_config).toMatchObject({ num_epochs: 3 })

    // A trial that will be rejected is shown WITH ITS REASON, in the UI language.
    expect(
      await screen.findByText(i18n.t('sweeps.form.planSummary', { viable: 1, requested: 2 })),
    ).toBeInTheDocument()
    expect(screen.getByText(/Estimated VRAM is 9.57 GiB/)).toBeInTheDocument()
    expect(screen.queryByText(/kapasite 8188 MB/)).toBeNull()

    // It cannot start without a name; the reason is written under the button.
    const submit = screen.getByRole('button', { name: i18n.t('sweeps.create') })
    expect(submit).toBeDisabled()
    expect(screen.getByText(i18n.t('sweeps.form.blockers.name'))).toBeInTheDocument()

    await userEvent.type(screen.getByPlaceholderText(i18n.t('sweeps.form.namePlaceholder')), 'lr')
    await waitFor(() => expect(submit).toBeEnabled())
    await userEvent.click(submit)
    await waitFor(() =>
      expect(
        calls.some((call) => call.method === 'POST' && call.path.endsWith('/v1/training/sweeps')),
      ).toBe(true),
    )
    const created = calls.find(
      (call) => call.method === 'POST' && call.path.endsWith('/v1/training/sweeps'),
    )!.body!
    expect(created).toMatchObject({
      name: 'lr',
      template_key: 'text-classification',
      search_space: { learning_rate: [0.000025, 0.00005, 0.0001] },
    })
  })

  it('requests no plan for an invalid row and writes the reason under the row', async () => {
    const calls: Call[] = []
    mount(calls)
    await userEvent.click(
      await screen.findByRole('radio', {
        name: new RegExp(i18n.t('trainingForm.templateNames.text-classification')),
      }),
    )
    const values = await screen.findByLabelText(i18n.t('sweeps.form.values'))
    await waitFor(() => expect(planCalls(calls).length).toBeGreaterThan(0))
    const before = planCalls(calls).length

    await userEvent.clear(values)
    await userEvent.type(values, 'hizli')
    expect(await screen.findByText(i18n.t('sweeps.form.rowErrors.number'))).toBeInTheDocument()
    await new Promise((resolve) => setTimeout(resolve, 500))
    expect(planCalls(calls).length).toBe(before)
  })

  it('in an LLM template fields that determine the preview are not swept, and it does not start without confirmation', async () => {
    const calls: Call[] = []
    mount(calls, { ...PLAN, requires_tokenization_preview: true })
    await screen.findByRole('radio', { name: /LLM SFT/ })
    await waitFor(() => expect(planCalls(calls).length).toBeGreaterThan(0))

    const fieldSelect = screen.getByRole('button', {
      name: i18n.t('sweeps.form.fieldLabel', { n: 1 }),
    })
    expect(fieldSelect).toHaveTextContent('learning_rate')
    await userEvent.click(fieldSelect)
    const options = screen.getAllByRole('option').map((option) => option.textContent)
    expect(options.some((text) => text?.includes('lora_r'))).toBe(true)
    expect(options.some((text) => text?.includes('packing'))).toBe(false)
    await userEvent.keyboard('{Escape}')

    await userEvent.type(screen.getByPlaceholderText(i18n.t('sweeps.form.namePlaceholder')), 'x')
    expect(screen.getByText(i18n.t('sweeps.form.blockers.preview'))).toBeInTheDocument()
    expect(screen.getByRole('button', { name: i18n.t('sweeps.create') })).toBeDisabled()
  })
})

/* -------------------- Form actions (stubApi: method-specific routes) -------------------- */

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)
const CHAT_ID = '44444444-4444-4444-4444-444444444444'
const CHAT_VERSION_ID = '55555555-5555-5555-5555-555555555555'

/** SFT: the dataset format is also carried in the config (synced from the dataset). */
const SFT_FORMAT_TEMPLATE = {
  ...SFT_TEMPLATE,
  accepted_formats: ['instruction', 'chat'],
  config_schema: {
    properties: {
      ...SFT_TEMPLATE.config_schema.properties,
      dataset_format: { enum: ['instruction', 'chat'], default: 'instruction' },
    },
  },
}
const CHAT_DATASET = {
  ...DATASET,
  id: CHAT_ID,
  name: 'Destek sohbetleri',
  task_type: 'llm-sft',
  dataset_format: 'chat',
}
const CHAT_VERSION = { ...VERSION, id: CHAT_VERSION_ID, dataset_id: CHAT_ID, row_count: 300 }
const BASE_MODEL = {
  id: 'bm-1',
  display_name: 'Kucuk model',
  param_count: 500_000_000,
  source: 'hf',
  modality: 'text',
  is_verified: true,
  is_verified_on_this_gpu: true,
  verified_gpu_model: 'RTX 4060',
}
const PREVIEW = {
  base_model: 'Kucuk model',
  chat_template_source: 'base_model',
  pad_token: '<pad>',
  eos_token: '<eos>',
  bos_token: null,
  padding_side: 'right',
  vocab_size: 32000,
  max_seq_length: 1024,
  train_on_completions_only: true,
  warnings: [],
  fingerprint: 'parmak-izi-1',
  length_stats: { sampled_rows: 3, histogram: [] },
  samples: [],
}

function Where() {
  const location = useLocation()
  return <p data-testid="where">{location.pathname + location.search}</p>
}

function mountForm(extra: Record<string, unknown> = {}) {
  const api = stubRoutes({
    'GET /v1/templates': [SFT_FORMAT_TEMPLATE, TC_TEMPLATE, EVAL_TEMPLATE],
    'GET /v1/datasets': page([DATASET, CHAT_DATASET]),
    [`GET /v1/datasets/${DATASET_ID}/versions`]: [VERSION],
    [`GET /v1/datasets/${CHAT_ID}/versions`]: [CHAT_VERSION],
    'GET /v1/base-models': page([BASE_MODEL]),
    'GET /v1/hardware/detected': { name: 'Test', backend: 'cuda' },
    'POST /v1/training/sweeps/plan': PLAN,
    'POST /v1/training/sweeps': { id: SWEEP_ID, name: 'lr', project_id: PROJECT_ID },
    ...extra,
  })
  renderWithProviders(
    <Routes>
      <Route path="/app/sweeps/new" element={<NewSweepPage />} />
      <Route path="/app/sweeps" element={<Where />} />
    </Routes>,
    { route: '/app/sweeps/new' },
  )
  return api
}

const plans = (calls: RecordedCall[]) =>
  calls.filter((call) => call.method === 'POST' && call.path === '/v1/training/sweeps/plan')
const lastPlan = (calls: RecordedCall[]) =>
  plans(calls).at(-1)?.body as Record<string, unknown> | undefined

/** A required field's label ends with "*"; the name is matched as a prefix. */
const named = (label: string) => (name: string) => name.startsWith(label)

async function choose(trigger: HTMLElement, option: (name: string) => boolean) {
  await userEvent.click(trigger)
  await userEvent.click(await screen.findByRole('option', { name: option }))
}

async function pickTextClassification() {
  await userEvent.click(
    await screen.findByRole('radio', {
      name: new RegExp(t('trainingForm.templateNames.text-classification')),
    }),
  )
}

describe('New sweep: form actions', () => {
  beforeEach(() => {
    useUiStore.setState({ activeProjectId: PROJECT_ID })
    useToastStore.setState({ toasts: [] })
    signInAsMaintainer()
    // An earlier test's `unstubAllGlobals` call removes the mock from setup;
    // the preview's length chart (ResponsiveContainer) needs it.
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

  it('rows are edited: range and log, field change, choices, add and delete are reflected in the plan', async () => {
    const { calls } = mountForm()
    await pickTextClassification()
    await waitFor(() =>
      expect(lastPlan(calls)?.search_space).toEqual({ learning_rate: [0.000025, 0.00005, 0.0001] }),
    )

    // The learning rate is searched over a logarithmic range.
    await userEvent.click(screen.getByRole('radio', { name: t('sweeps.form.range') }))
    await userEvent.type(screen.getByLabelText(t('sweeps.form.min')), '0.00001')
    await userEvent.type(screen.getByLabelText(t('sweeps.form.max')), '0.001')
    await userEvent.clear(screen.getByLabelText(t('sweeps.form.count')))
    await userEvent.type(screen.getByLabelText(t('sweeps.form.count')), '4')
    await userEvent.click(screen.getByRole('switch', { name: t('sweeps.form.log') }))
    expect(screen.getByText(t('sweeps.form.logHint'))).toBeInTheDocument()
    await waitFor(() =>
      expect(lastPlan(calls)?.search_space).toEqual({
        learning_rate: { min: 0.00001, max: 0.001, count: 4, scale: 'log' },
      }),
    )

    // A new row suggests the next field; it turns into a field with options.
    await userEvent.click(screen.getByRole('button', { name: t('sweeps.form.addRow') }))
    const second = screen.getByRole('button', { name: t('sweeps.form.fieldLabel', { n: 2 }) })
    expect(second).toHaveTextContent('per_device_batch_size')
    await choose(second, (name) => name.includes('class_weighting'))
    const none = screen.getByRole('switch', { name: 'none' })
    expect(none).toHaveAttribute('aria-checked', 'true')
    await userEvent.click(none)
    await waitFor(() =>
      expect(lastPlan(calls)?.search_space).toEqual({
        learning_rate: { min: 0.00001, max: 0.001, count: 4, scale: 'log' },
        class_weighting: ['balanced'],
      }),
    )

    // The first row is deleted; its option becomes available again.
    await userEvent.click(
      screen.getByRole('button', { name: t('sweeps.form.removeRow', { field: 'learning_rate' }) }),
    )
    await userEvent.click(screen.getByRole('switch', { name: 'none' }))
    await waitFor(() =>
      expect(lastPlan(calls)?.search_space).toEqual({ class_weighting: ['balanced', 'none'] }),
    )
    expect(screen.getByText(/"class_weighting"/)).toBeInTheDocument()

    // An invalid range is written under the row and no plan is requested.
    await userEvent.click(screen.getByRole('button', { name: t('sweeps.form.addRow') }))
    await userEvent.click(screen.getAllByRole('radio', { name: t('sweeps.form.range') }).at(-1)!)
    await userEvent.type(screen.getAllByLabelText(t('sweeps.form.min')).at(-1)!, '9')
    await userEvent.type(screen.getAllByLabelText(t('sweeps.form.max')).at(-1)!, '3')
    expect(await screen.findByText(t('sweeps.form.rowErrors.range_order'))).toBeInTheDocument()
    await userEvent.type(screen.getByPlaceholderText(t('sweeps.form.namePlaceholder')), 'lr')
    expect(screen.getByText(t('sweeps.form.blockers.space'))).toBeInTheDocument()
  })

  it('data, model, strategy, fixed settings and metric are chosen; starting goes to the sweep', async () => {
    const { calls } = mountForm()
    await pickTextClassification()

    await choose(screen.getByRole('button', { name: named(t('datasets.title')) }), (name) =>
      name.startsWith('Log classification'),
    )
    const versionSelect = screen.getByRole('button', { name: named(t('datasets.version')) })
    await waitFor(() => expect(versionSelect).toHaveTextContent('v1'))
    await choose(versionSelect, (name) => name.startsWith('v1'))
    await choose(
      await screen.findByRole('button', { name: named(t('training.baseModel')) }),
      (name) => name.startsWith('Kucuk model'),
    )
    await userEvent.type(screen.getByLabelText(t('training.modelName')), 'lr-modeli')

    const search = screen.getByText(t('sweeps.form.searchTitle')).closest('aside')!
    await choose(within(search).getByRole('button', { name: t('sweeps.strategy') }), (name) =>
      name.startsWith(t('sweeps.strategies.random')),
    )
    const maxTrials = within(search).getByLabelText(t('sweeps.maxTrials'))
    await userEvent.clear(maxTrials)
    await userEvent.type(maxTrials, '5')
    const seed = within(search).getByLabelText(t('sweeps.seed'))
    await userEvent.clear(seed)
    await userEvent.type(seed, '7')
    expect(within(search).getByText(t('sweeps.seedHint'))).toBeInTheDocument()

    // Fixed setting: the advanced fields open, the epoch changes.
    await userEvent.click(
      screen.getByRole('switch', { name: (name) => name.startsWith('Advanced settings') }),
    )
    const epochs = screen.getByRole('spinbutton', { name: /num_epochs/ })
    await userEvent.clear(epochs)
    await userEvent.type(epochs, '5')

    await waitFor(() =>
      expect(lastPlan(calls)).toMatchObject({
        strategy: 'random',
        max_trials: 5,
        seed: 7,
        dataset_version_id: VERSION_ID,
        base_model_id: 'bm-1',
        base_config: { num_epochs: 5 },
      }),
    )
    await choose(
      within(search).getByRole('button', { name: t('sweeps.metric') }),
      (name) => name === 'eval/accuracy',
    )
    await userEvent.type(screen.getByPlaceholderText(t('sweeps.form.namePlaceholder')), 'lr')
    const submit = screen.getByRole('button', { name: t('sweeps.create') })
    await waitFor(() => expect(submit).toBeEnabled())
    await userEvent.click(submit)

    expect(await screen.findByTestId('where')).toHaveTextContent(`/app/sweeps?sweep=${SWEEP_ID}`)
    expect(useToastStore.getState().toasts.at(-1)?.title).toBe(t('sweeps.created'))
    const created = calls.find(
      (call) => call.method === 'POST' && call.path === '/v1/training/sweeps',
    )!.body
    expect(created).toMatchObject({
      name: 'lr',
      fine_tuned_model_name: 'lr-modeli',
      metric_key: 'eval/accuracy',
      strategy: 'random',
      max_trials: 5,
      seed: 7,
    })
  })

  it("on a start rejection the shared reason and each combination's own reason are shown", async () => {
    const tooBig = { ...VRAM_ISSUE, detail: { estimate_mb: 12000, capacity_mb: 8188 } }
    const disk = { ...VRAM_ISSUE, code: 'ozel_disk', message: 'Disk dolu.', detail: {} }
    mountForm({
      'POST /v1/training/sweeps': apiError(
        412,
        'sweep_no_viable_trials',
        'Taramanin hicbir denemesi kuyruga alinamadi; tarama olusturulmadi.',
        {
          requested: 3,
          issues: [disk],
          rejected: [
            {
              overrides: { learning_rate: 0.000025 },
              code: 'preflight_failed',
              reason: 'On-ucus basarisiz.',
              issues: [tooBig, disk],
            },
            // A combination rejected only for the common reason is not repeated in the list.
            { overrides: { learning_rate: 0.00005 }, issues: [disk] },
            {
              overrides: { learning_rate: 0.0001 },
              code: 'quota_exceeded',
              reason: 'Proje GPU-saat kotasi doldu.',
              issues: [],
            },
          ],
        },
      ),
    })
    await pickTextClassification()
    await userEvent.type(screen.getByPlaceholderText(t('sweeps.form.namePlaceholder')), 'lr')
    const submit = screen.getByRole('button', { name: t('sweeps.create') })
    await waitFor(() => expect(submit).toBeEnabled())
    await userEvent.click(submit)

    expect(await screen.findByText(t('errors.sweep_no_viable_trials'))).toBeInTheDocument()
    // Rejected combinations used to be neither collected nor shown.
    const rejected = screen.getByTestId('sweep-rejected-trials')
    expect(rejected).toHaveTextContent(t('sweeps.form.rejectedTrials'))
    expect(rejected).toHaveTextContent('learning_rate=0.000025')
    expect(rejected).toHaveTextContent(/Estimated VRAM is 11.72 GiB/)
    expect(rejected).toHaveTextContent('learning_rate=0.0001')
    expect(rejected).not.toHaveTextContent('learning_rate=0.00005')
    expect(screen.getAllByText('Disk dolu.')).toHaveLength(1)
    expect(screen.queryByTestId('where')).toBeNull()
  })

  it('a plan error in the panel and under the button; the shared reason is written once', async () => {
    let planned = 0
    const common = { ...VRAM_ISSUE, code: 'ozel_kural', message: 'Veri seti secilmedi.' }
    mountForm({
      'POST /v1/training/sweeps/plan': () =>
        ++planned === 1
          ? apiError(422, 'sweep_metric_unknown', 'Metrik bilinmiyor', {
              metric: 'eval/bleu',
              available: 'eval/f1_macro',
            })
          : {
              ...PLAN,
              viable: 0,
              common_issues: [common],
              trials: PLAN.trials.map((trial) => ({
                ...trial,
                can_queue: false,
                issues: [common],
              })),
              estimated_seconds: null,
            },
    })
    await pickTextClassification()
    const panel = await screen.findByTestId('sweep-plan')
    expect(
      await within(panel).findByText(
        t('errors.sweep_metric_unknown', { metric: 'eval/bleu', available: 'eval/f1_macro' }),
      ),
    ).toBeInTheDocument()
    await userEvent.type(screen.getByPlaceholderText(t('sweeps.form.namePlaceholder')), 'lr')
    expect(screen.getByText(t('sweeps.form.blockers.planError'))).toBeInTheDocument()

    // When a row changes the plan is requested again: the common reason once at the top.
    await userEvent.clear(screen.getByLabelText(t('sweeps.form.values')))
    await userEvent.type(screen.getByLabelText(t('sweeps.form.values')), '0.0001, 0.0002')
    expect(await within(panel).findByText(t('sweeps.form.planCommon'))).toBeInTheDocument()
    expect(within(panel).getAllByText('Veri seti secilmedi.')).toHaveLength(1)
    expect(within(panel).getByText(t('sweeps.form.planNoEstimate'))).toBeInTheDocument()
    expect(screen.getByText(t('sweeps.form.blockers.noViable'))).toBeInTheDocument()
  })

  it("LLM: the dataset's format goes into the settings; a preview rejection is shown, generated and confirmed", async () => {
    let previews = 0
    const { calls } = mountForm({
      'POST /v1/training/sweeps/plan': { ...PLAN, requires_tokenization_preview: true },
      'POST /v1/training/tokenization-preview': () =>
        ++previews === 1 ? apiError(409, 'conflict', 'Tokenizer indirilemedi') : PREVIEW,
    })
    await screen.findByRole('radio', { name: /LLM SFT/ })
    const generate = await screen.findByRole('button', {
      name: t('training.tokenization.generate'),
    })
    expect(generate).toBeDisabled()
    expect(screen.getByText(t('trainingForm.previewNeedsSelection'))).toBeInTheDocument()

    await choose(screen.getByRole('button', { name: named(t('datasets.title')) }), (name) =>
      name.startsWith('Destek sohbetleri'),
    )
    await choose(
      await screen.findByRole('button', { name: named(t('training.baseModel')) }),
      (name) => name.startsWith('Kucuk model'),
    )
    await waitFor(() =>
      expect(lastPlan(calls)).toMatchObject({
        dataset_version_id: CHAT_VERSION_ID,
        base_config: { dataset_format: 'chat' },
      }),
    )

    await waitFor(() => expect(generate).toBeEnabled())
    await userEvent.click(generate)
    expect(await screen.findByText('Tokenizer indirilemedi')).toBeInTheDocument()
    await userEvent.click(generate)
    const approve = await screen.findByRole('button', { name: t('training.tokenization.approve') })
    expect(screen.queryByText('Tokenizer indirilemedi')).toBeNull()
    const request = calls.filter((call) => call.path === '/v1/training/tokenization-preview').at(-1)
    expect(request?.body).toMatchObject({
      template_key: 'llm-sft-lora',
      dataset_version_id: CHAT_VERSION_ID,
      base_model_id: 'bm-1',
      sample_count: 3,
    })

    await userEvent.click(approve)
    expect(screen.getByRole('button', { name: t('training.tokenization.approved') })).toBeDisabled()
    await userEvent.type(screen.getByPlaceholderText(t('sweeps.form.namePlaceholder')), 'sft')
    await waitFor(() =>
      expect(lastPlan(calls)?.tokenization_preview_fingerprint).toBe('parmak-izi-1'),
    )
    expect(
      screen.getByRole('button', { name: t('training.tokenization.regenerate') }),
    ).toBeEnabled()
  })
})
