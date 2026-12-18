import { fireEvent, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { Route, Routes } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import EvaluationsPage from './EvaluationsPage'
import { useToastStore } from '@/components/ui/feedback'
import i18n from '@/i18n'
import { renderWithProviders } from '@/test/utils'
import {
  PROJECT_ID,
  VERSION_ID,
  apiError,
  makeSuite,
  makeVersion,
  page,
  signInAsResearcher,
  stubApi,
  type RecordedCall,
} from '@/components/domain/lifecycle.testing'
import { useAuthStore } from '@/store/auth'
import { useUiStore } from '@/store/ui'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

function escapeRe(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
}

const RUNS = [
  {
    id: 'eval-1',
    suite_id: 'suite-gold',
    project_id: PROJECT_ID,
    model_version_id: VERSION_ID,
    checkpoint_id: null,
    status: 'completed',
    baseline_kind: 'majority',
    is_mock: false,
    started_at: null,
    finished_at: null,
    error_message: null,
    created_at: '2026-09-25T11:00:00Z',
    model_name: 'log-siniflandirici v2',
    headline_metric: { key: 'f1_macro', value: 0.8412, lower_is_better: false },
  },
  {
    id: 'eval-2',
    suite_id: 'suite-gold',
    project_id: PROJECT_ID,
    model_version_id: null,
    checkpoint_id: 'ckpt-100aaaaaaaa',
    status: 'failed',
    baseline_kind: 'majority',
    is_mock: false,
    started_at: null,
    finished_at: null,
    error_message: 'Checkpoint silinmis.',
    created_at: '2026-09-25T10:00:00Z',
    model_name: null,
    headline_metric: null,
  },
]

function mount(route = '/app/evaluations') {
  const api = stubApi({
    '/v1/evaluation-suites': [makeSuite()],
    '/v1/evaluation-runs': page(RUNS),
    '/v1/datasets': page([]),
    '/v1/model-versions': page([makeVersion()]),
    '/v1/models': page([]),
  })
  renderWithProviders(
    <Routes>
      <Route path="/app/evaluations" element={<EvaluationsPage />} />
    </Routes>,
    { route },
  )
  return api
}

describe('Evaluation list', () => {
  beforeEach(() => {
    signInAsResearcher()
    useUiStore.setState({ activeProjectId: PROJECT_ID })
  })
  afterEach(() => useUiStore.setState({ activeProjectId: null }))

  it('states are translated; what was evaluated and the headline metric are visible', async () => {
    mount()
    const table = await screen.findByRole('table')
    await waitFor(() =>
      expect(within(table).getByText('log-siniflandirici v2')).toBeInTheDocument(),
    )
    expect(within(table).getByText(t('training.statuses.completed'))).toBeInTheDocument()
    expect(within(table).getByText(t('training.statuses.failed'))).toBeInTheDocument()
    expect(within(table).queryByText('completed')).toBeNull()
    expect(within(table).getByText('0.8412')).toBeInTheDocument()
    expect(within(table).getByText(/ckpt-100/)).toBeInTheDocument()
  })

  it('"Start evaluation" in the header is the primary action and opens the dialog', async () => {
    mount()
    const start = await screen.findByRole('button', { name: t('evaluations.run') })
    expect(start.className).toContain('bg-signal')
    await userEvent.click(start)
    const dialog = await screen.findByRole('dialog', { name: t('evaluations.run') })
    expect(within(dialog).getByText(t('flows.evaluate.version'))).toBeInTheDocument()
  })

  it('for a generative suite the judge and advanced settings are given in the dialog', async () => {
    // The judge and the advanced metric_config used to be only in the API.
    const { calls } = stubApi({
      '/v1/evaluation-suites': [makeSuite()],
      'POST /v1/evaluation-suites': makeSuite({ id: 'suite-new' }),
      '/v1/evaluation-runs': page([]),
      '/v1/datasets': page([{ id: 'ds-1', name: 'destek', project_id: PROJECT_ID }]),
      '/v1/datasets/ds-1/versions': [{ id: 'dsv-1', version_no: 1, status: 'ready' }],
      '/v1/base-models': page([
        { id: 'judge-1', display_name: 'Qwen yargic', task_types: ['llm-sft'] },
        { id: 'bert-1', display_name: 'BERTurk', task_types: ['text-classification'] },
      ]),
      '/v1/model-versions': page([]),
      '/v1/models': page([]),
    })
    renderWithProviders(
      <Routes>
        <Route path="/app/evaluations" element={<EvaluationsPage />} />
      </Routes>,
      { route: '/app/evaluations?newSuite=1' },
    )
    const dialog = await screen.findByRole('dialog', { name: t('evaluations.createSuite') })
    const pick = async (label: string, option: string) => {
      await userEvent.click(within(dialog).getByRole('button', { name: new RegExp(`^${label}`) }))
      await userEvent.click(await screen.findByRole('option', { name: option }))
    }
    await userEvent.type(within(dialog).getAllByRole('textbox')[0]!, 'destek-yargicli')
    await pick(t('datasets.taskType'), 'llm-sft')
    await pick(t('datasets.title'), 'destek')
    await pick(t('datasets.version'), 'v1')
    await userEvent.click(
      within(dialog).getByRole('switch', { name: t('evaluations.suiteSettings.judge') }),
    )
    const create = within(dialog).getByRole('button', { name: t('app.create') })
    expect(within(dialog).getByTestId('judge-problem')).toHaveTextContent(
      t('evaluations.suiteSettings.judgeModelMissing'),
    )
    expect(create).toBeDisabled()
    await pick(t('evaluations.suiteSettings.judgeModel'), 'Qwen yargic')
    expect(screen.queryByRole('option', { name: 'BERTurk' })).toBeNull()
    await userEvent.type(
      within(dialog).getByRole('textbox', {
        name: t('evaluations.suiteSettings.rubricDescription', { n: 1 }),
      }),
      'Yanit dogru mu?',
    )
    expect(create).toBeEnabled()
    await userEvent.click(create)
    await waitFor(() => {
      const body = calls.find(
        (call) => call.method === 'POST' && call.path === '/v1/evaluation-suites',
      )?.body as { metric_config: Record<string, unknown> } | undefined
      expect(body?.metric_config.judge).toEqual({
        enabled: true,
        base_model_id: 'judge-1',
        rubric: [{ key: 'dogruluk', description: 'Yanit dogru mu?' }],
        scale: [1, 5],
      })
      expect(body?.metric_config.split).toBe('test')
    })
  })

  it('?newSuite=1 opens the create suite dialog', async () => {
    mount('/app/evaluations?newSuite=1')
    expect(
      await screen.findByRole('dialog', { name: t('evaluations.createSuite') }),
    ).toBeInTheDocument()
  })
})

describe('Evaluation suites: gold and delete', () => {
  const GOLD = makeSuite({ run_count: 2 })
  const COPY = makeSuite({
    id: 'suite-copy',
    name: 'SOC gold (yinelenen 2)',
    is_gold: false,
    run_count: 1,
  })

  function mountSuites(extra: Record<string, unknown> = {}) {
    const api = stubApi({
      '/v1/evaluation-suites': [GOLD, COPY],
      '/v1/evaluation-runs': page([]),
      '/v1/datasets': page([]),
      '/v1/model-versions': page([]),
      '/v1/models': page([]),
      ...extra,
    })
    renderWithProviders(
      <Routes>
        <Route path="/app/evaluations" element={<EvaluationsPage />} />
      </Routes>,
      { route: '/app/evaluations' },
    )
    return api
  }

  beforeEach(() => useUiStore.setState({ activeProjectId: PROJECT_ID }))
  afterEach(() => useUiStore.setState({ activeProjectId: null }))

  it('a researcher changes the gold flag but cannot delete the suite', async () => {
    signInAsResearcher()
    const { calls } = mountSuites({ 'POST /v1/evaluation-suites/suite-copy/gold': COPY })
    await screen.findByText('SOC gold (yinelenen 2)')
    expect(screen.queryByRole('button', { name: t('evaluations.deleteSuite') })).toBeNull()
    // The gold set offers "kaldir", the other one "gold yap".
    expect(screen.getByRole('button', { name: t('evaluations.unsetGold') })).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: t('evaluations.setGold') }))
    await waitFor(() => {
      const call = calls.find((c) => c.path === '/v1/evaluation-suites/suite-copy/gold')
      expect(call?.query.get('is_gold')).toBe('true')
    })
  })

  it('an admin deletes the suite by confirming its name; the gold suite is protected', async () => {
    useAuthStore.setState({
      user: {
        id: 'admin-1',
        email: 'admin@example.com',
        display_name: 'Admin',
        is_active: true,
        last_login_at: null,
        roles: ['admin'],
      },
      isReady: true,
    })
    const { calls } = mountSuites({
      'POST /v1/evaluation-suites/suite-copy/delete': {
        message: 'silindi',
        runs_deleted: 1,
        objects_deleted: 2,
      },
    })
    await screen.findByText('SOC gold (yinelenen 2)')
    const deletes = screen.getAllByRole('button', { name: t('evaluations.deleteSuite') })
    // For the gold set the button is disabled and the reason is written.
    const goldDelete = deletes.find(
      (b) => b.getAttribute('title') === t('evaluations.deleteGoldBlocked'),
    )
    expect(goldDelete).toBeDisabled()
    const copyDelete = deletes.find((b) => !b.hasAttribute('disabled'))!
    await userEvent.click(copyDelete)
    const dialog = await screen.findByRole('dialog')
    expect(
      within(dialog).getByText(t('evaluations.deleteSuiteDescription', { count: 1 })),
    ).toBeInTheDocument()
    await userEvent.type(within(dialog).getAllByRole('textbox')[0], 'SOC gold (yinelenen 2)')
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.confirm') }))
    await waitFor(() =>
      expect(calls.find((c) => c.path === '/v1/evaluation-suites/suite-copy/delete')?.body).toEqual(
        { confirm_name: 'SOC gold (yinelenen 2)' },
      ),
    )
  })
})

describe('Evaluation suite creation and list actions', () => {
  beforeEach(() => {
    signInAsResearcher()
    useUiStore.setState({ activeProjectId: PROJECT_ID })
    useToastStore.setState({ toasts: [] })
  })
  afterEach(() => useUiStore.setState({ activeProjectId: null }))

  function suiteRoutes(post: (call: RecordedCall) => unknown) {
    return stubApi({
      '/v1/evaluation-suites': [makeSuite()],
      'POST /v1/evaluation-suites': post,
      '/v1/evaluation-runs': page([]),
      '/v1/datasets': page([{ id: 'ds-1', name: 'soc-loglari', project_id: PROJECT_ID }]),
      '/v1/datasets/ds-1/versions': [
        { id: 'dsv-1', version_no: 1, status: 'ready' },
        { id: 'dsv-2', version_no: 2, status: 'processing' },
      ],
      '/v1/base-models': page([
        { id: 'judge-1', display_name: 'Qwen yargic', task_types: ['llm-sft'] },
      ]),
      '/v1/model-versions': page([]),
      '/v1/models': page([]),
    })
  }

  function mountPage() {
    renderWithProviders(
      <Routes>
        <Route path="/app/evaluations" element={<EvaluationsPage />} />
        <Route path="/app/evaluations/:id" element={<p>degerlendirme detayi</p>} />
      </Routes>,
      { route: '/app/evaluations' },
    )
  }

  async function pickIn(dialog: HTMLElement, label: string, option: string) {
    await userEvent.click(
      within(dialog).getByRole('button', { name: new RegExp(`^${escapeRe(label)}`) }),
    )
    await userEvent.click(await screen.findByRole('option', { name: option }))
  }

  async function openCreate() {
    await userEvent.click(await screen.findByRole('button', { name: t('evaluations.createSuite') }))
    return screen.findByRole('dialog', { name: t('evaluations.createSuite') })
  }

  function nameInput(dialog: HTMLElement) {
    return within(dialog).getByRole('textbox', {
      name: new RegExp(`^${escapeRe(t('evaluations.suiteName'))}`),
    })
  }

  it('classification suite: cancel and close close the dialog; settings and the gold flag are sent', async () => {
    let refuse = true
    const { calls } = suiteRoutes(() =>
      refuse
        ? apiError(409, 'suite_split_missing', 'Veri setinde validation bolumu yok.')
        : makeSuite({ id: 'suite-new' }),
    )
    mountPage()

    let dialog = await openCreate()
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.cancel') }))
    expect(screen.queryByRole('dialog')).toBeNull()
    dialog = await openCreate()
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.close') }))
    expect(screen.queryByRole('dialog')).toBeNull()

    dialog = await openCreate()
    const create = within(dialog).getByRole('button', { name: t('app.create') })
    expect(create).toBeDisabled()
    await userEvent.type(nameInput(dialog), 'soc-dogrulama')
    await pickIn(dialog, t('datasets.title'), 'soc-loglari')
    // Only ready versions can be selected.
    await userEvent.click(
      within(dialog).getByRole('button', {
        name: new RegExp(`^${escapeRe(t('datasets.version'))}`),
      }),
    )
    expect(screen.queryByRole('option', { name: 'v2' })).toBeNull()
    await userEvent.click(await screen.findByRole('option', { name: 'v1' }))
    await pickIn(dialog, t('evaluations.suiteSettings.split'), 'validation')
    await userEvent.type(
      within(dialog).getByRole('spinbutton', { name: t('evaluations.suiteSettings.maxSamples') }),
      '500',
    )
    await userEvent.type(
      within(dialog).getByRole('textbox', { name: t('evaluations.suiteSettings.positiveLabel') }),
      'saldiri',
    )
    await userEvent.type(
      within(dialog).getByRole('textbox', { name: t('evaluations.suiteSettings.subgroupField') }),
      'kaynak',
    )
    const gold = within(dialog).getByRole('switch', { name: t('evaluations.goldSet') })
    await userEvent.click(gold)
    expect(gold).toHaveAttribute('aria-checked', 'true')

    // The first attempt is rejected: the reason is in the dialog, the dialog stays open.
    await userEvent.click(create)
    expect(
      await within(dialog).findByText('Veri setinde validation bolumu yok.'),
    ).toBeInTheDocument()
    refuse = false
    await userEvent.click(create)
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
    expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
      tone: 'ok',
      title: t('evaluations.createSuite'),
    })
    const posts = calls.filter(
      (call) => call.method === 'POST' && call.path === '/v1/evaluation-suites',
    )
    expect(posts).toHaveLength(2)
    expect(posts[1]!.body).toEqual({
      project_id: PROJECT_ID,
      name: 'soc-dogrulama',
      task_type: 'text-classification',
      modality: 'text',
      dataset_version_id: 'dsv-1',
      metric_config: {
        primary_metric: 'f1_macro',
        baseline: 'majority',
        tpr_operating_points: [0.9, 0.95, 0.99],
        error_analysis_top_n: 50,
        split: 'validation',
        max_samples: 500,
        positive_label: 'saldiri',
        subgroup_field: 'kaynak',
      },
      is_gold: true,
    })

    // In the reopened dialog the name and advanced settings come back reset.
    dialog = await openCreate()
    expect(nameInput(dialog)).toHaveValue('')
    expect(
      within(dialog).getByRole('spinbutton', { name: t('evaluations.suiteSettings.maxSamples') }),
    ).toHaveValue(null)
  })

  it('generative suite with a judge: a rubric is added and removed, the scale is checked', async () => {
    const { calls } = suiteRoutes(() => makeSuite({ id: 'suite-new' }))
    mountPage()
    const dialog = await openCreate()
    await userEvent.type(nameInput(dialog), 'destek-yanitlari')
    await pickIn(dialog, t('datasets.taskType'), 'llm-sft')
    await pickIn(dialog, t('datasets.title'), 'soc-loglari')
    await pickIn(dialog, t('datasets.version'), 'v1')
    await userEvent.type(
      within(dialog).getByRole('textbox', { name: t('evaluations.suiteSettings.systemPrompt') }),
      'Kisa yanit ver.',
    )
    await userEvent.click(
      within(dialog).getByRole('switch', { name: t('evaluations.suiteSettings.judge') }),
    )
    await pickIn(dialog, t('evaluations.suiteSettings.judgeModel'), 'Qwen yargic')
    const problem = () => within(dialog).queryByTestId('judge-problem')
    const key = (n: number) =>
      within(dialog).getByRole('textbox', { name: t('evaluations.suiteSettings.rubricKey', { n }) })
    const description = (n: number) =>
      within(dialog).getByRole('textbox', {
        name: t('evaluations.suiteSettings.rubricDescription', { n }),
      })
    const addCriterion = () =>
      userEvent.click(
        within(dialog).getByRole('button', { name: t('evaluations.suiteSettings.rubricAdd') }),
      )
    await userEvent.type(description(1), 'Yanit dogru mu?')
    expect(problem()).toBeNull()

    // A duplicate key is rejected; a half-filled row counts as missing.
    await addCriterion()
    await userEvent.type(key(2), 'dogruluk')
    expect(problem()).toHaveTextContent(t('evaluations.suiteSettings.rubricIncomplete'))
    await userEvent.type(description(2), 'Kaynak gosteriyor mu?')
    expect(problem()).toHaveTextContent(t('evaluations.suiteSettings.rubricDuplicate'))
    await userEvent.clear(key(2))
    await userEvent.type(key(2), 'kaynak')
    expect(problem()).toBeNull()
    await addCriterion()
    await userEvent.type(key(3), 'gecici')
    await userEvent.click(
      within(dialog).getByRole('button', {
        name: t('evaluations.suiteSettings.rubricRemove', { n: 3 }),
      }),
    )
    expect(
      within(dialog).queryByRole('textbox', {
        name: t('evaluations.suiteSettings.rubricKey', { n: 3 }),
      }),
    ).toBeNull()

    // Scale: the lower bound must be smaller than the upper bound.
    const scaleMin = within(dialog).getByRole('spinbutton', {
      name: t('evaluations.suiteSettings.scaleMin'),
    })
    const scaleMax = within(dialog).getByRole('spinbutton', {
      name: t('evaluations.suiteSettings.scaleMax'),
    })
    const create = within(dialog).getByRole('button', { name: t('app.create') })
    fireEvent.change(scaleMin, { target: { value: '6' } })
    expect(problem()).toHaveTextContent(t('evaluations.suiteSettings.scaleInvalid'))
    expect(create).toBeDisabled()
    fireEvent.change(scaleMin, { target: { value: '2' } })
    fireEvent.change(scaleMax, { target: { value: '7' } })
    expect(problem()).toBeNull()

    await userEvent.click(create)
    await waitFor(() =>
      expect(
        calls.some((call) => call.method === 'POST' && call.path === '/v1/evaluation-suites'),
      ).toBe(true),
    )
    const body = calls.find(
      (call) => call.method === 'POST' && call.path === '/v1/evaluation-suites',
    )?.body as { metric_config: Record<string, unknown> }
    expect(body.metric_config).toMatchObject({
      primary_metric: 'eval_loss',
      split: 'test',
      system_prompt: 'Kisa yanit ver.',
      judge: {
        enabled: true,
        base_model_id: 'judge-1',
        rubric: [
          { key: 'dogruluk', description: 'Yanit dogru mu?' },
          { key: 'kaynak', description: 'Kaynak gosteriyor mu?' },
        ],
        scale: [2, 7],
      },
    })
  })

  it('an evaluation is started from the empty list; the dialog closes with cancel', async () => {
    stubApi({
      '/v1/evaluation-suites': [makeSuite()],
      '/v1/evaluation-runs': page([]),
      '/v1/datasets': page([]),
      '/v1/model-versions': page([makeVersion()]),
      '/v1/models': page([]),
    })
    mountPage()
    await screen.findByText(t('evaluations.emptyTitle'))
    // One button in the header and one in the empty state; the second is the empty state's.
    const startButtons = screen.getAllByRole('button', { name: t('evaluations.run') })
    expect(startButtons).toHaveLength(2)
    await userEvent.click(startButtons[1]!)
    const dialog = await screen.findByRole('dialog', { name: t('evaluations.run') })
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.cancel') }))
    expect(screen.queryByRole('dialog')).toBeNull()
  })

  it('clicking a row opens the evaluation detail', async () => {
    stubApi({
      '/v1/evaluation-suites': [makeSuite()],
      '/v1/evaluation-runs': page(RUNS),
      '/v1/datasets': page([]),
      '/v1/model-versions': page([]),
      '/v1/models': page([]),
    })
    mountPage()
    await userEvent.click(await screen.findByText('log-siniflandirici v2'))
    expect(await screen.findByText('degerlendirme detayi')).toBeInTheDocument()
  })

  it("if the gold flag or deletion is rejected the server's reason is reported; cancel does not delete", async () => {
    useAuthStore.setState({
      user: {
        id: 'admin-1',
        email: 'admin@example.com',
        display_name: 'Admin',
        is_active: true,
        last_login_at: null,
        roles: ['admin'],
      },
      isReady: true,
    })
    const copy = makeSuite({ id: 'suite-copy', name: 'kopya set', is_gold: false, run_count: 0 })
    const { calls } = stubApi({
      '/v1/evaluation-suites': [makeSuite(), copy],
      'POST /v1/evaluation-suites/suite-copy/gold': apiError(
        409,
        'gold_suite_task_conflict',
        'Gold set yalnizca siniflandirma setlerinden secilir.',
      ),
      'POST /v1/evaluation-suites/suite-copy/delete': apiError(
        409,
        'suite_in_use',
        'Bu set calisan bir degerlendirmede kullaniliyor.',
      ),
      '/v1/evaluation-runs': page([]),
      '/v1/datasets': page([]),
      '/v1/model-versions': page([]),
      '/v1/models': page([]),
    })
    mountPage()
    await userEvent.click(await screen.findByRole('button', { name: t('evaluations.setGold') }))
    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        tone: 'danger',
        title: 'Gold set yalnizca siniflandirma setlerinden secilir.',
      }),
    )

    const remove = () =>
      screen
        .getAllByRole('button', { name: t('evaluations.deleteSuite') })
        .find((button) => !button.hasAttribute('disabled'))!
    await userEvent.click(remove())
    let dialog = await screen.findByRole('dialog')
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.cancel') }))
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(calls.some((call) => call.path.endsWith('/delete'))).toBe(false)

    await userEvent.click(remove())
    dialog = await screen.findByRole('dialog')
    await userEvent.type(within(dialog).getAllByRole('textbox')[0]!, 'kopya set')
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.confirm') }))
    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        tone: 'danger',
        title: 'Bu set calisan bir degerlendirmede kullaniliyor.',
      }),
    )
    // On a rejected deletion the dialog stays open: the user can read the reason and cancel.
    expect(screen.getByRole('dialog')).toBeInTheDocument()
  })
})
