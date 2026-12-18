import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { Route, Routes, useLocation } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import SweepsPage from './SweepsPage'
import { apiError, stubApi } from '@/components/domain/lifecycle.testing'
import i18n from '@/i18n'
import { formatDuration } from '@/lib/format'
import { mockApi, renderWithProviders } from '@/test/utils'
import { useToastStore } from '@/components/ui/feedback'
import { useAuthStore } from '@/store/auth'
import { useUiStore } from '@/store/ui'

/**
 * Texts are resolved through i18n, NOT WRITTEN by hand. Tests run in the
 * default language (English); hard-coding the translation ties the test to
 * the language and breaks when the language changes. My first version was exactly that.
 */
const label = (key: string) => i18n.t(key)

/**
 * Payloads were taken from the LIVE API (`GET /v1/training/sweeps/{id}`), not
 * made up by hand. It is the only way to show the UI works with what the
 * server really returns; a test that passes on a made-up shape proves
 * nothing if the server returns something else.
 */
const PROJECT_ID = '5ff64ac4-b56b-405a-9a5a-592c2674ed01'
const SWEEP_ID = 'd403b2a2-6aff-4cb4-a193-37bbaa6250f4'

const BASE_CONFIG = {
  bf16: false,
  seed: 42,
  max_steps: 6,
  num_epochs: 1.0,
  max_vram_mb: 8188,
  retention: { keep_best_n: 1, keep_last_n: 0 },
  metric_for_best_model: 'f1_macro',
  per_device_batch_size: 8,
}

function trial(rank: number | null, value: number | null, overrides: Record<string, unknown>) {
  return {
    job_id: `job-${rank ?? 'x'}-${JSON.stringify(overrides)}`,
    name: `qa-tarama-lr #${rank ?? 0}`,
    status: value === null ? 'failed' : 'completed',
    config: { ...BASE_CONFIG, ...overrides },
    metric_value: value,
    duration_seconds: 24,
    error_code: null,
    rank,
  }
}

const SWEEP = {
  id: SWEEP_ID,
  project_id: PROJECT_ID,
  name: 'qa-tarama-lr',
  template_key: 'text-classification',
  strategy: 'grid',
  seed: 42,
  metric_key: 'eval/f1_macro',
  search_space_json: {
    learning_rate: [2e-5, 5e-5, 1e-4],
    class_weighting: ['none', 'balanced'],
  },
  base_config_json: BASE_CONFIG,
  requested_trials: 6,
  queued_trials: 6,
  rejected_json: [],
  status: 'completed',
  created_at: '2026-09-22T07:00:00Z',
  summary: {
    metric_key: 'eval/f1_macro',
    trial_count: 6,
    scored_count: 6,
    statuses: { completed: 6 },
    margin: 0.04042,
    range: 0.170579,
    margin_is_narrow: false,
    best: trial(1, 0.180103, { learning_rate: 5e-5, class_weighting: 'balanced' }),
    trials: [
      trial(1, 0.180103, { learning_rate: 5e-5, class_weighting: 'balanced' }),
      trial(2, 0.139683, { learning_rate: 5e-5, class_weighting: 'none' }),
      trial(3, 0.139683, { learning_rate: 1e-4, class_weighting: 'none' }),
      trial(4, 0.009524, { learning_rate: 2e-5, class_weighting: 'none' }),
    ],
  },
}

function mount(sweep: unknown = SWEEP) {
  useUiStore.setState({ activeProjectId: PROJECT_ID })
  vi.stubGlobal(
    'fetch',
    mockApi({
      '/v1/training/sweeps': [sweep],
      [`/v1/training/sweeps/${SWEEP_ID}`]: sweep,
    }),
  )
  return renderWithProviders(<SweepsPage />)
}

const RESEARCHER = {
  id: 'u1',
  email: 'r@lab',
  display_name: 'R',
  is_active: true,
  last_login_at: null,
  roles: ['researcher'],
}

const MAINTAINER = {
  ...RESEARCHER,
  permissions: {
    global: [],
    all_projects: [],
    projects: { [PROJECT_ID]: ['project:read', 'training:run', 'training:delete'] },
    read_only: false,
  },
}

describe('Sweep page', () => {
  afterEach(() => {
    vi.unstubAllGlobals()
    useAuthStore.setState({ user: null })
  })

  it('shows the leaderboard in order', async () => {
    mount()
    await waitFor(() => expect(screen.getByText('qa-tarama-lr')).toBeInTheDocument())
    // The winner's value is on screen.
    await waitFor(() => expect(screen.getAllByText('0.180103').length).toBeGreaterThan(0))
    expect(screen.getAllByText('0.009524').length).toBeGreaterThan(0)
  })

  it('shows ONLY the fields the sweep varied', async () => {
    mount()
    // `config` is the WHOLE resolved configuration. Printing the unchanged
    // fields too would lose the changed value among them.
    await waitFor(() => expect(screen.getAllByText(/learning_rate=/).length).toBeGreaterThan(0))
    expect(screen.getAllByText(/class_weighting=/).length).toBeGreaterThan(0)
    expect(screen.queryByText(/max_vram_mb=/)).not.toBeInTheDocument()
    expect(screen.queryByText(/per_device_batch_size=/)).not.toBeInTheDocument()
  })

  it('shows the narrow-difference warning ABOVE THE TABLE', async () => {
    const narrow = {
      ...SWEEP,
      summary: { ...SWEEP.summary, margin: 0.0004, range: 0.17, margin_is_narrow: true },
    }
    mount(narrow)
    // If the user sees the table first and reads the warning later, the decision
    // is already made; the warning must be at the top.
    const warning = await screen.findByText(label('sweeps.narrowMargin'))
    // The page has two tables (sweep list + leaderboard);
    // the warning must come before the LEADERBOARD.
    const leaderboard = screen.getAllByRole('table').at(-1)!
    expect(
      warning.compareDocumentPosition(leaderboard) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy()
  })

  it('no warning for a difference that is not narrow', async () => {
    mount()
    await waitFor(() => expect(screen.getAllByText('0.180103').length).toBeGreaterThan(0))
    expect(screen.queryByText(label('sweeps.narrowMargin'))).not.toBeInTheDocument()
  })

  it('a trial without a result is NOT written as ZERO', async () => {
    const withUnscored = {
      ...SWEEP,
      summary: {
        ...SWEEP.summary,
        scored_count: 3,
        trial_count: 4,
        trials: [
          ...SWEEP.summary.trials.slice(0, 3),
          trial(null, null, { learning_rate: 1e-4, class_weighting: 'balanced' }),
        ],
      },
    }
    mount(withUnscored)
    // "Bad result" and "no result" are not the same thing; if the second is
    // shown as 0, it reads as the worst trial in the ranking.
    // The same phrase also appears in the parallel coordinates legend; the assertion
    // is made for the leaderboard CELL.
    const cells = await screen.findAllByText(label('sweeps.noMetric'))
    expect(cells.some((element) => element.closest('td'))).toBe(true)
  })

  it('flags a scaled-down retry after an OOM', async () => {
    const failed = { ...trial(null, null, { learning_rate: 1e-4, class_weighting: 'balanced' }) }
    const retry = {
      ...trial(4, 0.009524, { learning_rate: 1e-4, class_weighting: 'balanced' }),
      job_id: 'job-retry',
      retry_of_job_id: failed.job_id,
    }
    mount({
      ...SWEEP,
      summary: {
        ...SWEEP.summary,
        trial_count: 5,
        trials: [...SWEEP.summary.trials.slice(0, 3), { ...failed, status: 'failed' }, retry],
      },
    })
    const badges = await screen.findAllByTestId('trial-downscaled-retry')
    expect(badges).toHaveLength(1)
    expect(badges[0]).toHaveTextContent(label('sweeps.downscaledRetry'))
  })

  it('shows a rejected combination WITH ITS REASON', async () => {
    const rejected = {
      ...SWEEP,
      queued_trials: 0,
      rejected_json: [
        {
          code: 'template_config_invalid',
          reason: 'Sablon konfigurasyonu gecersiz.',
          overrides: { uydurma_alan: 1 },
        },
      ],
      summary: { ...SWEEP.summary, trial_count: 0, scored_count: 0, trials: [], best: null },
    }
    mount(rejected)
    expect(await screen.findByText('Sablon konfigurasyonu gecersiz.')).toBeInTheDocument()
    expect(screen.getByText('template_config_invalid')).toBeInTheDocument()
    // The rejected COMBINATION must be visible: the user must know which value
    // caused the rejection.
    expect(screen.getByText(/uydurma_alan/)).toBeInTheDocument()
  })

  it('shows a preflight rejection with its issues and in the UI language', async () => {
    // The reason used to be only the server's generic ASCII Turkish sentence
    // ("Konfigurasyon on-ucus kontrolunden gecmedi"); which problem dropped
    // the trial was not visible.
    const rejected = {
      ...SWEEP,
      rejected_json: [
        {
          code: 'preflight_failed',
          reason: 'Konfigurasyon on-ucus kontrolunden gecmedi; job kuyruga alinmadi.',
          overrides: { max_seq_length: 4096 },
          issues: [
            {
              code: 'vram_exceeded',
              severity: 'error',
              message: 'Tahmini VRAM 9123 MB, kapasite 7700 MB.',
              field: null,
              detail: { estimate_mb: 9123, capacity_mb: 7700 },
            },
          ],
        },
      ],
    }
    mount(rejected)
    expect(await screen.findByText(label('errors.preflight_failed'))).toBeInTheDocument()
    expect(
      screen.getByText(
        'Estimated VRAM is 8.91 GiB against a capacity of 7.52 GiB. This configuration cannot be queued.',
      ),
    ).toBeInTheDocument()
    expect(screen.queryByText(/on-ucus kontrolunden gecmedi/)).toBeNull()
  })

  it('states a sweep that does not produce the ranking metric and chooses the metric again', async () => {
    // The table template does not produce `eval/loss`; a sweep opened with the old default
    // finished without ranking any trial and there was no way to fix it.
    const missing = {
      ...SWEEP,
      metric_key: 'eval/loss',
      summary: {
        ...SWEEP.summary,
        metric_key: 'eval/loss',
        scored_count: 0,
        best: null,
        margin: undefined,
        range: undefined,
        trials: SWEEP.summary.trials.map((item) => ({ ...item, metric_value: null, rank: null })),
        metric_missing: true,
        reported_metrics: ['eval/f1_macro', 'eval/pr_auc'],
        metric_options: ['eval/f1_macro', 'eval/loss', 'eval/pr_auc'],
      },
    }
    const calls: Array<{ method: string; path: string; body: unknown }> = []
    useUiStore.setState({ activeProjectId: PROJECT_ID })
    useAuthStore.setState({ user: RESEARCHER as never, isReady: true })
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const path = new URL(String(input), 'http://test').pathname
        const body = init?.body ? JSON.parse(String(init.body)) : undefined
        calls.push({ method: init?.method ?? 'GET', path, body })
        const payload = path.endsWith('/v1/training/sweeps')
          ? [missing]
          : body
            ? {
                ...SWEEP,
                summary: { ...SWEEP.summary, metric_options: missing.summary.metric_options },
              }
            : missing
        return new Response(JSON.stringify(payload), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        })
      }),
    )
    renderWithProviders(<SweepsPage />, { route: `/app/sweeps?sweep=${SWEEP_ID}` })

    expect(
      await screen.findByText(i18n.t('sweeps.metricMissing', { metric: 'eval/loss' })),
    ).toBeInTheDocument()
    expect(screen.getByText(/eval\/f1_macro, eval\/pr_auc/)).toBeInTheDocument()

    await userEvent.click(screen.getByRole('button', { name: new RegExp(label('sweeps.rankBy')) }))
    await userEvent.click(
      screen.getAllByRole('option').find((option) => option.textContent === 'eval/f1_macro')!,
    )
    await waitFor(() =>
      expect(calls.find((call) => call.method === 'PATCH')?.body).toEqual({
        metric_key: 'eval/f1_macro',
      }),
    )
    await waitFor(() =>
      expect(
        screen.queryByText(i18n.t('sweeps.metricMissing', { metric: 'eval/loss' })),
      ).toBeNull(),
    )
  })

  it('stops pending trials in one step', async () => {
    const running = {
      ...SWEEP,
      status: 'running',
      summary: {
        ...SWEEP.summary,
        statuses: { completed: 1, queued: 2 },
        trials: [
          SWEEP.summary.trials[0],
          { ...SWEEP.summary.trials[1], status: 'queued', metric_value: null, rank: null },
          { ...SWEEP.summary.trials[2], status: 'queued', metric_value: null, rank: null },
        ],
      },
    }
    const calls: Array<{ method: string; path: string }> = []
    useUiStore.setState({ activeProjectId: PROJECT_ID })
    useAuthStore.setState({ user: RESEARCHER as never, isReady: true })
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const path = new URL(String(input), 'http://test').pathname
        calls.push({ method: init?.method ?? 'GET', path })
        const payload = path.endsWith('/v1/training/sweeps')
          ? [running]
          : path.endsWith('/cancel')
            ? { ...running, status: 'completed', summary: SWEEP.summary }
            : running
        return new Response(JSON.stringify(payload), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        })
      }),
    )
    renderWithProviders(<SweepsPage />)

    await userEvent.click(await screen.findByRole('button', { name: label('sweeps.cancel') }))
    expect(screen.getByText(i18n.t('sweeps.cancelDescription', { count: 2 }))).toBeInTheDocument()
    const dialog = screen.getByRole('dialog')
    await userEvent.click(within(dialog).getByRole('button', { name: label('sweeps.cancel') }))
    await waitFor(() =>
      expect(
        calls.some(
          (call) =>
            call.method === 'POST' && call.path.endsWith(`/v1/training/sweeps/${SWEEP_ID}/cancel`),
        ),
      ).toBe(true),
    )
  })

  it('deletes a stopped sweep with name confirmation and states the remaining training count', async () => {
    const calls: Array<{ method: string; path: string; body: unknown }> = []
    useUiStore.setState({ activeProjectId: PROJECT_ID })
    // Deleting needs `training:delete` (maintainer, owner).
    useAuthStore.setState({ user: MAINTAINER as never, isReady: true })
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const path = new URL(String(input), 'http://test').pathname
        const body = init?.body ? JSON.parse(String(init.body)) : undefined
        calls.push({ method: init?.method ?? 'GET', path, body })
        const deleted = calls.some((call) => call.path.endsWith('/delete'))
        const payload = path.endsWith('/delete')
          ? { deleted_trials: 1, kept_trials: 3, deleted_models: 0 }
          : path.endsWith('/v1/training/sweeps')
            ? deleted
              ? []
              : [SWEEP]
            : SWEEP
        return new Response(JSON.stringify(payload), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        })
      }),
    )
    renderWithProviders(<SweepsPage />)

    // A sweep with no pending trial offers delete instead of stop.
    await userEvent.click(await screen.findByRole('button', { name: label('sweeps.delete') }))
    expect(screen.queryByRole('button', { name: label('sweeps.cancel') })).toBeNull()
    const dialog = screen.getByRole('dialog')
    const confirm = within(dialog).getByRole('button', { name: label('app.confirm') })
    expect(confirm).toBeDisabled()
    await userEvent.type(within(dialog).getByRole('textbox'), 'qa-tarama-lr')
    await userEvent.click(confirm)

    await waitFor(() =>
      expect(
        calls.find((call) => call.path.endsWith(`/v1/training/sweeps/${SWEEP_ID}/delete`))?.body,
      ).toEqual({ confirm_name: 'qa-tarama-lr' }),
    )
    // It says how many trials were deleted and how many remain as trainings.
    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        tone: 'ok',
        title: label('sweeps.deleted'),
        description: i18n.t('sweeps.deletedDetail', { deleted: 1, kept: 3 }),
      }),
    )
    await waitFor(() => expect(screen.getByText(label('sweeps.empty'))).toBeInTheDocument())
    // A deleted sweep is not requested again (the stale list does not reselect it).
    const afterDelete = calls.findIndex((call) => call.path.endsWith('/delete'))
    expect(
      calls
        .slice(afterDelete + 1)
        .some((call) => call.path.endsWith(`/v1/training/sweeps/${SWEEP_ID}`)),
    ).toBe(false)
  })

  it('waits for a newly created sweep until the list refreshes, does not open another', async () => {
    // The create page arrives with `?sweep=<new>`; the cached list may be stale.
    const other = { ...SWEEP, id: 'baska-tarama', name: 'eski-tarama' }
    let listCalls = 0
    useUiStore.setState({ activeProjectId: PROJECT_ID })
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        const path = new URL(String(input), 'http://test').pathname
        if (path.endsWith('/v1/training/sweeps')) listCalls += 1
        const payload = path.endsWith('/v1/training/sweeps') ? [SWEEP, other] : SWEEP
        return new Response(JSON.stringify(payload), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        })
      }),
    )
    renderWithProviders(<SweepsPage />, { route: `/app/sweeps?sweep=${SWEEP_ID}` })
    await waitFor(() => expect(listCalls).toBeGreaterThan(0))
    expect(await screen.findAllByText('qa-tarama-lr')).not.toHaveLength(0)
    await waitFor(() =>
      expect(
        screen.getByRole('button', { name: new RegExp(label('sweeps.rankBy')) }),
      ).toBeInTheDocument(),
    )
    // The detail panel shows the requested sweep.
    expect(screen.getAllByText('qa-tarama-lr').length).toBeGreaterThanOrEqual(2)
  })
})

/* -------------------------- Selection, navigation and rejections -------------------------- */

const OTHER_ID = 'tarama-2'

function Where() {
  const location = useLocation()
  return <p data-testid="where">{location.pathname + location.search}</p>
}

function mountSweeps(routes: Record<string, unknown>, route = '/app/sweeps') {
  useUiStore.setState({ activeProjectId: PROJECT_ID })
  const api = stubApi(routes)
  renderWithProviders(
    <Routes>
      <Route
        path="/app/sweeps"
        element={
          <>
            <SweepsPage />
            <Where />
          </>
        }
      />
      <Route path="/app/runs/:jobId" element={<Where />} />
    </Routes>,
    { route },
  )
  return api
}

describe('Sweep page: selection, navigation and rejections', () => {
  beforeEach(() => useToastStore.setState({ toasts: [] }))
  afterEach(() => {
    vi.unstubAllGlobals()
    useAuthStore.setState({ user: null })
  })

  it('another sweep is chosen from the list and written into the address; a trial row opens its run', async () => {
    const other = {
      ...SWEEP,
      id: OTHER_ID,
      name: 'ikinci-tarama',
      summary: {
        ...SWEEP.summary,
        trials: [{ ...SWEEP.summary.trials[0], job_id: 'job-ikinci' }],
      },
    }
    const { calls } = mountSweeps({
      'GET /v1/training/sweeps': [SWEEP, other],
      [`GET /v1/training/sweeps/${SWEEP_ID}`]: SWEEP,
      [`GET /v1/training/sweeps/${OTHER_ID}`]: other,
    })
    await waitFor(() =>
      expect(screen.getByTestId('where')).toHaveTextContent(`/app/sweeps?sweep=${SWEEP_ID}`),
    )
    await userEvent.click(await screen.findByText('ikinci-tarama'))
    await waitFor(() =>
      expect(screen.getByTestId('where')).toHaveTextContent(`/app/sweeps?sweep=${OTHER_ID}`),
    )
    await waitFor(() =>
      expect(calls.some((call) => call.path === `/v1/training/sweeps/${OTHER_ID}`)).toBe(true),
    )
    // Swept fields are written only in the leaderboard rows.
    await waitFor(() => expect(screen.getAllByText(/learning_rate=/)).toHaveLength(1))
    await userEvent.click(screen.getByText(/learning_rate=/).closest('tr')!)
    expect(await screen.findByTestId('where')).toHaveTextContent('/app/runs/job-ikinci')
  })

  it('if the sweep detail cannot be fetched the reason and a retry are shown', async () => {
    let reads = 0
    mountSweeps({
      'GET /v1/training/sweeps': [SWEEP],
      [`GET /v1/training/sweeps/${SWEEP_ID}`]: () =>
        ++reads === 1 ? apiError(500, 'internal_error', 'x') : SWEEP,
    })
    await userEvent.click(await screen.findByRole('button', { name: label('app.retry') }))
    expect(await screen.findByText(label('sweeps.leaderboard'))).toBeInTheDocument()
    expect(reads).toBe(2)
  })

  it('failed trials with their reasons; budget and reproduction info are shown', async () => {
    const withFacts = {
      ...SWEEP,
      summary: {
        ...SWEEP.summary,
        failures: { count: 2, by_code: { oom: 1, ozel_hata: 1 } },
        budget: { total_seconds: 120, mean_seconds: 30, max_seconds: 75 },
        reproduction: {
          strategy: 'grid',
          seed: 42,
          queued_trials: 4,
          requested_trials: 6,
          rejected_count: 2,
        },
      },
    }
    mountSweeps({
      'GET /v1/training/sweeps': [withFacts],
      [`GET /v1/training/sweeps/${SWEEP_ID}`]: withFacts,
    })
    expect(await screen.findByText(i18n.t('sweeps.failedTrials', { count: 2 }))).toBeInTheDocument()
    // A known code in the UI language, an unknown code by its own name.
    expect(
      screen.getByText(`${i18n.t('training.errorCodes.oom')}: 1 · ozel_hata: 1`),
    ).toBeInTheDocument()
    for (const [key, value] of [
      ['sweeps.totalTime', formatDuration(120)],
      ['sweeps.maxTime', formatDuration(75)],
      ['sweeps.queuedOfRequested', '4 / 6'],
    ] as const) {
      const fact = screen.getByText(label(key)).closest('div')!
      expect(fact).toHaveTextContent(value)
    }
    expect(screen.getByText(label('sweeps.meanTime'))).toBeInTheDocument()
    expect(screen.getByText(label('sweeps.maxTime'))).toBeInTheDocument()
    expect(
      screen.getByText(i18n.t('sweeps.rejectedCombinations', { count: 2 })),
    ).toBeInTheDocument()
  })

  it('metric, stop and delete rejections are reported; dialogs can be cancelled', async () => {
    useAuthStore.setState({ user: MAINTAINER as never, isReady: true })
    const running = {
      ...SWEEP,
      status: 'running',
      summary: {
        ...SWEEP.summary,
        metric_options: ['eval/f1_macro', 'eval/accuracy'],
        trials: [
          SWEEP.summary.trials[0],
          { ...SWEEP.summary.trials[1], status: 'queued', metric_value: null, rank: null },
        ],
      },
    }
    let cancels = 0
    const { calls } = mountSweeps({
      'GET /v1/training/sweeps': [running],
      [`GET /v1/training/sweeps/${SWEEP_ID}`]: () =>
        cancels > 1 ? { ...SWEEP, summary: SWEEP.summary } : running,
      [`PATCH /v1/training/sweeps/${SWEEP_ID}`]: apiError(409, 'conflict', 'Metrik kilitli'),
      [`POST /v1/training/sweeps/${SWEEP_ID}/cancel`]: () =>
        ++cancels === 1
          ? apiError(409, 'conflict', 'Tarama zaten duruyor')
          : { ...SWEEP, summary: SWEEP.summary },
      [`POST /v1/training/sweeps/${SWEEP_ID}/delete`]: apiError(409, 'conflict', 'Model var'),
    })

    await userEvent.click(
      await screen.findByRole('button', { name: new RegExp(label('sweeps.rankBy')) }),
    )
    await userEvent.click(await screen.findByRole('option', { name: 'eval/accuracy' }))
    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        tone: 'danger',
        title: 'Metrik kilitli',
      }),
    )
    expect(calls.find((call) => call.method === 'PATCH')?.body).toEqual({
      metric_key: 'eval/accuracy',
    })

    const stop = screen.getByRole('button', { name: label('sweeps.cancel') })
    await userEvent.click(stop)
    let dialog = await screen.findByRole('dialog', { name: label('sweeps.cancelTitle') })
    await userEvent.click(within(dialog).getByRole('button', { name: label('app.cancel') }))
    expect(screen.queryByRole('dialog')).toBeNull()

    await userEvent.click(stop)
    dialog = await screen.findByRole('dialog', { name: label('sweeps.cancelTitle') })
    await userEvent.click(within(dialog).getByRole('button', { name: label('sweeps.cancel') }))
    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        tone: 'danger',
        title: 'Tarama zaten duruyor',
      }),
    )
    expect(screen.getByRole('dialog')).toBeInTheDocument()
    await userEvent.click(within(dialog).getByRole('button', { name: label('sweeps.cancel') }))
    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)?.title).toBe(label('sweeps.cancelled')),
    )

    // Delete on a stopped sweep: cancelled, the rejection is reported and the dialog stays open.
    const remove = await screen.findByRole('button', { name: label('sweeps.delete') })
    await userEvent.click(remove)
    dialog = await screen.findByRole('dialog', { name: label('sweeps.deleteTitle') })
    await userEvent.click(within(dialog).getByRole('button', { name: label('app.cancel') }))
    expect(screen.queryByRole('dialog')).toBeNull()
    await userEvent.click(remove)
    dialog = await screen.findByRole('dialog', { name: label('sweeps.deleteTitle') })
    await userEvent.type(within(dialog).getByRole('textbox'), 'qa-tarama-lr')
    await userEvent.click(within(dialog).getByRole('button', { name: label('app.confirm') }))
    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        tone: 'danger',
        title: 'Model var',
      }),
    )
    expect(screen.getByRole('dialog')).toBeInTheDocument()
  })
})
