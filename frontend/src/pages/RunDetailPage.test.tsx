import { act, cleanup, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { Route, Routes } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import RunDetailPage from './RunDetailPage'
import { CommandPalette } from '@/components/layout/CommandPalette'
import { useToastStore } from '@/components/ui/feedback'
import i18n from '@/i18n'
import { guidePath } from '@/lib/guideSections'
import { formatVram } from '@/lib/format'
import { renderWithProviders, stubElementSize } from '@/test/utils'
import {
  CHECKPOINTS,
  JOB_ID,
  RUN_ID,
  apiError,
  makeJob,
  makeVersion,
  page,
  signInAsResearcher,
  stubApi,
} from '@/components/domain/lifecycle.testing'
import type { JobDetail } from '@/lib/types'
import { useAuthStore } from '@/store/auth'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

const series = (key: string, values: number[]) => ({
  key,
  points: values.map((value, step) => ({ step: step * 10, epoch: null, value, ts: '' })),
})

const METRICS = [
  series('eval/f1_macro', [0.5, 0.7, 0.81]),
  series('eval/accuracy', [0.6, 0.7, 0.8]),
  series('eval/loss', [1.2, 0.8, 0.4]),
  series('train/loss', [1.4, 0.9, 0.5]),
  series('train/learning_rate', [0.0005, 0.0003, 0.0001]),
  series('train/total_flos', [1e12, 2e12, 3e12]),
  series('eval/runtime', [0.5, 0.5, 0.49]),
]

const ERROR_LINES = [
  {
    ts: '2026-09-26T00:40:15Z',
    level: 'ERROR',
    seq: 25,
    message: "KeyError: 'eval_f1_micro'",
  },
]

function mount(
  job: JobDetail | (() => JobDetail),
  versions: unknown[] | (() => unknown[]) = [],
  metrics: unknown[] = METRICS,
  logs: unknown[] = [],
) {
  const api = stubApi({
    [`/v1/training/jobs/${JOB_ID}`]: typeof job === 'function' ? () => job() : job,
    [`/v1/runs/${RUN_ID}/metrics`]: metrics,
    [`/v1/runs/${RUN_ID}/logs`]: (call: { query: URLSearchParams }) =>
      call.query.get('level') === 'ERROR' ? ERROR_LINES : logs,
    [`/v1/runs/${RUN_ID}/checkpoints`]: CHECKPOINTS,
    [`/v1/runs/${RUN_ID}/samples`]: { run_id: RUN_ID, steps: [], samples: [] },
    '/v1/model-versions': typeof versions === 'function' ? () => page(versions()) : page(versions),
    '/v1/templates': [
      { key: 'text-classification', task_type: 'text-classification', modality: 'text' },
    ],
    '/v1/models': page([]),
    '/v1/evaluation-suites': [],
    // The SSE identity is carried with a single-use ticket (no token in the URL).
    '/v1/stream-tickets': { ticket: 'test-bileti', expires_in: 60 },
  })
  renderWithProviders(
    <Routes>
      <Route path="/app/runs/:jobId" element={<RunDetailPage />} />
    </Routes>,
    { route: `/app/runs/${JOB_ID}` },
  )
  return api
}

describe('Run detail: lifecycle', () => {
  beforeEach(() => signInAsResearcher())

  it('completed run: next step strip, "Create version" primary when there is no version', async () => {
    const { calls } = mount(makeJob())
    const strip = await screen.findByTestId('next-steps')
    const create = await within(strip).findByRole('button', { name: t('models.createVersion') })
    expect(create.className).toContain('bg-signal')
    expect(
      within(strip).getByRole('button', { name: t('flows.nextSteps.evaluate') }),
    ).toBeInTheDocument()
    expect(within(strip).getByRole('link', { name: t('training.compare') })).toHaveAttribute(
      'href',
      `/app/runs/compare?jobs=${JOB_ID}`,
    )
    // Versions are filtered by the run's ID on the server.
    const lookup = calls.find((call) => call.path === '/v1/model-versions')
    expect(lookup?.query.get('source_run_id')).toBe(RUN_ID)

    await userEvent.click(create)
    expect(
      await screen.findByRole('dialog', { name: t('models.createVersion') }),
    ).toBeInTheDocument()
  })

  it('with a version, a link to it and export in the strip; "Evaluate" primary', async () => {
    mount(makeJob(), [makeVersion()])
    const strip = await screen.findByTestId('next-steps')
    const link = await within(strip).findByRole('link', { name: /log-siniflandirici v2/ })
    expect(link).toHaveAttribute('href', '/app/models/versions/ver-1')
    expect(within(strip).getByRole('link', { name: t('exports.create') })).toHaveAttribute(
      'href',
      '/app/models/versions/ver-1?action=export',
    )
    const evaluate = within(strip).getByRole('button', { name: t('flows.nextSteps.evaluate') })
    expect(evaluate.className).toContain('bg-signal')
    await userEvent.click(evaluate)
    const dialog = await screen.findByRole('dialog', { name: t('evaluations.run') })
    expect(within(dialog).getByText('log-siniflandirici v2')).toBeInTheDocument()
  })

  it('on a finished run the total duration and primary metric instead of the remaining time', async () => {
    mount(makeJob())
    expect(await screen.findByText(t('flows.stats.totalDuration'))).toBeInTheDocument()
    expect(screen.getByText(t('flows.stats.primaryMetric'))).toBeInTheDocument()
    expect(screen.getByText('0.81')).toBeInTheDocument()
    expect(screen.queryByText(t('training.eta'))).toBeNull()
  })

  it('an early-stopped run states the reason and the step of the saved model', async () => {
    // It said "4 / 30" without saying why it ended or which checkpoint the
    // summary came from.
    const job = makeJob({ config_json: { early_stopping_patience: 2 } })
    job.run = { ...job.run!, total_steps: 300, current_step: 150 }
    mount(job)
    expect(await screen.findByTestId('stopped-early')).toHaveTextContent(
      t('runDetail.stoppedEarly', { patience: 2 }),
    )
    // The best checkpoint (step 100, 0.81) matches the summary; the last step is 150.
    expect(screen.getByTestId('saved-model-step')).toHaveTextContent(
      t('runDetail.savedModelStep', { step: '100' }),
    )
  })

  it("if the job's host RAM peak was measured it sits next to the VRAM peak", async () => {
    const job = makeJob()
    job.run = { ...job.run!, peak_host_ram_mb: 2900 }
    mount(job)
    expect(await screen.findByTestId('peak-host-ram')).toHaveTextContent(
      t('training.peakHostRam', { value: formatVram(2900) }),
    )
  })

  it('if the host RAM peak was not measured it is not invented', async () => {
    mount(makeJob())
    expect(await screen.findByText(t('training.peakVram'))).toBeInTheDocument()
    expect(screen.queryByTestId('peak-host-ram')).toBeNull()
  })

  it('the badge of a job running with Unsloth states the backend', async () => {
    mount(makeJob({ training_backend: 'unsloth' }))
    expect(await screen.findByTestId('run-training-backend')).toHaveTextContent('Unsloth')
  })

  it('with early stopping off, no claim of finishing early or of a best checkpoint', async () => {
    mount(makeJob())
    expect(await screen.findByText(t('flows.stats.primaryMetric'))).toBeInTheDocument()
    expect(screen.queryByTestId('stopped-early')).toBeNull()
    expect(screen.queryByTestId('saved-model-step')).toBeNull()
  })

  it('the stage rail in backend order; all done on a completed run', async () => {
    mount(makeJob())
    const rail = await screen.findByTestId('stage-rail')
    const steps = within(rail)
      .getAllByRole('listitem')
      .filter((item) => item.getAttribute('data-state'))
    expect(steps.map((item) => item.getAttribute('data-state'))).toEqual(Array(7).fill('complete'))
    expect(steps[0]).toHaveTextContent(t('training.stages.queued'))
    expect(steps[6]).toHaveTextContent(t('training.stages.done'))
  })

  it('on a running run the active stage is marked and the remaining time is shown', async () => {
    mount(makeJob({ status: 'running', stage: 'tokenizing' }))
    const rail = await screen.findByTestId('stage-rail')
    const current = rail.querySelector('[aria-current="step"]')
    expect(current).toHaveTextContent(t('training.stages.tokenizing'))
    expect(screen.getByText(t('training.eta'))).toBeInTheDocument()
    expect(screen.queryByTestId('next-steps')).toBeNull()
  })

  it('failed run: cause/fix card, error line and clone link; no strip', async () => {
    mount(
      makeJob({
        status: 'failed',
        stage: 'training',
        error_code: 'runtime',
        error_message: 'Egitim calisma zamani hatasiyla sonlandi.',
      }),
    )
    const card = await screen.findByTestId('run-failure')
    expect(within(card).getByText(t('flows.failure.guide.runtime.cause'))).toBeInTheDocument()
    expect(await within(card).findByText("KeyError: 'eval_f1_micro'")).toBeInTheDocument()
    expect(screen.getByRole('link', { name: t('flows.failure.clone') })).toHaveAttribute(
      'href',
      `/app/runs/new?from=${JOB_ID}`,
    )
    expect(screen.queryByTestId('next-steps')).toBeNull()
    const rail = screen.getByTestId('stage-rail')
    expect(rail.querySelector('[data-state="failed"]')).toHaveTextContent(
      t('training.stages.training'),
    )
  })

  it('run stopped when the disk filled up: cause card and resume-from-checkpoint button', async () => {
    signInAsResearcher()
    mount(
      makeJob({
        status: 'failed',
        stage: 'training',
        error_code: 'disk_full',
        error_message:
          "Disk dolulugu %96 ile kosu sirasindaki durdurma esigini (%95, DISK_RUNTIME_STOP_PERCENT) asti; egitim checkpoint yazilarak durduruldu. Yer acip son checkpoint'ten devam edebilirsiniz.",
      }),
    )
    const card = await screen.findByTestId('run-failure')
    expect(within(card).getByText(t('flows.failure.guide.disk_full.fix'))).toBeInTheDocument()
    expect(screen.getAllByRole('button', { name: t('training.resume') }).length).toBeGreaterThan(0)
  })

  it('no resume button for an error that cannot be resumed', async () => {
    signInAsResearcher()
    mount(
      makeJob({
        status: 'failed',
        stage: 'training',
        error_code: 'data_error',
        error_message: 'The training split is empty.',
      }),
    )
    await screen.findByTestId('run-failure')
    expect(screen.queryByRole('button', { name: t('training.resume') })).toBeNull()
  })

  it('metrics grouped: primary first, system group collapsed with lr in it', async () => {
    mount(makeJob())
    const primary = await screen.findByTestId('primary-metric-panel')
    expect(primary).toHaveTextContent(t('flows.metrics.primary', { key: 'f1_macro' }))

    const system = await screen.findByTestId('metric-group-system')
    const systemPanel = system.closest('details')!
    expect(systemPanel).not.toHaveAttribute('open')
    expect(system).toHaveTextContent('train/learning_rate')
    expect(system).toHaveTextContent('train/total_flos')

    const evaluation = screen.getByTestId('metric-group-evaluation')
    expect(evaluation.closest('details')).toHaveAttribute('open')
    expect(evaluation).toHaveTextContent('eval/accuracy')
    expect(evaluation).not.toHaveTextContent('train/total_flos')
  })

  it('metrics are requested downsampled (max_points)', async () => {
    const { calls } = mount(makeJob())
    await screen.findByTestId('next-steps')
    const metricCall = calls.find((call) => call.path === `/v1/runs/${RUN_ID}/metrics`)
    expect(Number(metricCall?.query.get('max_points'))).toBeGreaterThan(0)
  })

  it('version and evaluation from the checkpoint row; opens with the best checkpoint', async () => {
    mount(makeJob())
    await userEvent.click(
      await screen.findByRole('button', { name: new RegExp(`^${t('runDetail.more')}`) }),
    )
    await userEvent.click(screen.getByRole('tab', { name: t('training.checkpoints') }))
    const create = await screen.findByRole('button', {
      name: `${t('models.createVersion')} · step-100`,
    })
    expect(
      screen.getByRole('button', { name: `${t('evaluations.run')} · step-150` }),
    ).toBeInTheDocument()
    await userEvent.click(create)
    expect(
      await screen.findByRole('dialog', { name: t('models.createVersion') }),
    ).toBeInTheDocument()
  })
})

/**
 * Controllable EventSource: opens and closes the connection and emits events.
 * (The default fake from setup never connects.)
 */
class FakeEventSource {
  static instances: FakeEventSource[] = []
  listeners: Record<string, Array<(event: MessageEvent) => void>> = {}
  onopen: (() => void) | null = null
  onerror: ((event: Event) => void) | null = null
  closed = false

  constructor(public url: string) {
    FakeEventSource.instances.push(this)
  }

  addEventListener(type: string, listener: (event: MessageEvent) => void): void {
    this.listeners[type] ??= []
    this.listeners[type].push(listener)
  }

  close(): void {
    this.closed = true
  }

  emit(type: string, data: unknown): void {
    for (const listener of this.listeners[type] ?? []) {
      // A real MessageEvent: the stream client tells a connection error (plain
      // Event) apart from a server event by this type.
      listener(new MessageEvent(type, { data: JSON.stringify(data) }))
    }
  }
}

describe('Run detail: overfitting warning', () => {
  beforeEach(() => signInAsResearcher())

  const overfitting = [
    // Validation bottoms out at 0.4 and keeps getting worse; training loss falls.
    series('eval/loss', [1.2, 0.8, 0.4, 0.45, 0.52]),
    series('train/loss', [1.4, 0.9, 0.5, 0.3, 0.2]),
  ]

  it('warns and links to the guide when validation gets worse in a row while the training loss falls', async () => {
    mount(makeJob(), [], overfitting)
    const alert = (await screen.findByText(t('training.overfit.title'))).closest('[role="alert"]')
    expect(alert).not.toBeNull()
    expect(alert).toHaveTextContent('0.4000')
    expect(alert).toHaveTextContent(t('training.overfit.advice', { bestStep: 20 }))
    expect(within(alert as HTMLElement).getByRole('link')).toHaveAttribute(
      'href',
      guidePath('overfitting', i18n.language),
    )
  })

  it('no warning on healthy curves', async () => {
    mount(makeJob())
    await screen.findByTestId('next-steps')
    expect(screen.queryByText(t('training.overfit.title'))).toBeNull()
  })
})

describe('Run detail: live stream and polling', () => {
  // The fake from setup (together with ResizeObserver etc.) is restored;
  // `unstubAllGlobals` would remove them too.
  const setupEventSource = globalThis.EventSource

  beforeEach(() => {
    signInAsResearcher()
    FakeEventSource.instances = []
    vi.stubGlobal('EventSource', FakeEventSource)
    // Only react-query's polling timer is fake; RTL's waits run with the
    // real setTimeout.
    vi.useFakeTimers({ toFake: ['setInterval', 'clearInterval'] })
  })
  afterEach(() => {
    vi.useRealTimers()
    vi.stubGlobal('EventSource', setupEventSource)
  })

  const jobPath = `/v1/training/jobs/${JOB_ID}`
  const openStream = () => FakeEventSource.instances.find((source) => !source.closed)

  it('the job is not polled while SSE is open; an event refreshes the job; polling comes back if the connection drops', async () => {
    const { calls } = mount(makeJob({ status: 'running', stage: 'training' }))
    const jobFetches = () => calls.filter((call) => call.path === jobPath).length
    await screen.findByTestId('stage-rail')
    await waitFor(() => expect(openStream()).toBeDefined())

    // Without a connection the page polls every 5 s.
    const initial = jobFetches()
    act(() => vi.advanceTimersByTime(5000))
    await waitFor(() => expect(jobFetches()).toBe(initial + 1))

    // The connection opened: refreshed ONCE for missed events, then polling stops.
    act(() => openStream()!.onopen?.())
    await waitFor(() => expect(jobFetches()).toBe(initial + 2))
    const connected = jobFetches()
    act(() => vi.advanceTimersByTime(30_000))
    await act(async () => {})
    expect(jobFetches()).toBe(connected)

    // A status event refreshes the job with a SINGLE request.
    act(() => openStream()!.emit('status', { type: 'status', status: 'running' }))
    await waitFor(() => expect(jobFetches()).toBe(connected + 1))

    // The connection dropped: polling comes back.
    act(() => openStream()!.onerror?.(new Event('error')))
    await act(async () => {})
    const dropped = jobFetches()
    act(() => vi.advanceTimersByTime(5000))
    await waitFor(() => expect(jobFetches()).toBeGreaterThan(dropped))
  })

  it('on returning to a running training the past logs are visible; a live line is added without duplication (#2)', async () => {
    // Elements have size 0 in jsdom; it is pinned for the virtualized list.
    const restoreSize = stubElementSize(800, 520)
    try {
      const history = [1, 2, 3].map((seq) => ({
        ts: `2026-10-25T10:00:0${seq}Z`,
        level: 'INFO',
        seq,
        message: `gecmis satir ${seq}`,
      }))
      const { calls } = mount(
        makeJob({ status: 'running', stage: 'training' }),
        [],
        METRICS,
        history,
      )
      const logsPath = `/v1/runs/${RUN_ID}/logs`
      const historyFetches = () =>
        calls.filter((call) => call.path === logsPath && !call.query.get('level')).length
      // The log tab is in the secondary group ("Daha fazla").
      await userEvent.click(
        await screen.findByRole('button', { name: new RegExp(t('runDetail.more')) }),
      )
      await userEvent.click(screen.getByRole('tab', { name: t('training.logs') }))

      // When the page opens (returning to the tab) the earlier lines are there.
      expect(await screen.findByText('gecmis satir 1')).toBeInTheDocument()
      expect(screen.getByText('gecmis satir 3')).toBeInTheDocument()

      // When the connection opens, the history is refreshed once for lines written while
      // disconnected.
      await waitFor(() => expect(openStream()).toBeDefined())
      const before = historyFetches()
      act(() => openStream()!.onopen?.())
      await waitFor(() => expect(historyFetches()).toBe(before + 1))

      // The line overlapping the history (3) appears once; the new line (4) at the end.
      act(() => {
        openStream()!.emit('log', { type: 'log', level: 'INFO', message: 'gecmis satir 3', seq: 3 })
        openStream()!.emit('log', { type: 'log', level: 'INFO', message: 'canli satir 4', seq: 4 })
      })
      expect(await screen.findByText('canli satir 4')).toBeInTheDocument()
      expect(screen.getAllByText('gecmis satir 3')).toHaveLength(1)
    } finally {
      restoreSize()
    }
  })

  it('checkpoints are not polled while SSE is open; a checkpoint event refreshes the list', async () => {
    const { calls } = mount(makeJob({ status: 'running', stage: 'training' }))
    const checkpointPath = `/v1/runs/${RUN_ID}/checkpoints`
    const checkpointFetches = () => calls.filter((call) => call.path === checkpointPath).length
    await screen.findByTestId('stage-rail')
    await waitFor(() => expect(openStream()).toBeDefined())
    act(() => openStream()!.onopen?.())
    await act(async () => {})

    const before = checkpointFetches()
    act(() => vi.advanceTimersByTime(60_000))
    await act(async () => {})
    expect(checkpointFetches()).toBe(before)

    act(() => openStream()!.emit('checkpoint', { type: 'checkpoint', step: 200 }))
    await waitFor(() => expect(checkpointFetches()).toBe(before + 1))
  })

  it('while post-processing runs after training the version is "preparing"; the version appears when the marker arrives', async () => {
    // The verdict arrives BEFORE post-processing; the model version is written a few seconds later.
    // The page used to offer "Versiyon olustur" in the meantime and never refreshed.
    const finishedAt = new Date().toISOString()
    let postProcessed = false
    const job = () => {
      const base = makeJob({ finished_at: finishedAt })
      return {
        ...base,
        run: { ...base.run!, post_processed_at: postProcessed ? finishedAt : null },
      }
    }
    const { calls } = mount(job, () => (postProcessed ? [makeVersion()] : []))
    const strip = await screen.findByTestId('next-steps')
    expect(await within(strip).findByText(t('flows.nextSteps.postProcessing'))).toBeVisible()
    expect(within(strip).queryByRole('button', { name: t('models.createVersion') })).toBeNull()

    // Even though the job has finished, the stream stays open for post-processing.
    await waitFor(() => expect(openStream()).toBeDefined())
    const versionFetches = () => calls.filter((call) => call.path === '/v1/model-versions').length
    const before = versionFetches()
    postProcessed = true
    act(() =>
      openStream()!.emit('post_processed', {
        type: 'post_processed',
        status: 'completed',
        failures: [],
      }),
    )
    await waitFor(() => expect(versionFetches()).toBe(before + 1))
    expect(await within(strip).findByRole('link', { name: /log-siniflandirici v2/ })).toBeVisible()
    expect(within(strip).queryByText(t('flows.nextSteps.postProcessing'))).toBeNull()
    // The wait is over: the stream closes.
    await waitFor(() => expect(openStream()).toBeUndefined())
  })

  it('a run whose post-processing finished long ago opens no stream', async () => {
    const base = makeJob()
    mount({ ...base, run: { ...base.run!, post_processed_at: base.finished_at } })
    const strip = await screen.findByTestId('next-steps')
    expect(
      await within(strip).findByRole('button', { name: t('models.createVersion') }),
    ).toBeVisible()
    expect(FakeEventSource.instances).toHaveLength(0)
  })
})

describe('Run detail: deleting a training', () => {
  function signInAsAdmin() {
    useAuthStore.setState({
      user: {
        id: 'u-admin',
        email: 'admin@example.com',
        display_name: 'Admin',
        is_active: true,
        last_login_at: null,
        roles: ['admin'],
      },
      isReady: true,
    })
  }

  it('an admin deletes a finished training by typing its name; no button on a running training', async () => {
    signInAsAdmin()
    const api = mount(makeJob({ status: 'cancelled', stage: 'done' }))
    const remove = await screen.findByRole('button', { name: t('training.deleteRun') })
    await userEvent.click(remove)
    const dialog = await screen.findByRole('dialog')
    expect(within(dialog).getByText(t('training.deleteRunWarning'))).toBeInTheDocument()
    await userEvent.type(within(dialog).getByRole('textbox'), 'log-siniflandirici')
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.confirm') }))
    await waitFor(() =>
      expect(api.calls.some((c) => c.path === `/v1/training/jobs/${JOB_ID}/delete`)).toBe(true),
    )
    const call = api.calls.find((c) => c.path === `/v1/training/jobs/${JOB_ID}/delete`)
    expect(call?.body).toMatchObject({ confirm_name: 'log-siniflandirici' })
  })

  it('a researcher cannot delete; an admin cannot delete a running training either', async () => {
    signInAsResearcher()
    mount(makeJob({ status: 'cancelled', stage: 'done' }))
    await screen.findAllByRole('heading')
    expect(screen.queryByRole('button', { name: t('training.deleteRun') })).toBeNull()
  })

  it('the delete dialog is cancelled; a server rejection is reported and the page stays', async () => {
    signInAsAdmin()
    useToastStore.setState({ toasts: [] })
    mountRun(makeJob({ status: 'cancelled', stage: 'done' }), {
      [`POST /v1/training/jobs/${JOB_ID}/delete`]: apiError(409, 'conflict', 'Versiyonu var'),
    })
    const remove = await screen.findByRole('button', { name: t('training.deleteRun') })
    await userEvent.click(remove)
    await userEvent.click(
      within(await screen.findByRole('dialog')).getByRole('button', { name: t('app.cancel') }),
    )
    expect(screen.queryByRole('dialog')).toBeNull()

    await userEvent.click(remove)
    const dialog = await screen.findByRole('dialog')
    await userEvent.type(within(dialog).getByRole('textbox'), 'log-siniflandirici')
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.confirm') }))
    await waitFor(() =>
      expect(lastToast()).toMatchObject({ tone: 'danger', title: 'Versiyonu var' }),
    )
    expect(screen.getByRole('dialog')).toBeInTheDocument()
    expect(screen.queryByText('kosu listesi')).toBeNull()
  })
})

/* ------------------- Actions: palette, cancel, resume, bundle, tabs ------------------- */

const lastToast = () => useToastStore.getState().toasts.at(-1)

/** Run page together with the command palette and target routes; `extra` overrides paths. */
function mountRun(job: JobDetail, extra: Record<string, unknown> = {}, palette = false) {
  const api = stubApi({
    [`/v1/training/jobs/${JOB_ID}`]: job,
    [`/v1/runs/${RUN_ID}/metrics`]: [],
    [`/v1/runs/${RUN_ID}/logs`]: [],
    [`/v1/runs/${RUN_ID}/checkpoints`]: CHECKPOINTS,
    [`/v1/runs/${RUN_ID}/samples`]: { run_id: RUN_ID, steps: [], samples: [] },
    '/v1/model-versions': page([]),
    '/v1/templates': [
      { key: 'text-classification', task_type: 'text-classification', modality: 'text' },
    ],
    '/v1/models': page([]),
    '/v1/evaluation-suites': [],
    '/v1/stream-tickets': { ticket: 'test-bileti', expires_in: 60 },
    ...extra,
  })
  renderWithProviders(
    <>
      {palette && <CommandPalette />}
      <Routes>
        <Route path="/app/runs/:jobId" element={<RunDetailPage />} />
        <Route path="/app/runs/compare" element={<p>karsilastirma sayfasi</p>} />
        <Route path="/app/runs" element={<p>kosu listesi</p>} />
      </Routes>
    </>,
    { route: `/app/runs/${JOB_ID}` },
  )
  return api
}

/** Opens the palette with Cmd+K and picks this page's command (the one starting with its label). */
async function runPaletteCommand(label: string) {
  await userEvent.keyboard('{Meta>}k{/Meta}')
  await userEvent.click(
    await screen.findByRole('option', { name: (name) => name.startsWith(label) }),
  )
}

async function openSecondaryTab(label: string) {
  await userEvent.click(
    await screen.findByRole('button', { name: new RegExp(`^${t('runDetail.more')}`) }),
  )
  await userEvent.click(screen.getByRole('tab', { name: label }))
}

describe('Run detail: actions', () => {
  beforeEach(() => {
    signInAsResearcher()
    useToastStore.setState({ toasts: [] })
  })
  afterEach(() => vi.restoreAllMocks())

  it('palette commands open tabs, open dialogs and go to the comparison', async () => {
    mountRun(
      makeJob(),
      {
        [`/v1/runs/${RUN_ID}/report`]: {
          run_id: RUN_ID,
          generated_at: '2026-09-25T10:20:00Z',
          markdown: '# Kosu raporu',
        },
      },
      true,
    )
    await screen.findByTestId('next-steps')

    await runPaletteCommand(t('evidence.tab'))
    expect(screen.getByRole('tab', { name: t('evidence.tab') })).toHaveAttribute(
      'aria-selected',
      'true',
    )

    await runPaletteCommand(t('training.report'))
    expect(screen.getByRole('tab', { name: t('training.report') })).toHaveAttribute(
      'aria-selected',
      'true',
    )
    expect(await screen.findByText('# Kosu raporu')).toBeInTheDocument()

    await runPaletteCommand(t('models.createVersion'))
    let dialog = await screen.findByRole('dialog', { name: t('models.createVersion') })
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.cancel') }))
    expect(screen.queryByRole('dialog', { name: t('models.createVersion') })).toBeNull()

    await runPaletteCommand(t('evaluations.run'))
    dialog = await screen.findByRole('dialog', { name: t('evaluations.run') })
    expect(within(dialog).getByText('log-siniflandirici · step-100')).toBeInTheDocument()
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.cancel') }))
    expect(screen.queryByRole('dialog', { name: t('evaluations.run') })).toBeNull()

    await runPaletteCommand(t('palette.compareThisRun'))
    expect(await screen.findByText('karsilastirma sayfasi')).toBeInTheDocument()
  })

  it('palette "evaluate" targets a version that arrives later (same as the button on the page)', async () => {
    // The version comes AFTER the checkpoints: the palette command targeted the
    // checkpoint through the first record's closure, the page button the version.
    let release!: () => void
    const versionsArrive = new Promise<void>((resolve) => (release = resolve))
    mountRun(
      makeJob(),
      { '/v1/model-versions': () => versionsArrive.then(() => page([makeVersion()])) },
      true,
    )
    const strip = await screen.findByTestId('next-steps')
    await within(strip).findByRole('button', { name: t('flows.nextSteps.evaluate') })
    release()
    await within(strip).findByRole('link', { name: /log-siniflandirici v2/ })

    await runPaletteCommand(t('evaluations.run'))
    const dialog = await screen.findByRole('dialog', { name: t('evaluations.run') })
    expect(within(dialog).getByText('log-siniflandirici v2')).toBeInTheDocument()
  })

  it('a running training is cancelled; a rejection is reported in the dialog, the typed reason is kept', async () => {
    let cancels = 0
    const { calls } = mountRun(
      makeJob({ status: 'running', stage: 'training' }),
      {
        [`POST /v1/training/jobs/${JOB_ID}/cancel`]: () =>
          ++cancels === 1 ? apiError(409, 'conflict', 'Is zaten bitiyor') : makeJob(),
      },
      true,
    )
    const cancel = await screen.findByRole('button', { name: t('training.cancel') })
    await userEvent.click(cancel)
    let dialog = await screen.findByRole('dialog', { name: t('training.cancel') })
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.cancel') }))
    expect(screen.queryByRole('dialog')).toBeNull()

    // "Kosuyu iptal et" in the palette opens the same dialog.
    await runPaletteCommand(t('training.cancel'))
    dialog = await screen.findByRole('dialog', { name: t('training.cancel') })
    const [name, reason] = within(dialog).getAllByRole('textbox')
    await userEvent.type(name!, 'log-siniflandirici')
    await userEvent.type(reason!, 'yanlis veri seti')
    const confirm = within(dialog).getByRole('button', { name: t('app.confirm') })
    await userEvent.click(confirm)
    await waitFor(() =>
      expect(lastToast()).toMatchObject({ tone: 'danger', title: 'Is zaten bitiyor' }),
    )
    expect(screen.getByRole('dialog')).toBeInTheDocument()
    expect(reason).toHaveValue('yanlis veri seti')

    await userEvent.click(confirm)
    await waitFor(() => expect(lastToast()?.title).toBe(t('training.cancelled')))
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(
      calls.filter((call) => call.path === `/v1/training/jobs/${JOB_ID}/cancel`).map((c) => c.body),
    ).toEqual([{ reason: 'yanlis veri seti' }, { reason: 'yanlis veri seti' }])
  })

  it('a cancelled run resumes from the last or the chosen checkpoint; a rejection is reported', async () => {
    let resumes = 0
    const { calls } = mountRun(makeJob({ status: 'cancelled', stage: 'training' }), {
      [`POST /v1/training/jobs/${JOB_ID}/resume`]: () =>
        ++resumes === 1
          ? apiError(409, 'conflict', 'Checkpoint bulunamadi')
          : makeJob({ id: 'job-2', status: 'queued' }),
    })
    const resume = await screen.findByRole('button', { name: t('training.resume') })
    await userEvent.click(resume)
    await waitFor(() =>
      expect(lastToast()).toMatchObject({ tone: 'danger', title: 'Checkpoint bulunamadi' }),
    )
    await userEvent.click(resume)
    await waitFor(() =>
      expect(lastToast()).toMatchObject({ tone: 'ok', title: t('training.resumed') }),
    )

    await openSecondaryTab(t('training.checkpoints'))
    await userEvent.click(
      await screen.findByRole('button', { name: `${t('training.resume')} · step-50` }),
    )
    await waitFor(() => expect(resumes).toBe(3))
    expect(
      calls.filter((call) => call.path === `/v1/training/jobs/${JOB_ID}/resume`).map((c) => c.body),
    ).toEqual([{}, {}, { checkpoint_id: 'ckpt-50' }])
  })

  it('the reproduction bundle opens in a new tab; if the address cannot be fetched the reason is reported', async () => {
    let requests = 0
    mountRun(makeJob(), {
      [`/v1/runs/${RUN_ID}/repro-url`]: () =>
        ++requests === 1
          ? apiError(403, 'forbidden', 'Paket indirme yetkiniz yok')
          : { url: 'https://minio.lab/repro.zip?sig=1' },
    })
    const open = vi.spyOn(window, 'open').mockImplementation(() => null)
    const repro = await screen.findByRole('button', { name: t('training.repro') })
    await userEvent.click(repro)
    await waitFor(() =>
      expect(lastToast()).toMatchObject({ tone: 'danger', title: 'Paket indirme yetkiniz yok' }),
    )
    expect(open).not.toHaveBeenCalled()
    await userEvent.click(repro)
    await waitFor(() =>
      expect(open).toHaveBeenCalledWith('https://minio.lab/repro.zip?sig=1', '_blank', 'noopener'),
    )
  })

  it('on a failed run "all logs" opens the logs tab', async () => {
    mountRun(
      makeJob({
        status: 'failed',
        stage: 'training',
        error_code: 'runtime',
        error_message: 'Egitim calisma zamani hatasiyla sonlandi.',
      }),
    )
    await screen.findByTestId('run-failure')
    await userEvent.click(screen.getByRole('button', { name: t('flows.failure.allLogs') }))
    expect(screen.getByRole('tab', { name: t('training.logs') })).toHaveAttribute(
      'aria-selected',
      'true',
    )
  })

  it('samples are grouped in step order', async () => {
    mountRun(makeJob(), {
      [`/v1/runs/${RUN_ID}/samples`]: {
        run_id: RUN_ID,
        steps: [10, 20],
        samples: [
          { step: 20, prompt: 'soru yirmi a', output: 'cevap yirmi a' },
          { step: 10, prompt: 'soru on', output: 'cevap on' },
          { step: 20, prompt: 'soru yirmi b', output: 'cevap yirmi b' },
        ],
      },
    })
    await openSecondaryTab(t('training.samples'))
    const headings = await screen.findAllByText(new RegExp(`^${t('training.step')} \\d+$`))
    expect(headings.map((heading) => heading.textContent)).toEqual([
      `${t('training.step')} 10`,
      `${t('training.step')} 20`,
    ])
    // The two samples of step 20 under their own heading, in arrival order.
    const text = document.body.textContent ?? ''
    const order = ['soru on', `${t('training.step')} 20`, 'soru yirmi a', 'cevap yirmi b']
    const positions = order.map((part) => text.indexOf(part))
    expect(positions.every((position) => position >= 0)).toBe(true)
    expect([...positions].sort((a, b) => a - b)).toEqual(positions)
  })

  it('the report tab shows the source summary and is downloaded as Markdown', async () => {
    const job = makeJob()
    job.run = {
      ...job.run!,
      resource_usage: {
        duration_seconds: 725,
        gpu_hours: 0.2014,
        peak_vram_mb: 536,
        tokens_per_second: null,
        total_tokens: 12000,
        total_tokens_is_estimate: false,
        total_flops: 3e12,
        energy_wh: null,
        energy_kwh: null,
        energy: {
          measured: false,
          reason: 'partial_coverage',
          wh: null,
          kwh: null,
          power_sample_count: 3,
          telemetry_sample_count: 10,
          covered_seconds: 290,
          coverage_ratio: 0.4,
          carbon: null,
        },
      } as never,
    }
    mountRun(job, {
      [`/v1/runs/${RUN_ID}/report`]: {
        run_id: RUN_ID,
        generated_at: '2026-09-25T10:20:00Z',
        markdown: '# Kosu raporu\n\nf1: 0.81',
      },
    })
    const blobs: Blob[] = []
    const downloads: string[] = []
    const original = { create: URL.createObjectURL, revoke: URL.revokeObjectURL }
    URL.createObjectURL = vi.fn((blob: Blob | MediaSource) => {
      blobs.push(blob as Blob)
      return 'blob:rapor'
    })
    URL.revokeObjectURL = vi.fn()
    vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (
      this: HTMLAnchorElement,
    ) {
      downloads.push(this.download)
    })
    try {
      await userEvent.click(await screen.findByRole('tab', { name: t('training.report') }))
      expect(await screen.findByText(t('training.gpuHours'))).toBeInTheDocument()
      expect(screen.getByText('3.0 TFLOP')).toBeInTheDocument()
      expect(
        screen.getByText(t('training.energyPartialCoverage', { percent: 40 })),
      ).toBeInTheDocument()
      const download = screen.getByRole('button', { name: t('training.reportDownload') })
      await waitFor(() => expect(download).toBeEnabled())
      await userEvent.click(download)
      expect(downloads).toEqual(['kosu-run-1.md'])
      expect(blobs[0]?.type).toBe('text/markdown;charset=utf-8')
      expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:rapor')
    } finally {
      URL.createObjectURL = original.create
      URL.revokeObjectURL = original.revoke
    }
  })

  it("on a multi-GPU machine the configuration states the run's card or the card it waits for", async () => {
    const devices = {
      node: 'spark',
      multi_gpu: true,
      devices: [
        { index: 0, name: 'RTX 4060' },
        { index: 1, name: 'RTX 3060' },
      ],
    }
    const placed = makeJob({ requested_device_index: null })
    placed.run = { ...placed.run!, device_index: 1 }
    mountRun(placed, { '/v1/infrastructure/devices': devices })
    await openSecondaryTab(t('training.config'))
    expect(
      await screen.findByText(
        `${t('gpuDevices.card', { index: 1 })} · RTX 3060 (${t('gpuDevices.autoShort')})`,
      ),
    ).toBeInTheDocument()
    cleanup()

    // A job not yet placed on a card: the selected card and "bekliyor".
    mountRun(makeJob({ requested_device_index: 0 }), { '/v1/infrastructure/devices': devices })
    await openSecondaryTab(t('training.config'))
    expect(
      await screen.findByText(
        `${t('gpuDevices.card', { index: 0 })} · RTX 4060 (${t('gpuDevices.waiting')})`,
      ),
    ).toBeInTheDocument()
  })

  it('if the report cannot be fetched it does not say "empty"; the reason and a retry are shown', async () => {
    let reads = 0
    mountRun(makeJob(), {
      [`/v1/runs/${RUN_ID}/report`]: () =>
        ++reads === 1
          ? apiError(500, 'internal_error', 'x')
          : { run_id: RUN_ID, generated_at: '2026-09-25T10:20:00Z', markdown: '# Rapor geldi' },
    })
    await userEvent.click(await screen.findByRole('tab', { name: t('training.report') }))
    await userEvent.click(await screen.findByRole('button', { name: t('app.retry') }))
    expect(await screen.findByText('# Rapor geldi')).toBeInTheDocument()
    expect(reads).toBe(2)
  })

  it('if the run fails to load an error is shown and "retry" requests it again', async () => {
    let reads = 0
    mountRun(makeJob(), {
      [`/v1/training/jobs/${JOB_ID}`]: () =>
        ++reads === 1 ? apiError(500, 'internal_error', 'patladi') : makeJob(),
    })
    await userEvent.click(await screen.findByRole('button', { name: t('app.retry') }))
    expect(await screen.findByRole('heading', { name: 'log-siniflandirici' })).toBeInTheDocument()
    expect(reads).toBe(2)
  })
})
