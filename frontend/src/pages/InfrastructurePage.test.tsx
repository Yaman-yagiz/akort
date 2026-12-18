import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import InfrastructurePage from './InfrastructurePage'
import i18n from '@/i18n'
import { formatPercentPoints, formatVram } from '@/lib/format'
import { renderWithProviders } from '@/test/utils'
import { apiError, stubApi } from '@/components/domain/lifecycle.testing'
import { useToastStore } from '@/components/ui/feedback'
import { useAuthStore } from '@/store/auth'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

const OWN_JOB = '11111111-1111-1111-1111-111111111111'

function overview(overrides: Record<string, unknown> = {}) {
  return {
    nodes: [],
    compute_provider: 'local-process',
    gpu_concurrency: 1,
    queues: {},
    active_job: null,
    queue: [],
    running_exports: [],
    disk: {
      total_bytes: 100 * 1024 ** 3,
      used_bytes: 40 * 1024 ** 3,
      free_bytes: 60 * 1024 ** 3,
      used_percent: 40,
      threshold_percent: 85,
      over_threshold: false,
      checkpoint_bytes: 0,
      artifact_bytes: 0,
    },
    host: {},
    ...overrides,
  }
}

function mount(body: unknown) {
  stubApi({
    '/v1/infrastructure': body,
    '/v1/infrastructure/telemetry': [],
    '/v1/infrastructure/orphans': [],
  })
  renderWithProviders(<InfrastructurePage />)
}

describe('Infrastructure: shared queue', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('shows another project\'s job without name or link as "another project\'s job"', async () => {
    mount(
      overview({
        active_job: {
          id: null,
          name: null,
          stage: 'training',
          status: 'running',
          restricted: true,
        },
        queue: [
          {
            id: null,
            kind: 'training',
            name: null,
            queued_at: '2026-09-26T08:00:00Z',
            estimated_vram_mb: 4096,
            position: 1,
            restricted: true,
          },
          {
            id: OWN_JOB,
            kind: 'training',
            name: 'benim-isim',
            queued_at: '2026-09-26T08:05:00Z',
            estimated_vram_mb: 2048,
            position: 2,
          },
        ],
      }),
    )

    const active = await screen.findByTestId('active-job-restricted')
    expect(within(active).getByText(t('infrastructure.restrictedJob'))).toBeInTheDocument()
    expect(within(active).queryByRole('link')).toBeNull()

    const hidden = screen.getByTestId('queue-restricted')
    expect(within(hidden).getByText(t('infrastructure.restrictedJob'))).toBeInTheDocument()
    expect(hidden.closest('a')).toBeNull()
    expect(screen.queryByText('null')).toBeNull()
    expect(document.querySelector('a[href="/app/runs/null"]')).toBeNull()

    // Its own job keeps its name and link.
    expect(screen.getByRole('link', { name: /benim-isim/ })).toHaveAttribute(
      'href',
      `/app/runs/${OWN_JOB}`,
    )
    expect(screen.getByText(t('infrastructure.restrictedJobHint'))).toBeInTheDocument()
  })

  it('no explanation is shown when there is no restricted job', async () => {
    mount(
      overview({
        queue: [
          {
            id: OWN_JOB,
            kind: 'training',
            name: 'benim-isim',
            queued_at: null,
            estimated_vram_mb: null,
            position: 1,
          },
        ],
      }),
    )
    expect(await screen.findByRole('link', { name: /benim-isim/ })).toBeInTheDocument()
    expect(screen.queryByText(t('infrastructure.restrictedJobHint'))).toBeNull()
  })

  it('says so while deleted space is waiting to be released', async () => {
    mount(
      overview({
        disk: {
          total_bytes: 100 * 1024 ** 3,
          used_bytes: 86 * 1024 ** 3,
          free_bytes: 14 * 1024 ** 3,
          used_percent: 86,
          threshold_percent: 85,
          over_threshold: true,
          checkpoint_bytes: 0,
          artifact_bytes: 0,
          recently_deleted_bytes: 3 * 1024 ** 3,
          release_window_minutes: 15,
        },
      }),
    )
    expect(await screen.findByText(t('infrastructure.releasePendingTitle'))).toBeInTheDocument()
    expect(screen.getByText(/3 GiB/)).toBeInTheDocument()
  })
})

describe('Infrastructure: stale telemetry', () => {
  afterEach(() => vi.unstubAllGlobals())

  function node(minutesAgo: number) {
    return {
      id: 'n1',
      hostname: 'archlinux',
      provider_kind: 'local-docker',
      gpu_model: 'NVIDIA GeForce RTX 4060',
      gpu_count: 1,
      vram_total_mb: 8188,
      status: 'online',
      last_heartbeat_at: new Date().toISOString(),
      heartbeat_stale: false,
      telemetry: {
        ts: new Date(Date.now() - minutesAgo * 60_000).toISOString(),
        vram_used_mb: 4004,
        vram_total_mb: 8188,
        utilization_percent: 0,
        temperature_c: 58,
        power_watts: null,
        throttling: true,
        host_ram_used_mb: null,
        host_ram_total_mb: null,
      },
    }
  }

  it('writes a stale measurement left from a job as "last measurement" and shows no throttling warning', async () => {
    mount(overview({ nodes: [node(30)] }))
    expect(await screen.findAllByTestId('telemetry-stale')).not.toHaveLength(0)
    expect(screen.queryByText(t('infrastructure.throttlingActive'))).not.toBeInTheDocument()
  })

  it('the throttling warning shows with a fresh measurement', async () => {
    mount(overview({ nodes: [node(0)] }))
    expect(await screen.findByText(t('infrastructure.throttlingActive'))).toBeInTheDocument()
    expect(screen.queryByTestId('telemetry-stale')).not.toBeInTheDocument()
  })
})

describe('Infrastructure: multiple slots and the memory ledger', () => {
  afterEach(() => vi.unstubAllGlobals())

  const ledgerEntry = (overrides: Record<string, unknown>) => ({
    id: crypto.randomUUID(),
    kind: 'training',
    ref_id: OWN_JOB,
    label: 'benim-isim',
    memory_mb: 40_000,
    status: 'held',
    priority: 100,
    requested_at: '2026-10-14T08:00:00Z',
    admitted_at: '2026-10-14T08:00:05Z',
    detail: {},
    ...overrides,
  })

  it('shows all running jobs and why the one in the ledger is waiting', async () => {
    mount(
      overview({
        gpu_concurrency: 6,
        active_job: { id: OWN_JOB, name: 'benim-isim', stage: 'training', status: 'running' },
        active_jobs: [
          {
            id: OWN_JOB,
            name: 'benim-isim',
            stage: 'training',
            status: 'running',
            estimated_vram_mb: 36_000,
          },
          {
            id: null,
            name: null,
            stage: 'loading_model',
            status: 'running',
            estimated_vram_mb: 20_000,
            restricted: true,
          },
        ],
        memory_ledger: {
          total_mb: 121_600,
          budget_mb: 101_120,
          held_mb: 62_000,
          sessions_mb: 12_000,
          free_mb: 27_120,
          unified_memory: true,
          held: [
            ledgerEntry({}),
            ledgerEntry({ label: null, ref_id: null, restricted: true, memory_mb: 22_000 }),
          ],
          waiting: [
            ledgerEntry({
              kind: 'export',
              label: 'export vllm-ready',
              status: 'waiting',
              memory_mb: 34_000,
              admitted_at: null,
              detail: { needed_mb: 34_000, free_mb: 27_120 },
            }),
          ],
        },
      }),
    )

    expect(
      await screen.findByText(t('infrastructure.activeJobs', { count: 2 })),
    ).toBeInTheDocument()
    expect(screen.getByRole('link', { name: /benim-isim/ })).toHaveAttribute(
      'href',
      `/app/runs/${OWN_JOB}`,
    )
    expect(screen.getAllByTestId('active-job-restricted')).toHaveLength(1)

    const ledger = screen.getByTestId('memory-ledger')
    expect(within(ledger).getByText(t('infrastructure.ledger.title'))).toBeInTheDocument()
    // The name of another project's training is hidden in the ledger too.
    expect(within(ledger).getByText(t('infrastructure.restrictedJob'))).toBeInTheDocument()
    const waiting = within(ledger).getByTestId('memory-ledger-waiting')
    expect(within(waiting).getByText('export vllm-ready')).toBeInTheDocument()
    const reason = t('infrastructure.ledger.waitingReason', {
      needed: formatVram(34_000),
      free: formatVram(27_120),
    })
    expect(within(waiting).getByText((text) => text.startsWith(reason))).toBeInTheDocument()
  })

  it('the ledger panel is not drawn with a single slot', async () => {
    mount(overview({ memory_ledger: null }))
    expect(await screen.findByText(t('infrastructure.noQueue'))).toBeInTheDocument()
    expect(screen.queryByTestId('memory-ledger')).toBeNull()
  })
})

describe('Infrastructure: several GPU cards', () => {
  afterEach(() => vi.unstubAllGlobals())

  const card = (index: number, name: string, total: number, used: number) => ({
    index,
    name,
    memory_total_mb: total,
    unified_memory: false,
    uuid: `GPU-${index}`,
    compute_capability: index === 0 ? '8.9' : '8.6',
    memory_used_mb: used,
    utilization_percent: 40 + index,
    temperature_c: 60,
    power_watts: index === 0 ? 210 : null,
  })
  const twoCards = [
    card(0, 'NVIDIA GeForce RTX 4090', 24_564, 18_000),
    card(1, 'NVIDIA GeForce RTX 3060', 12_288, 1_500),
  ]
  const node = (devices: unknown[]) => ({
    id: 'n1',
    hostname: 'iki-kart',
    provider_kind: 'local-docker',
    gpu_model: 'NVIDIA GeForce RTX 4090 + NVIDIA GeForce RTX 3060',
    gpu_count: devices.length,
    vram_total_mb: 24_564,
    status: 'online',
    last_heartbeat_at: new Date().toISOString(),
    heartbeat_stale: false,
    devices,
    telemetry: {
      ts: new Date().toISOString(),
      device_index: 1,
      vram_used_mb: 1_500,
      vram_total_mb: 12_288,
      utilization_percent: 41,
      temperature_c: 60,
      power_watts: null,
      throttling: false,
      host_ram_used_mb: null,
      host_ram_total_mb: null,
    },
  })

  it("shows each card's measurement on its own row and the card of the running job", async () => {
    mount(
      overview({
        nodes: [node(twoCards)],
        active_job: { id: OWN_JOB, name: 'benim-isim', stage: 'training', status: 'running' },
        active_jobs: [
          {
            id: OWN_JOB,
            name: 'benim-isim',
            stage: 'training',
            status: 'running',
            estimated_vram_mb: 16_000,
            device_index: 0,
          },
        ],
      }),
    )
    const panel = await screen.findByTestId('gpu-devices')
    expect(within(panel).getByText(/GPU 0 · NVIDIA GeForce RTX 4090/)).toBeInTheDocument()
    expect(within(panel).getByText(/GPU 1 · NVIDIA GeForce RTX 3060/)).toBeInTheDocument()
    expect(
      within(panel).getByText(`${formatVram(1_500)} / ${formatVram(12_288)}`),
    ).toBeInTheDocument()
    // A card that does not measure power says "olculmuyor"; it does not write 0 W.
    expect(within(panel).getByText(t('infrastructure.powerNotReported'))).toBeInTheDocument()
    // The top boxes say which card the last sample is from.
    expect(screen.getByText(`${t('infrastructure.vram')} · GPU 1`)).toBeInTheDocument()
    expect(screen.getByRole('link', { name: /benim-isim/ })).toHaveTextContent('GPU 0')
    expect(screen.getByTestId('chart-device-select')).toBeInTheDocument()
  })

  it('the card panel and the chart picker are not drawn on a single-card machine', async () => {
    mount(overview({ nodes: [node([twoCards[0]])] }))
    expect(
      await screen.findByText(t('infrastructure.nodes'), { selector: 'h2' }),
    ).toBeInTheDocument()
    // With a single card the top boxes carry no card name.
    expect(screen.queryByText(`${t('infrastructure.vram')} · GPU 1`)).toBeNull()
    expect(screen.queryByTestId('gpu-devices')).toBeNull()
    expect(screen.queryByTestId('chart-device-select')).toBeNull()
  })

  it("the ledger draws each card's budget separately and writes the allocation's card", async () => {
    mount(
      overview({
        nodes: [node(twoCards)],
        gpu_concurrency: 4,
        memory_ledger: {
          total_mb: 36_852,
          budget_mb: 34_640,
          held_mb: 16_000,
          sessions_mb: 0,
          free_mb: 18_640,
          unified_memory: false,
          held: [
            {
              id: 'r1',
              kind: 'training',
              ref_id: OWN_JOB,
              label: 'benim-isim',
              memory_mb: 16_000,
              status: 'held',
              priority: 100,
              device_index: 0,
              requested_device_index: null,
              requested_at: '2026-10-15T08:00:00Z',
              admitted_at: '2026-10-15T08:00:05Z',
              detail: {},
            },
          ],
          waiting: [],
          devices: [
            {
              device_index: 0,
              device_name: 'NVIDIA GeForce RTX 4090',
              total_mb: 24_564,
              budget_mb: 23_090,
              held_mb: 16_000,
              sessions_mb: 0,
              free_mb: 7_090,
              unified_memory: false,
            },
            {
              device_index: 1,
              device_name: 'NVIDIA GeForce RTX 3060',
              total_mb: 12_288,
              budget_mb: 11_550,
              held_mb: 0,
              sessions_mb: 0,
              free_mb: 11_550,
              unified_memory: false,
            },
          ],
        },
      }),
    )
    const ledger = await screen.findByTestId('memory-ledger')
    const cards = within(ledger).getByTestId('memory-ledger-devices')
    expect(
      within(cards).getByText(
        t('infrastructure.ledger.cardFree', {
          free: formatVram(11_550),
          budget: formatVram(11_550),
        }),
      ),
    ).toBeInTheDocument()
    expect(within(cards).getByText('GPU 0 · NVIDIA GeForce RTX 4090')).toBeInTheDocument()
    expect(within(ledger).getByText('GPU 0', { selector: 'span' })).toBeInTheDocument()
    expect(
      within(ledger).getByText(t('infrastructure.ledger.descriptionMulti')),
    ).toBeInTheDocument()
  })
})

describe('Infrastructure: user actions', () => {
  beforeEach(() => {
    vi.unstubAllGlobals()
    useToastStore.setState({ toasts: [] })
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
  })

  const ORPHAN = {
    job_id: 'job-kopan',
    name: 'kopan-is',
    project_id: 'p1',
    last_heartbeat_at: '2026-10-24T10:00:00Z',
    last_step: 120,
    can_resume: true,
    message: null,
  }

  it('if the overview fails to load the reason and a retry appear', async () => {
    let attempts = 0
    const { calls } = stubApi({
      '/v1/infrastructure': () =>
        ++attempts === 1
          ? apiError(503, 'scheduler_down_for_test', 'Zamanlayici yok.')
          : overview(),
      '/v1/infrastructure/telemetry': [],
      '/v1/infrastructure/orphans': [],
    })
    renderWithProviders(<InfrastructurePage />)
    expect(await screen.findByText('Zamanlayici yok.')).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: t('app.retry') }))
    expect(await screen.findByText(t('infrastructure.title'))).toBeInTheDocument()
    expect(calls.filter((call) => call.path === '/v1/infrastructure')).toHaveLength(2)
  })

  it('the disk threshold is written as a percentage in the UI language', async () => {
    mount(overview())
    expect(await screen.findByText(formatPercentPoints(85, 0))).toBeInTheDocument()
    expect(screen.queryByText('%85')).toBeNull()
  })

  it("with several cards the chart draws the chosen card's measurements", async () => {
    // `vi.unstubAllGlobals` also removes the ResizeObserver mock from setup;
    // the chart (recharts) cannot be drawn without it.
    vi.stubGlobal(
      'ResizeObserver',
      class {
        observe(): void {}
        unobserve(): void {}
        disconnect(): void {}
      },
    )
    const devices = [0, 1].map((index) => ({
      index,
      name: `Kart ${index}`,
      memory_total_mb: 8192,
      unified_memory: false,
      uuid: null,
      compute_capability: null,
      memory_used_mb: 1024,
      utilization_percent: 10,
      temperature_c: 50,
      power_watts: 100,
    }))
    const sample = (deviceIndex: number, minute: number) => ({
      ts: `2026-10-25T10:0${minute}:00Z`,
      device_index: deviceIndex,
      vram_used_mb: 1024,
      vram_total_mb: 8192,
      utilization_percent: 10,
      temperature_c: 50,
      power_watts: 100,
      throttling: false,
      host_ram_used_mb: null,
      host_ram_total_mb: null,
    })
    const { calls } = stubApi({
      '/v1/infrastructure': overview({
        nodes: [
          {
            id: 'n1',
            hostname: 'iki-kart',
            provider_kind: 'local-docker',
            gpu_model: 'Kart',
            gpu_count: 2,
            vram_total_mb: 8192,
            status: 'online',
            last_heartbeat_at: new Date().toISOString(),
            heartbeat_stale: false,
            devices,
            telemetry: { ...sample(0, 2), ts: new Date().toISOString() },
          },
        ],
      }),
      // Card 0 has two samples, card 1 has one: no chart is drawn with a single sample.
      '/v1/infrastructure/telemetry': [sample(0, 1), sample(0, 2), sample(1, 1)],
      '/v1/infrastructure/orphans': [],
    })
    renderWithProviders(<InfrastructurePage />)
    const heading = await screen.findByText(t('training.vramTimeSeries'), { selector: 'h2' })
    const chart = heading.closest('section')!
    await waitFor(() =>
      expect(calls.some((call) => call.path === '/v1/infrastructure/telemetry')).toBe(true),
    )
    await waitFor(() => expect(within(chart).queryByText(t('app.empty'))).toBeNull())

    await userEvent.click(within(chart).getByRole('button', { name: t('gpuDevices.label') }))
    await userEvent.click(
      await screen.findByRole('option', { name: t('gpuDevices.card', { index: 1 }) }),
    )
    expect(within(chart).getByText(t('app.empty'))).toBeInTheDocument()
    const telemetry = calls.find((call) => call.path === '/v1/infrastructure/telemetry')!
    expect(telemetry.query.get('minutes')).toBe('60')
  })

  it('a disconnected job is resumed and closed; a rejection is reported with its reason', async () => {
    let refuse = true
    const orphans = [ORPHAN]
    const { calls } = stubApi({
      '/v1/infrastructure': overview(),
      '/v1/infrastructure/telemetry': [],
      '/v1/infrastructure/orphans': () => orphans,
      'POST /v1/training/jobs/job-kopan/resume': () =>
        refuse ? apiError(409, 'no_checkpoint_for_test', 'Checkpoint yok.') : { id: 'job-yeni' },
      'POST /v1/training/jobs/job-kopan/cancel': () => {
        if (refuse) return apiError(409, 'already_done_for_test', 'Is zaten bitti.')
        orphans.splice(0, 1)
        return { id: 'job-kopan' }
      },
    })
    renderWithProviders(<InfrastructurePage />)
    expect(await screen.findByRole('link', { name: 'kopan-is' })).toHaveAttribute(
      'href',
      '/app/runs/job-kopan',
    )
    const resume = screen.getByRole('button', { name: t('infrastructure.orphanResume') })
    const close = screen.getByRole('button', { name: t('infrastructure.orphanCancel') })

    await userEvent.click(resume)
    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        tone: 'danger',
        title: 'Checkpoint yok.',
      }),
    )
    await userEvent.click(close)
    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        tone: 'danger',
        title: 'Is zaten bitti.',
      }),
    )

    refuse = false
    await userEvent.click(resume)
    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        tone: 'ok',
        title: t('training.resumed'),
      }),
    )
    await userEvent.click(screen.getByRole('button', { name: t('infrastructure.orphanCancel') }))
    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        tone: 'ok',
        title: t('infrastructure.orphanCancelled'),
      }),
    )
    expect(
      calls.filter((call) => call.path === '/v1/training/jobs/job-kopan/cancel').at(-1)?.body,
    ).toEqual({ reason: 'disconnected job closed' })
    // A closed job drops off the list.
    expect(await screen.findByText(t('infrastructure.noOrphans'))).toBeInTheDocument()
  })

  it('a user without training permission sees the disconnected job but cannot act on it', async () => {
    useAuthStore.setState({
      user: {
        id: 'u-viewer',
        email: 'viewer@example.com',
        display_name: 'Viewer',
        is_active: true,
        last_login_at: null,
        roles: ['viewer'],
      },
    })
    stubApi({
      '/v1/infrastructure': overview(),
      '/v1/infrastructure/telemetry': [],
      '/v1/infrastructure/orphans': [{ ...ORPHAN, can_resume: false }],
    })
    renderWithProviders(<InfrastructurePage />)
    expect(await screen.findByRole('link', { name: 'kopan-is' })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: t('infrastructure.orphanResume') })).toBeNull()
    expect(screen.queryByRole('button', { name: t('infrastructure.orphanCancel') })).toBeNull()
  })
})
