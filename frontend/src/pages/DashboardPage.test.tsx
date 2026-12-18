import { screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import DashboardPage from './DashboardPage'
import { apiError } from '@/components/domain/lifecycle.testing'
import i18n from '@/i18n'
import { formatDuration, formatNumber } from '@/lib/format'
import { findRawKeys } from '@/test/rawKeys'
import { renderWithProviders } from '@/test/utils'
import { useAuthStore } from '@/store/auth'
import { useUiStore } from '@/store/ui'

const LIFECYCLE_EMPTY = {
  ready_datasets: 0,
  completed_runs: 0,
  completed_evaluations: 0,
  model_versions: 0,
  completed_exports: 0,
}

function dashboard(overrides: Record<string, unknown> = {}) {
  return {
    counts: { datasets: 0, models: 0, runs: 0, promoted_versions: 0, exports: 0 },
    active_runs: [],
    recent_runs: [],
    queue_length: 0,
    total_gpu_seconds: 0,
    total_gpu_hours: 0,
    best_metrics: {},
    lifecycle: LIFECYCLE_EMPTY,
    attention: {
      window_days: 7,
      failed_runs: [],
      failed_runs_total: 0,
      pending_approvals: 0,
      orphaned_jobs: 0,
      checkpoint_heavy_runs: [],
    },
    disk: {
      total_bytes: 100,
      used_bytes: 50,
      free_bytes: 50,
      used_percent: 50,
      threshold_percent: 85,
      over_threshold: false,
      checkpoint_bytes: 0,
      artifact_bytes: 0,
    },
    gpu: {
      name: 'NVIDIA RTX 4060',
      vram_total_mb: 8188,
      provider: 'local-process',
      detected_name: 'Apple M5 Pro',
      detected_vram_total_mb: 49152,
      detected_hostname: 'mac',
    },
    ...overrides,
  }
}

function stub(body: unknown) {
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL) => {
      const url = typeof input === 'string' ? input : input.toString()
      const payload = url.includes('/v1/dashboard')
        ? body
        : url.includes('/projects')
          ? { items: [{ id: 'p1', name: 'Siber Guvenlik Demo' }], total: 1, limit: 100, offset: 0 }
          : { items: [], total: 0 }
      return new Response(JSON.stringify(payload), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      })
    }),
  )
}

beforeEach(() => {
  useUiStore.setState({ activeProjectId: 'p1', roadmapHidden: {} })
  useAuthStore.setState({
    user: {
      id: 'u1',
      email: 'r@example.com',
      display_name: 'R',
      is_active: true,
      last_login_at: null,
      roles: ['researcher'],
    } as never,
  })
})
afterEach(() => vi.unstubAllGlobals())

describe('Dashboard: what should I do', () => {
  it('in an empty project the roadmap points to the dataset, not to training', async () => {
    stub(dashboard())
    renderWithProviders(<DashboardPage />, { route: '/app' })

    const card = await screen.findByRole('region', { name: /five steps|5 adim/i })
    const current = card.querySelector('[data-state="current"]')!
    expect(current).toHaveAttribute('data-step', 'data')
    // A single primary action: on the first missing step.
    const ctas = within(card).getAllByRole('button')
    expect(
      ctas.filter((button) =>
        /create (a )?dataset|veri seti olustur/i.test(button.textContent ?? ''),
      ),
    ).toHaveLength(1)
    expect(within(card).queryByRole('button', { name: /start training|egitim baslat/i })).toBeNull()
    // The header action follows the same path too.
    expect(
      screen.getAllByRole('button', { name: /create (a )?dataset|veri seti olustur/i }),
    ).toHaveLength(2)
    expect(findRawKeys(document.body)).toEqual([])
  })

  it('the roadmap is hidden per project and can be shown again', async () => {
    stub(dashboard())
    const user = userEvent.setup()
    renderWithProviders(<DashboardPage />, { route: '/app' })
    const card = await screen.findByRole('region', { name: /five steps|5 adim/i })
    await user.click(within(card).getByRole('button', { name: /hide|gizle/i }))
    expect(useUiStore.getState().roadmapHidden).toEqual({ p1: true })
    expect(screen.queryByRole('region', { name: /five steps|5 adim/i })).toBeNull()
    await user.click(
      screen.getByRole('button', { name: /show the first-model|yol haritasini goster/i }),
    )
    expect(await screen.findByRole('region', { name: /five steps|5 adim/i })).toBeInTheDocument()
  })

  it('needs attention: a failed run, a pending approval, a disk near the threshold', async () => {
    stub(
      dashboard({
        lifecycle: { ...LIFECYCLE_EMPTY, ready_datasets: 2, completed_runs: 3 },
        attention: {
          window_days: 7,
          failed_runs: [
            {
              job_id: 'j1',
              name: 'erken durdurma canli',
              error_code: 'oom',
              error_message: 'CUDA out of memory',
              finished_at: null,
              created_at: '2026-09-25T10:00:00Z',
            },
          ],
          failed_runs_total: 1,
          pending_approvals: 2,
          orphaned_jobs: 0,
          checkpoint_heavy_runs: [
            {
              job_id: 'j2',
              name: 'Faz4 uzun kosu',
              checkpoint_bytes: 4.5 * 1024 ** 3,
              checkpoints: 3,
            },
          ],
        },
        disk: {
          total_bytes: 100,
          used_bytes: 81.6,
          free_bytes: 18.4,
          used_percent: 81.6,
          threshold_percent: 85,
          over_threshold: false,
          checkpoint_bytes: 4.5 * 1024 ** 3,
          artifact_bytes: 0,
        },
      }),
    )
    renderWithProviders(<DashboardPage />, { route: '/app' })

    expect(await screen.findByText(/1 run failed|1 egitim basarisiz/i)).toBeInTheDocument()
    expect(screen.getByText(/OOM/)).toBeInTheDocument()
    expect(
      screen.getByRole('link', { name: /show failed runs|basarisiz egitimleri goster/i }),
    ).toHaveAttribute('href', '/app/runs?status=failed')
    expect(screen.getByText(/2 approvals|2 onay/i)).toBeInTheDocument()
    // "Esige X puan" and the checkpoint cleanup path.
    expect(screen.getByText(/3[.,]4 points|3[.,]4 puan/i)).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Faz4 uzun kosu' })).toHaveAttribute(
      'href',
      '/app/runs/j2',
    )
  })

  it('best results per template with the primary metric; no meaningless keys', async () => {
    stub(
      dashboard({
        lifecycle: { ...LIFECYCLE_EMPTY, ready_datasets: 1, completed_runs: 1 },
        best_metrics: {
          'text-classification': {
            key: 'eval/f1_macro',
            value: 0.91,
            lower_is_better: false,
            run_id: 'r1',
            job_id: 'j1',
            name: 'Faz4 uzun kosu',
          },
          // Old format (if the server is not updated): not shown.
          'train/learning_rate': { value: 0.0085, run_id: 'r2' },
        },
        recent_runs: [
          {
            run_id: 'r1',
            job_id: 'j1',
            name: 'Faz4 uzun kosu',
            status: 'completed',
            template_key: 'text-classification',
            is_mock: false,
            duration_seconds: 51,
            final_metrics: { 'train/train_loss': 0.3, 'eval/f1_macro': 0.91 },
            primary_metric: { key: 'eval/f1_macro', value: 0.91, lower_is_better: false },
            created_at: '2026-09-24T10:00:00Z',
          },
        ],
      }),
    )
    renderWithProviders(<DashboardPage />, { route: '/app' })

    expect(
      await screen.findByText(/best result per template|sablon basina en iyi/i),
    ).toBeInTheDocument()
    expect(screen.queryByText('train/learning_rate')).toBeNull()
    expect(screen.queryByText(/train_loss/)).toBeNull()
    expect(screen.getAllByText('f1_macro').length).toBeGreaterThanOrEqual(2)
  })

  it('writes a single line when everything is fine', async () => {
    stub(dashboard({ lifecycle: { ...LIFECYCLE_EMPTY, ready_datasets: 1 } }))
    renderWithProviders(<DashboardPage />, { route: '/app' })
    expect(await screen.findByText(/all clear|her sey yolunda/i)).toBeInTheDocument()
  })

  it('shows the preflight capacity with its source, not the configuration value', async () => {
    stub(
      dashboard({
        lifecycle: { ...LIFECYCLE_EMPTY, ready_datasets: 1 },
        gpu: {
          name: 'NVIDIA RTX 4060',
          vram_total_mb: 8188,
          provider: 'local-process',
          detected_name: 'Apple M5 Pro',
          detected_vram_total_mb: 49152,
          detected_hostname: 'mac',
          capacity_mb: 36864,
          capacity_source: 'node_unified_memory',
        },
      }),
    )
    renderWithProviders(<DashboardPage />, { route: '/app' })
    expect(await screen.findByText(/36 GiB · measured node, unified memory/)).toBeInTheDocument()
    expect(screen.queryByText(/8 GiB/)).toBeNull()
  })
})

describe('Dashboard: running trainings and errors', () => {
  it('a running training is listed with its step, remaining time and demo marker; the card leads to the run', async () => {
    stub(
      dashboard({
        lifecycle: { ...LIFECYCLE_EMPTY, ready_datasets: 1 },
        queue_length: 2,
        active_runs: [
          {
            job_id: 'job-1',
            run_id: 'run-1',
            name: 'log-siniflandirici',
            status: 'running',
            stage: 'training',
            is_mock: true,
            current_step: 50,
            total_steps: 200,
            eta_seconds: 125,
            peak_vram_mb: 0,
          },
        ],
      }),
    )
    renderWithProviders(<DashboardPage />, { route: '/app' })
    const card = await screen.findByRole('link', { name: /log-siniflandirici/ })
    expect(card).toHaveAttribute('href', '/app/runs/job-1')
    expect(within(card).getByText(i18n.t('app.demoBadge'))).toBeInTheDocument()
    expect(
      within(card).getByText(
        `${i18n.t('training.step')} ${formatNumber(50)} / ${formatNumber(200)}`,
      ),
    ).toBeInTheDocument()
    expect(within(card).getByText(formatDuration(125))).toBeInTheDocument()
    // With peak memory 0, neither "0" nor 0 MiB is written.
    expect(within(card).queryByTitle(i18n.t('training.peakMemory'))).toBeNull()
    expect(screen.getByText(i18n.t('insights.dashboard.queue', { count: 2 }))).toBeInTheDocument()
  })

  it('if the dashboard data fails to load the reason and a retry appear', async () => {
    let attempts = 0
    // Requests other than the dashboard's return an empty list (like `stub` in other tests).
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        const url = typeof input === 'string' ? input : input.toString()
        if (url.includes('/v1/dashboard')) {
          attempts += 1
          if (attempts === 1) {
            return apiError(503, 'dashboard_unavailable_for_test', 'Panel verisi hazir degil.')
          }
          return new Response(
            JSON.stringify(dashboard({ lifecycle: { ...LIFECYCLE_EMPTY, ready_datasets: 1 } })),
            { status: 200, headers: { 'content-type': 'application/json' } },
          )
        }
        return new Response(JSON.stringify({ items: [], total: 0 }), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        })
      }),
    )
    renderWithProviders(<DashboardPage />, { route: '/app' })
    expect(await screen.findByText('Panel verisi hazir degil.')).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: i18n.t('app.retry') }))
    expect(await screen.findByText(/all clear|her sey yolunda/i)).toBeInTheDocument()
    expect(attempts).toBe(2)
  })
})
