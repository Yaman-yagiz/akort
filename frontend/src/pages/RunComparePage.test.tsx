import { screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { useLocation } from 'react-router-dom'
import { afterEach, describe, expect, it, vi } from 'vitest'
import RunComparePage from './RunComparePage'
import {
  apiError,
  stubApi as stubPaths,
  type RecordedCall,
} from '@/components/domain/lifecycle.testing'
import i18n from '@/i18n'
import { renderWithProviders } from '@/test/utils'

const JOB_A = '11111111-1111-1111-1111-111111111111'
const JOB_B = '22222222-2222-2222-2222-222222222222'
const RUN_A = 'aaaaaaaa-1111-1111-1111-111111111111'
const RUN_B = 'bbbbbbbb-2222-2222-2222-222222222222'

function job(id: string, runId: string, loraR: number, name: string) {
  return {
    id,
    project_id: 'p',
    name,
    template_key: 'llm-sft-lora',
    template_version: '1',
    status: 'completed',
    stage: 'done',
    priority: 100,
    dataset_version_id: 'v1',
    base_model_id: 'm1',
    fine_tuned_model_id: null,
    estimated_vram_mb: 4000,
    queued_at: null,
    started_at: null,
    finished_at: null,
    error_code: null,
    error_message: null,
    provider_kind: 'mock',
    is_mock: false,
    tags: [],
    retry_of_job_id: null,
    created_at: '2026-01-01T00:00:00Z',
    config_json: { lora_r: loraR, max_seq_length: 1024, learning_rate: 0.0002 },
    vram_estimate_json: {},
    queue_position: null,
    dataset_name: 'Demo v1',
    base_model_name: 'Qwen2.5 1.5B',
    run: {
      id: runId,
      job_id: id,
      project_id: 'p',
      mlflow_run_id: null,
      seed: 42,
      total_steps: 100,
      current_step: 100,
      current_epoch: 3,
      eta_seconds: null,
      throughput_json: {},
      peak_vram_mb: 4100,
      avg_gpu_utilization: 90,
      duration_seconds: 600,
      final_metrics_json: { 'eval/loss': loraR === 16 ? 0.81 : 0.64 },
      is_mock: false,
      auto_downscaled: false,
      downscale_note: null,
      last_heartbeat_at: null,
      created_at: '2026-01-01T00:00:00Z',
    },
  }
}

function metrics(scale: number) {
  return [
    {
      key: 'train/loss',
      points: [1, 2, 3].map((step) => ({
        step: step * 10,
        epoch: null,
        value: scale / step,
        ts: '2026-01-01T00:00:00Z',
      })),
    },
  ]
}

const ROUTES: Record<string, unknown> = {
  [`/v1/training/jobs/${JOB_A}`]: job(JOB_A, RUN_A, 16, 'lora-r16'),
  [`/v1/training/jobs/${JOB_B}`]: job(JOB_B, RUN_B, 64, 'lora-r64'),
  [`/v1/runs/${RUN_A}/metrics`]: metrics(2),
  [`/v1/runs/${RUN_B}/metrics`]: metrics(1.6),
  [`/v1/runs/${RUN_A}/samples`]: {
    run_id: RUN_A,
    steps: [60],
    samples: [{ step: 60, prompt: 'istem', output: 'r16 ciktisi' }],
  },
  [`/v1/runs/${RUN_B}/samples`]: {
    run_id: RUN_B,
    steps: [60],
    samples: [{ step: 60, prompt: 'istem', output: 'r64 ciktisi' }],
  },
}

describe('Experiment comparison flow', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('highlights different lora_r values and shows generation samples side by side', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        const url = typeof input === 'string' ? input : input.toString()
        const key = Object.keys(ROUTES).find((pattern) => url.includes(pattern))
        return new Response(JSON.stringify(key ? ROUTES[key] : {}), {
          status: key ? 200 : 404,
          headers: { 'content-type': 'application/json' },
        })
      }),
    )

    renderWithProviders(<RunComparePage />, { route: `/app/runs/compare?jobs=${JOB_A},${JOB_B}` })

    await waitFor(() => expect(screen.getAllByText('lora-r16').length).toBeGreaterThan(0))
    expect(screen.getAllByText('lora-r64').length).toBeGreaterThan(0)

    // The field that differs is highlighted in the parameter diff table.
    const loraCell = screen.getByText('lora_r')
    const row = loraCell.closest('tr')
    expect(row).not.toBeNull()
    expect(row!.className).toContain('bg-signal/5')

    // Generation samples are shown side by side.
    expect(screen.getByText('r16 ciktisi')).toBeInTheDocument()
    expect(screen.getByText('r64 ciktisi')).toBeInTheDocument()
  })

  function stubRoutes(extra: Record<string, unknown> = {}) {
    const routes = { ...ROUTES, ...extra }
    // `unstubAllGlobals` also removes the ResizeObserver mock from setup;
    // the charts (ResponsiveContainer) need it.
    vi.stubGlobal(
      'ResizeObserver',
      class {
        observe(): void {}
        unobserve(): void {}
        disconnect(): void {}
      },
    )
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        const url = typeof input === 'string' ? input : input.toString()
        const key = Object.keys(routes)
          .sort((a, b) => b.length - a.length)
          .find((pattern) => url.includes(pattern))
        return new Response(JSON.stringify(key ? routes[key] : {}), {
          status: key ? 200 : 404,
          headers: { 'content-type': 'application/json' },
        })
      }),
    )
  }

  it('only differing parameters by default; all of them with the switch', async () => {
    stubRoutes()
    const user = userEvent.setup()
    renderWithProviders(<RunComparePage />, { route: `/app/runs/compare?jobs=${JOB_A},${JOB_B}` })
    await screen.findByText('lora_r')
    // max_seq_length is the same in both runs: hidden in the default view.
    expect(screen.queryByText('max_seq_length')).toBeNull()
    expect(screen.getByText(/2 identical parameters hidden|2 ayni parametre/i)).toBeInTheDocument()
    await user.click(screen.getByRole('switch', { name: /only differences|yalnizca farklar/i }))
    expect(screen.getByText('max_seq_length')).toBeInTheDocument()
    // Plural rule: not "2 egitimler".
    expect(screen.getByText(/^(2 runs|2 egitim)$/)).toBeInTheDocument()
  })

  it('in the empty state offers a picker from recent runs and the selection opens the comparison', async () => {
    stubRoutes({
      '/v1/training/jobs?': {
        items: [
          { ...job(JOB_A, RUN_A, 16, 'lora-r16'), primary_metric: null },
          { ...job(JOB_B, RUN_B, 64, 'lora-r64'), primary_metric: null },
        ],
        total: 2,
        limit: 20,
        offset: 0,
      },
    })
    const user = userEvent.setup()
    renderWithProviders(<RunComparePage />, { route: '/app/runs/compare' })

    expect(await screen.findByText(/pick runs to compare|karsilastirilacak/i)).toBeInTheDocument()
    const compare = screen.getByRole('button', { name: /at least 2|en az 2/i })
    expect(compare).toBeDisabled()
    await user.click(await screen.findByRole('checkbox', { name: /lora-r16/ }))
    await user.click(screen.getByRole('checkbox', { name: /lora-r64/ }))
    await user.click(screen.getByRole('button', { name: /compare 2|2 egitimi/i }))

    await waitFor(() => expect(screen.getByText('lora_r')).toBeInTheDocument())
  })
})

/* ------------------------- Baseline selection and load errors ------------------------- */

const tr = (key: string, options?: Record<string, unknown>) => String(i18n.t(key, options))

function Where() {
  const location = useLocation()
  return <p data-testid="where">{location.search}</p>
}

function comparisonFor(baseline: string) {
  const cell = (jobId: string, value: number) => ({
    job_id: jobId,
    value,
    ci: [value - 0.02, value + 0.02],
    sample_count: 40,
    verdict: jobId === baseline ? 'baseline' : 'distinguishable',
  })
  return {
    baseline_job_id: baseline,
    suite_version: 'sv1',
    same_data: true,
    same_split: true,
    runs: [JOB_A, JOB_B].map((id, index) => ({
      job_id: id,
      name: index === 0 ? 'lora-r16' : 'lora-r64',
      run_id: index === 0 ? RUN_A : RUN_B,
      content_hash: 'c',
      split_hash: 's',
      is_mock: false,
      evaluation: { id: `ev-${index}` },
    })),
    metrics: [
      { metric: 'f1_macro', lower_is_better: false, cells: [cell(JOB_A, 0.7), cell(JOB_B, 0.8)] },
    ],
    summary: {},
  }
}

function mountCompare(extra: Record<string, unknown> = {}) {
  vi.stubGlobal(
    'ResizeObserver',
    class {
      observe(): void {}
      unobserve(): void {}
      disconnect(): void {}
    },
  )
  const api = stubPaths({
    ...Object.fromEntries(Object.entries(ROUTES).map(([path, value]) => [`GET ${path}`, value])),
    'GET /v1/runs/compare': (call: RecordedCall) =>
      comparisonFor(call.query.get('baseline') ?? JOB_A),
    ...extra,
  })
  renderWithProviders(
    <>
      <RunComparePage />
      <Where />
    </>,
    { route: `/app/runs/compare?jobs=${JOB_A},${JOB_B}` },
  )
  return api
}

describe('Experiment comparison: baseline and errors', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('making another run the baseline changes the address and the comparison request; sample steps are in order', async () => {
    const { calls } = mountCompare({
      [`GET /v1/runs/${RUN_B}/samples`]: {
        run_id: RUN_B,
        steps: [90, 30],
        samples: [
          { step: 90, prompt: 'istem', output: 'son adim' },
          { step: 30, prompt: 'istem', output: 'ilk adim' },
        ],
      },
    })
    await userEvent.click(await screen.findByRole('button', { name: tr('compare.makeBaseline') }))
    await waitFor(() => expect(screen.getByTestId('where')).toHaveTextContent(`baseline=${JOB_B}`))
    await waitFor(() =>
      expect(
        calls.some(
          (call) => call.path === '/v1/runs/compare' && call.query.get('baseline') === JOB_B,
        ),
      ).toBe(true),
    )
    // Now the first run offers "taban yap" (make baseline).
    expect(
      await screen.findByRole('button', { name: tr('compare.makeBaseline') }),
    ).toBeInTheDocument()
    // Generation samples in step order (30, 60, 90).
    const text = document.body.textContent ?? ''
    expect(text.indexOf('ilk adim')).toBeLessThan(text.indexOf('r16 ciktisi'))
    expect(text.indexOf('r16 ciktisi')).toBeLessThan(text.indexOf('son adim'))
  })

  it('if one of the runs fails to load an error is shown; retry requests them all again', async () => {
    let reads = 0
    mountCompare({
      [`GET /v1/training/jobs/${JOB_B}`]: () =>
        ++reads === 1 ? apiError(500, 'internal_error', 'x') : job(JOB_B, RUN_B, 64, 'lora-r64'),
    })
    await userEvent.click(await screen.findByRole('button', { name: tr('app.retry') }))
    expect(await screen.findByText('lora_r')).toBeInTheDocument()
    expect(reads).toBe(2)
  })

  it('if the comparison summary fails to load the page works and the summary error is retried', async () => {
    let reads = 0
    mountCompare({
      'GET /v1/runs/compare': () =>
        ++reads === 1 ? apiError(503, 'storage_unavailable', 'y') : comparisonFor(JOB_A),
    })
    expect(await screen.findByText('lora_r')).toBeInTheDocument()
    await userEvent.click(await screen.findByRole('button', { name: tr('app.retry') }))
    expect(await screen.findByText(tr('compare.title'))).toBeInTheDocument()
  })
})
