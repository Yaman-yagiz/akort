import { fireEvent, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { InferenceBenchmarks } from './InferenceBenchmarks'
import { PROJECT_ID, apiError, signInAsResearcher, stubApi } from './lifecycle.testing'
import { useToastStore } from '@/components/ui/feedback'
import i18n from '@/i18n'
import { throughputTooltip } from '@/lib/benchmarkChart'
import { formatDecimal } from '@/lib/format'
import type { InferenceBenchmark, InferenceSession } from '@/lib/types'
import { renderWithProviders } from '@/test/utils'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

const SESSION = {
  id: 'sess-1',
  project_id: PROJECT_ID,
  name: 'qwen deneme',
  engine: 'vllm',
  status: 'ready',
  served_model_name: 'qwen',
  source_json: { kind: 'base_model', label: 'Qwen2.5 0.5B Instruct' },
  config_json: { max_model_len: 2048 },
} as unknown as InferenceSession

function benchmark(id: string, levels: number[], total: number): InferenceBenchmark {
  return {
    id,
    project_id: PROJECT_ID,
    session_id: 'sess-1',
    session_snapshot_json: {},
    config_json: {
      concurrency_levels: levels,
      requests_per_level: 8,
      input_tokens: 512,
      output_tokens: 64,
      shared_prefix: false,
    },
    status: 'completed',
    results_json: {
      levels: levels.map((concurrency) => ({
        concurrency,
        requests: 8,
        succeeded: 8,
        failed: 0,
        errors: [],
        wall_seconds: 10,
        ttft_ms: { p50: 80, p95: 120 },
        latency_ms: { p50: 1500, p95: 1700 },
        decode_tok_s_per_stream: 41.5,
        output_tok_s_total: total * concurrency,
        prompt_tokens_mean: 498,
        completion_tokens_mean: 64,
        speedup_vs_1: concurrency,
      })),
    },
    error_message: null,
    failure: null,
    started_at: '2026-10-01T10:05:00Z',
    finished_at: '2026-10-01T10:06:00Z',
    created_at: '2026-10-01T10:05:00Z',
  } as InferenceBenchmark
}

function mount() {
  renderWithProviders(<InferenceBenchmarks session={SESSION} />)
}

function level(value: number): HTMLElement {
  return within(screen.getByRole('group')).getByRole('button', { name: String(value) })
}

describe('Capacity measurement', () => {
  beforeEach(() => {
    signInAsResearcher()
    useToastStore.setState({ toasts: [] })
    // `unstubAllGlobals` also removes the ResizeObserver mock from the setup;
    // the result chart (ResponsiveContainer) needs it.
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

  it('levels, request count, token lengths and the shared prefix go into the body', async () => {
    const { calls } = stubApi({
      '/v1/inference/benchmarks': [],
      'POST /v1/inference/sessions/sess-1/benchmarks': benchmark('bench-new', [1, 2, 4], 30),
    })
    mount()
    expect(await screen.findByText(t('inference.benchmark.empty'))).toBeInTheDocument()
    expect(level(8)).toHaveAttribute('aria-pressed', 'true')
    await userEvent.click(level(8))
    await userEvent.click(level(2))
    expect(level(8)).toHaveAttribute('aria-pressed', 'false')
    expect(level(2)).toHaveAttribute('aria-pressed', 'true')
    fireEvent.change(screen.getByRole('spinbutton', { name: t('inference.benchmark.requests') }), {
      target: { value: '32' },
    })
    fireEvent.change(
      screen.getByRole('spinbutton', { name: t('inference.benchmark.inputTokens') }),
      { target: { value: '1024' } },
    )
    fireEvent.change(
      screen.getByRole('spinbutton', { name: t('inference.benchmark.outputTokens') }),
      { target: { value: '256' } },
    )
    await userEvent.click(
      screen.getByRole('switch', { name: new RegExp(`^${t('inference.benchmark.sharedPrefix')}`) }),
    )
    await userEvent.click(screen.getByRole('button', { name: t('inference.benchmark.start') }))
    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        tone: 'ok',
        title: t('inference.benchmark.started'),
      }),
    )
    expect(calls.find((call) => call.method === 'POST')?.body).toEqual({
      concurrency_levels: [1, 2, 4],
      requests_per_level: 32,
      input_tokens: 1024,
      output_tokens: 256,
      shared_prefix: true,
    })
  })

  it('a length beyond the context or no selected level locks the measurement', async () => {
    stubApi({ '/v1/inference/benchmarks': [] })
    mount()
    const start = await screen.findByRole('button', { name: t('inference.benchmark.start') })
    fireEvent.change(
      screen.getByRole('spinbutton', { name: t('inference.benchmark.inputTokens') }),
      { target: { value: '2000' } },
    )
    expect(screen.getByText(t('inference.benchmark.tooLong', { max: '2,048' }))).toBeInTheDocument()
    expect(start).toBeDisabled()
    fireEvent.change(
      screen.getByRole('spinbutton', { name: t('inference.benchmark.inputTokens') }),
      { target: { value: '512' } },
    )
    expect(start).toBeEnabled()
    for (const value of [1, 4, 8]) await userEvent.click(level(value))
    expect(start).toBeDisabled()
  })

  it('if the server rejects, the reason is written in the panel', async () => {
    stubApi({
      '/v1/inference/benchmarks': [],
      'POST /v1/inference/sessions/sess-1/benchmarks': apiError(
        409,
        'benchmark_session_busy',
        'Oturumda baska bir olcum suruyor.',
      ),
    })
    mount()
    await userEvent.click(
      await screen.findByRole('button', { name: t('inference.benchmark.start') }),
    )
    expect(await screen.findByText('Oturumda baska bir olcum suruyor.')).toBeInTheDocument()
    expect(useToastStore.getState().toasts).toHaveLength(0)
  })

  it('the result of a measurement chosen from history is shown', async () => {
    stubApi({
      '/v1/inference/benchmarks': [
        benchmark('bench-a', [1, 4], 10),
        benchmark('bench-b', [1, 16], 20),
      ],
    })
    mount()
    const history = await screen.findAllByRole('button', {
      name: new RegExp(t('inference.benchmark.statuses.completed')),
    })
    expect(history).toHaveLength(2)
    // The first row is selected by default.
    expect(history[0]).toHaveAttribute('aria-current', 'true')
    expect(within(screen.getByTestId('benchmark-result')).getByText('40.0')).toBeInTheDocument()
    await userEvent.click(history[1]!)
    expect(history[1]).toHaveAttribute('aria-current', 'true')
    expect(within(screen.getByTestId('benchmark-result')).getByText('320.0')).toBeInTheDocument()
  })
})

describe('Capacity measurement chart tooltip', () => {
  it('writes the concurrency label and total throughput in the UI language', () => {
    const t = (key: string) => i18n.t(key)
    const tooltip = throughputTooltip(t)
    expect(tooltip.label('8')).toBe(`${t('inference.benchmark.columns.concurrency')}: 8`)
    expect(tooltip.value(1234.56)).toEqual([
      `${formatDecimal(1234.56, 1)} ${t('inference.benchmark.chartUnit')}`,
      t('inference.benchmark.columns.total'),
    ])
  })
})
