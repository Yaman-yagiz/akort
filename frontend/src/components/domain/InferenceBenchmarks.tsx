import { Gauge, Play } from 'lucide-react'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { FailureDetails } from '@/components/domain/FailureDetails'
import {
  Alert,
  Badge,
  Button,
  EmptyState,
  Field,
  NumberField,
  Panel,
  PanelBody,
  PanelHeader,
  Switch,
  toast,
} from '@/components/ui'
import { useCreateInferenceBenchmark, useInferenceBenchmarks } from '@/hooks/queries'
import { ApiError } from '@/lib/api'
import { throughputTooltip } from '@/lib/benchmarkChart'
import { formatDateTime, formatDecimal, formatNumber } from '@/lib/format'
import { cn } from '@/lib/utils'
import type {
  BenchmarkLevel,
  InferenceBenchmark,
  InferenceBenchmarkConfig,
  InferenceSession,
} from '@/lib/types'
import { useAuthStore } from '@/store/auth'

/** Levels the server accepts (`BENCHMARK_LEVELS`). */
const BENCHMARK_LEVELS = [1, 2, 4, 8, 16, 32, 64] as const

const DEFAULT_CONFIG: InferenceBenchmarkConfig = {
  concurrency_levels: [1, 4, 8],
  requests_per_level: 16,
  input_tokens: 512,
  output_tokens: 128,
  shared_prefix: false,
}

function statusTone(status: InferenceBenchmark['status']) {
  if (status === 'completed') return 'ok' as const
  if (status === 'failed') return 'danger' as const
  if (status === 'running') return 'signal' as const
  return 'neutral' as const
}

/**
 * Capacity benchmark (DGX Spark guide Phase 5): how does the TOTAL throughput
 * change as concurrency grows? The benchmark runs in the worker; the numbers
 * come from the engine's `usage` field. Each level is saved when it finishes,
 * so the table fills level by level.
 */
export function InferenceBenchmarks({ session }: { session: InferenceSession }) {
  const { t } = useTranslation()
  const ready = session.status === 'ready'
  // Starting a benchmark requires `inference:run`; everyone can see the results.
  const canRun = useAuthStore((state) => state.can('inference:run', session.project_id))
  const { data } = useInferenceBenchmarks(session.project_id, session.id)
  const rows = Array.isArray(data) ? data : []
  const create = useCreateInferenceBenchmark(session.id)
  const [config, setConfig] = useState<InferenceBenchmarkConfig>(DEFAULT_CONFIG)
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const running = rows.some((row) => row.status === 'queued' || row.status === 'running')
  const selected = rows.find((row) => row.id === selectedId) ?? rows[0]
  const maxLen = session.config_json?.max_model_len ?? 4096
  const tooLong = config.input_tokens + config.output_tokens > maxLen

  function toggleLevel(level: number) {
    setConfig((current) => {
      const has = current.concurrency_levels.includes(level)
      const next = has
        ? current.concurrency_levels.filter((value) => value !== level)
        : [...current.concurrency_levels, level].sort((a, b) => a - b)
      return { ...current, concurrency_levels: next }
    })
  }

  async function start() {
    setError(null)
    try {
      const created = await create.mutateAsync(config)
      setSelectedId(created.id)
      toast('ok', t('inference.benchmark.started'))
    } catch (exception) {
      setError(exception instanceof ApiError ? exception.message : t('errors.unknown'))
    }
  }

  return (
    <div className="space-y-4">
      <Panel>
        <PanelHeader
          title={t('inference.benchmark.title')}
          description={t('inference.benchmark.description')}
        />
        <PanelBody className="space-y-3">
          {session.engine === 'transformers' && (
            <Alert tone="info">{t('inference.benchmark.transformersNote')}</Alert>
          )}
          {error && <Alert tone="danger">{error}</Alert>}
          <Field label={t('inference.benchmark.levels')}>
            <div className="flex flex-wrap gap-1.5" role="group">
              {BENCHMARK_LEVELS.map((level) => {
                const active = config.concurrency_levels.includes(level)
                return (
                  <button
                    key={level}
                    type="button"
                    aria-pressed={active}
                    onClick={() => toggleLevel(level)}
                    className={cn(
                      'min-w-9 rounded-panel border px-2.5 py-1 font-mono text-xs transition-colors',
                      active
                        ? 'border-signal bg-signal/10 text-ink'
                        : 'border-line text-ink-muted hover:border-line-strong',
                    )}
                  >
                    {level}
                  </button>
                )
              })}
            </div>
          </Field>
          <div className="grid gap-3 sm:grid-cols-3">
            <Field label={t('inference.benchmark.requests')}>
              <NumberField
                value={config.requests_per_level}
                onValueChange={(value) => setConfig({ ...config, requests_per_level: value })}
                min={1}
                max={256}
                aria-label={t('inference.benchmark.requests')}
              />
            </Field>
            <Field label={t('inference.benchmark.inputTokens')}>
              <NumberField
                value={config.input_tokens}
                onValueChange={(value) => setConfig({ ...config, input_tokens: value })}
                min={16}
                max={131_072}
                step={128}
                aria-label={t('inference.benchmark.inputTokens')}
              />
            </Field>
            <Field label={t('inference.benchmark.outputTokens')}>
              <NumberField
                value={config.output_tokens}
                onValueChange={(value) => setConfig({ ...config, output_tokens: value })}
                min={1}
                max={8192}
                step={32}
                aria-label={t('inference.benchmark.outputTokens')}
              />
            </Field>
          </div>
          <Switch
            checked={config.shared_prefix}
            onChange={(event) => setConfig({ ...config, shared_prefix: event.target.checked })}
            label={t('inference.benchmark.sharedPrefix')}
            description={t('inference.benchmark.sharedPrefixHint')}
          />
          {tooLong && (
            <Alert tone="warn">
              {t('inference.benchmark.tooLong', { max: formatNumber(maxLen) })}
            </Alert>
          )}
          {canRun && (
            <Button
              variant="primary"
              disabled={!ready || running || tooLong || config.concurrency_levels.length === 0}
              loading={create.isPending}
              onClick={() => void start()}
            >
              <Play className="h-3.5 w-3.5" aria-hidden />
              {running ? t('inference.benchmark.running') : t('inference.benchmark.start')}
            </Button>
          )}
        </PanelBody>
      </Panel>

      <Panel>
        <PanelHeader title={t('inference.benchmark.history')} />
        {rows.length === 0 ? (
          <EmptyState icon={Gauge} title={t('inference.benchmark.empty')} />
        ) : (
          <ul className="divide-y divide-line/60">
            {rows.map((row) => (
              <li key={row.id}>
                <button
                  type="button"
                  onClick={() => setSelectedId(row.id)}
                  aria-current={selected?.id === row.id}
                  className={cn(
                    'flex w-full flex-wrap items-center gap-2 px-4 py-2 text-left text-xs hover:bg-surface-sunken',
                    selected?.id === row.id && 'bg-signal/8',
                  )}
                >
                  <Badge tone={statusTone(row.status)}>
                    {t(`inference.benchmark.statuses.${row.status}` as never)}
                  </Badge>
                  <span className="font-mono text-2xs text-ink-muted">
                    {t('inference.benchmark.config', {
                      levels: row.config_json.concurrency_levels.join('/'),
                      requests: row.config_json.requests_per_level,
                      input: row.config_json.input_tokens,
                      output: row.config_json.output_tokens,
                    })}
                  </span>
                  <span className="ml-auto text-2xs text-ink-faint">
                    {formatDateTime(row.created_at)}
                  </span>
                </button>
              </li>
            ))}
          </ul>
        )}
      </Panel>

      {selected && <BenchmarkResult benchmark={selected} />}
    </div>
  )
}

function percentilePair(value: { p50: number | null; p95: number | null }): string {
  return `${formatNumber(value.p50 === null ? null : Math.round(value.p50))} / ${formatNumber(
    value.p95 === null ? null : Math.round(value.p95),
  )}`
}

export function BenchmarkResult({ benchmark }: { benchmark: InferenceBenchmark }) {
  const { t } = useTranslation()
  const levels = benchmark.results_json?.levels ?? []
  return (
    <Panel data-testid="benchmark-result">
      <PanelHeader
        title={t('inference.benchmark.result')}
        description={
          levels[0]?.prompt_tokens_mean
            ? t('inference.benchmark.measuredTokens', {
                tokens: formatNumber(Math.round(levels[0].prompt_tokens_mean)),
              })
            : undefined
        }
      />
      <PanelBody className="space-y-4">
        {benchmark.status === 'failed' && (
          <Alert tone="danger">
            <FailureDetails failure={benchmark.failure} errorMessage={benchmark.error_message} />
          </Alert>
        )}
        {levels.length > 0 && <ThroughputChart levels={levels} />}
        {levels.length > 0 && (
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-line">
                  {(
                    [
                      'concurrency',
                      'succeeded',
                      'ttft',
                      'latency',
                      'decode',
                      'total',
                      'speedup',
                    ] as const
                  ).map((key) => (
                    <th
                      key={key}
                      className={cn(
                        'label-caps px-3 py-2',
                        key === 'concurrency' ? 'text-left' : 'text-right',
                      )}
                    >
                      {t(`inference.benchmark.columns.${key}`)}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {levels.map((level) => (
                  <LevelRow key={level.concurrency} level={level} />
                ))}
              </tbody>
            </table>
          </div>
        )}
        {levels.some((level) => level.errors.length > 0) && (
          <div className="space-y-1">
            <p className="label-caps">{t('inference.benchmark.errors')}</p>
            {levels
              .filter((level) => level.errors.length > 0)
              .map((level) => (
                <p key={level.concurrency} className="font-mono text-2xs text-danger">
                  {level.concurrency}: {level.errors[0]}
                </p>
              ))}
          </div>
        )}
      </PanelBody>
    </Panel>
  )
}

function LevelRow({ level }: { level: BenchmarkLevel }) {
  const cell = 'px-3 py-2 text-right font-mono'
  return (
    <tr className="border-b border-line/60 last:border-0">
      <td className="px-3 py-2 font-mono text-ink">{level.concurrency}</td>
      <td className={cn(cell, level.failed > 0 ? 'text-danger' : 'text-ink-muted')}>
        {level.succeeded}/{level.requests}
      </td>
      <td className={cn(cell, 'text-ink-muted')}>{percentilePair(level.ttft_ms)}</td>
      <td className={cn(cell, 'text-ink-muted')}>{percentilePair(level.latency_ms)}</td>
      <td className={cn(cell, 'text-ink-muted')}>
        {formatDecimal(level.decode_tok_s_per_stream, 1)}
      </td>
      <td className={cn(cell, 'text-ink')}>{formatDecimal(level.output_tok_s_total, 1)}</td>
      <td className={cn(cell, 'text-ink-muted')}>
        {level.speedup_vs_1 === null ? '—' : `${formatDecimal(level.speedup_vs_1, 2)}×`}
      </td>
    </tr>
  )
}

/**
 * Total output throughput (tokens/s) - concurrency. Single series: no legend,
 * the title names the series. The same numbers are in the table (table view).
 */
function ThroughputChart({ levels }: { levels: BenchmarkLevel[] }) {
  const { t } = useTranslation()
  const tooltip = throughputTooltip(t)
  const rows = levels.map((level) => ({
    label: String(level.concurrency),
    // An unmeasured level is not drawn as a bar (0 looked like a measurement).
    total: level.output_tok_s_total ?? null,
    speedup: level.speedup_vs_1,
  }))
  return (
    <figure>
      <figcaption className="label-caps mb-2">{t('inference.benchmark.chartTitle')}</figcaption>
      <ResponsiveContainer width="100%" height={200}>
        <BarChart data={rows} margin={{ top: 8, right: 8, bottom: 0, left: -8 }}>
          <CartesianGrid stroke="hsl(var(--line))" strokeDasharray="2 4" vertical={false} />
          <XAxis
            dataKey="label"
            stroke="hsl(var(--ink-faint))"
            tick={{ fontSize: 10 }}
            tickLine={false}
            axisLine={{ stroke: 'hsl(var(--line))' }}
          />
          <YAxis
            stroke="hsl(var(--ink-faint))"
            tick={{ fontSize: 10 }}
            tickLine={false}
            axisLine={false}
            width={48}
          />
          <Tooltip
            cursor={{ fill: 'hsl(var(--surface-raised))' }}
            contentStyle={{
              background: 'hsl(var(--surface-raised))',
              border: '1px solid hsl(var(--line))',
              borderRadius: 8,
              fontSize: 12,
              color: 'hsl(var(--ink))',
            }}
            labelFormatter={tooltip.label}
            formatter={tooltip.value}
          />
          <Bar
            dataKey="total"
            fill="hsl(var(--data))"
            radius={[4, 4, 0, 0]}
            maxBarSize={36}
            isAnimationActive={false}
          />
        </BarChart>
      </ResponsiveContainer>
    </figure>
  )
}
