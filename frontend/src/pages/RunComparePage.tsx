import { ArrowLeft } from 'lucide-react'
import { useMemo, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Link, useSearchParams } from 'react-router-dom'
import { useQueries } from '@tanstack/react-query'
import { MetricChart, seriesColor, type ChartSeries } from '@/components/charts/MetricChart'
import { MockBadge } from '@/components/domain/StatusBadge'
import { PageError } from '@/components/domain/PageError'
import { RunPicker } from '@/components/domain/RunPicker'
import { PageBody, PageHeader } from '@/components/layout/AppShell'
import {
  Alert,
  Badge,
  Button,
  Code,
  CollapsiblePanel,
  EmptyState,
  LoadingPanel,
  Panel,
  PanelBody,
  PanelHeader,
  Switch,
} from '@/components/ui'
import { ComparisonVerdicts } from '@/components/domain/ComparisonVerdicts'
import { useRunComparison } from '@/hooks/queries'
import { api } from '@/lib/api'
import { formatDecimal, formatDuration, formatVram } from '@/lib/format'
import { isSystemMetric } from '@/lib/metrics'
import { cn } from '@/lib/utils'
import type { JobDetail, MetricSeries } from '@/lib/types'

interface RunBundle {
  job: JobDetail
  metrics: MetricSeries[]
  samples: { samples: Array<{ step: number; prompt: string; output: string }> }
}

async function loadBundle(jobId: string): Promise<RunBundle> {
  const job = await api.get<JobDetail>(`/v1/training/jobs/${jobId}`)
  const runId = job.run?.id
  const [metrics, samples] = await Promise.all([
    runId ? api.get<MetricSeries[]>(`/v1/runs/${runId}/metrics`) : Promise.resolve([]),
    runId
      ? api.get<{ samples: Array<{ step: number; prompt: string; output: string }> }>(
          `/v1/runs/${runId}/samples`,
        )
      : Promise.resolve({ samples: [] }),
  ])
  return { job, metrics, samples }
}

export default function RunComparePage() {
  const { t } = useTranslation()
  const [params, setParams] = useSearchParams()
  const jobIds = (params.get('jobs') ?? '').split(',').filter(Boolean).slice(0, 5)
  // The reference run lives in the URL: when the link is shared, the comparison
  // opens with the same reference.
  const baseline = params.get('baseline')
  const comparison = useRunComparison(jobIds, baseline)

  const results = useQueries({
    queries: jobIds.map((jobId) => ({
      queryKey: ['compare', jobId],
      queryFn: () => loadBundle(jobId),
    })),
  })

  const bundles = results.map((result) => result.data).filter(Boolean) as RunBundle[]
  const loading = results.some((result) => result.isLoading)

  const configDiff = useMemo(() => {
    if (bundles.length < 2) return []
    const keys = new Set<string>()
    bundles.forEach((bundle) => Object.keys(bundle.job.config_json).forEach((key) => keys.add(key)))
    return [...keys]
      .map((key) => {
        const values = bundles.map((bundle) => bundle.job.config_json[key])
        const serialized = values.map((value) => JSON.stringify(value))
        const different = new Set(serialized).size > 1
        return { key, values, different }
      })
      .sort((a, b) => Number(b.different) - Number(a.different) || a.key.localeCompare(b.key))
  }, [bundles])
  // "Only differences" is on by default (W&B "Diff only"): the 2 differing
  // ones among 30 parameters got lost.
  const [onlyDiff, setOnlyDiff] = useState(true)
  const identicalCount = configDiff.filter((row) => !row.different).length
  const visibleDiff = onlyDiff ? configDiff.filter((row) => row.different) : configDiff

  const splitWarning = useMemo(() => {
    const hashes = new Set(bundles.map((bundle) => String(bundle.job.dataset_version_id ?? 'none')))
    return hashes.size > 1
  }, [bundles])

  // System counters (duration, speed, FLOP, epoch) are separated from quality curves;
  // half of the 16 small charts used to be counters such as `runtime`, `total_flos`.
  const metricKeys = useMemo(() => {
    const keys = new Set<string>()
    bundles.forEach((bundle) => bundle.metrics.forEach((series) => keys.add(series.key)))
    const sorted = [...keys].sort()
    return {
      quality: sorted.filter((key) => !isSystemMetric(key)),
      system: sorted.filter((key) => isSystemMetric(key)),
    }
  }, [bundles])

  const finalKeys = useMemo(() => {
    const keys = [
      ...new Set(bundles.flatMap((b) => Object.keys(b.job.run?.final_metrics_json ?? {}))),
    ].sort()
    return {
      quality: keys.filter((key) => !isSystemMetric(key)),
      system: keys.filter((key) => isSystemMetric(key)),
    }
  }, [bundles])

  const sampleSteps = useMemo(() => {
    const steps = new Set<number>()
    bundles.forEach((bundle) => bundle.samples.samples.forEach((item) => steps.add(item.step)))
    return [...steps].sort((a, b) => a - b)
  }, [bundles])

  if (jobIds.length < 2) {
    // The empty state is not a dead end: pick from recent runs. When arriving with
    // a single run (from run details, "Karsilastir"), that run is preselected.
    return (
      <>
        <PageHeader title={t('training.compareTitle')} description={t('training.compareHint')} />
        <PageBody>
          <RunPicker
            initial={jobIds}
            onCompare={(ids) => {
              const next = new URLSearchParams(params)
              next.set('jobs', ids.join(','))
              next.delete('baseline')
              setParams(next)
            }}
          />
        </PageBody>
      </>
    )
  }
  if (loading) return <LoadingPanel rows={8} className="m-6" />
  if (bundles.length < 2) {
    const failed = results.find((result) => result.error)?.error
    return (
      <PageBody>
        {failed ? (
          <PageError error={failed} onRetry={() => results.forEach((r) => void r.refetch())} />
        ) : (
          <Panel>
            <EmptyState title={t('training.compareHint')} />
          </Panel>
        )}
      </PageBody>
    )
  }

  const chart = (key: string) => {
    const series: ChartSeries[] = bundles
      .map((bundle) => {
        const match = bundle.metrics.find((item) => item.key === key)
        if (!match) return null
        return {
          key: `${bundle.job.id}:${key}`,
          label: bundle.job.name,
          points: match.points.map((point) => ({ step: point.step, value: point.value })),
        }
      })
      .filter(Boolean) as ChartSeries[]
    if (series.length === 0) return null
    return (
      <Panel key={key}>
        <PanelHeader title={<Code>{key}</Code>} />
        <PanelBody>
          <MetricChart series={series} xLabel={t('training.step')} height={220} />
        </PanelBody>
      </Panel>
    )
  }

  const finalRows = (keys: string[]) =>
    keys.map((key) => (
      <tr key={key} className="border-b border-line/60">
        <td className="px-3 py-1.5 font-mono text-2xs text-ink-muted">{key}</td>
        {bundles.map((bundle) => (
          <td key={bundle.job.id} className="px-3 py-1.5 text-right font-mono text-2xs text-ink">
            {formatDecimal(bundle.job.run?.final_metrics_json?.[key], 5)}
          </td>
        ))}
      </tr>
    ))

  return (
    <>
      <PageHeader
        title={t('training.compareTitle')}
        description={t('insights.compare.runCount', { count: bundles.length })}
        actions={
          <Link to="/app/runs">
            <Button size="sm" variant="ghost">
              <ArrowLeft className="h-3.5 w-3.5" />
              {t('app.back')}
            </Button>
          </Link>
        }
      />
      <PageBody className="space-y-4">
        {splitWarning && <Alert tone="warn">{t('training.differentSplitWarning')}</Alert>}

        {comparison.error && !comparison.data && (
          <PageError error={comparison.error} onRetry={() => void comparison.refetch()} />
        )}
        {comparison.data && (
          <ComparisonVerdicts
            data={comparison.data}
            names={Object.fromEntries(bundles.map((bundle) => [bundle.job.id, bundle.job.name]))}
            onBaselineChange={(jobId) => {
              const next = new URLSearchParams(params)
              next.set('baseline', jobId)
              setParams(next, { replace: true })
            }}
          />
        )}

        <Panel>
          <PanelHeader title={t('app.details')} />
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <tbody>
                <tr className="border-b border-line">
                  <th className="label-caps px-3 py-2 text-left">{t('training.jobName')}</th>
                  {bundles.map((bundle, index) => (
                    <td key={bundle.job.id} className="px-3 py-2">
                      <div className="flex items-center gap-2">
                        <span
                          className="h-2.5 w-2.5 rounded-xs"
                          style={{ background: seriesColor(index) }}
                          aria-hidden
                        />
                        <Link
                          to={`/app/runs/${bundle.job.id}`}
                          className="text-ink hover:text-signal"
                        >
                          {bundle.job.name}
                        </Link>
                        {bundle.job.is_mock && <MockBadge />}
                      </div>
                    </td>
                  ))}
                </tr>
                <tr className="border-b border-line">
                  <th className="label-caps px-3 py-2 text-left">{t('training.duration')}</th>
                  {bundles.map((bundle) => (
                    <td key={bundle.job.id} className="px-3 py-2 font-mono text-xs text-ink-muted">
                      {formatDuration(bundle.job.run?.duration_seconds)}
                    </td>
                  ))}
                </tr>
                <tr>
                  <th className="label-caps px-3 py-2 text-left">{t('training.peakVram')}</th>
                  {bundles.map((bundle) => (
                    <td key={bundle.job.id} className="px-3 py-2 font-mono text-xs text-ink-muted">
                      {formatVram(bundle.job.run?.peak_vram_mb)}
                    </td>
                  ))}
                </tr>
              </tbody>
            </table>
          </div>
        </Panel>

        <Panel>
          <PanelHeader
            title={t('training.compareParams')}
            description={
              onlyDiff && identicalCount > 0
                ? t('insights.compare.identicalHidden', { count: identicalCount })
                : t('training.compareDifferent')
            }
            actions={
              <Switch
                checked={onlyDiff}
                onChange={(event) => setOnlyDiff(event.target.checked)}
                label={t('insights.compare.onlyDifferences')}
              />
            }
          />
          {visibleDiff.length === 0 ? (
            <p className="px-4 py-4 text-xs text-ink-faint">
              {t('insights.compare.noDifferences')}
            </p>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead>
                  <tr className="border-b border-line">
                    <th className="label-caps px-3 py-2 text-left">{t('training.config')}</th>
                    {bundles.map((bundle) => (
                      <th key={bundle.job.id} className="label-caps px-3 py-2 text-left">
                        {bundle.job.name}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {visibleDiff.map((row) => (
                    <tr
                      key={row.key}
                      className={cn('border-b border-line/60', row.different && 'bg-signal/5')}
                    >
                      <td className="px-3 py-1.5 font-mono text-2xs text-ink-muted">{row.key}</td>
                      {row.values.map((value, index) => (
                        <td
                          key={index}
                          className={cn(
                            'px-3 py-1.5 font-mono text-2xs',
                            row.different ? 'font-medium text-signal' : 'text-ink-faint',
                          )}
                        >
                          {JSON.stringify(value)}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Panel>

        {metricKeys.quality.length > 0 && (
          <section className="space-y-2" aria-label={t('insights.compare.curves')}>
            <p className="label-caps">{t('insights.compare.curves')}</p>
            <div className="grid gap-4 lg:grid-cols-2">{metricKeys.quality.map(chart)}</div>
          </section>
        )}

        {metricKeys.system.length > 0 && (
          <CollapsiblePanel
            title={`${t('insights.compare.systemMetrics')} (${metricKeys.system.length})`}
            description={t('insights.compare.systemMetricsHint')}
          >
            <PanelBody className="grid gap-4 lg:grid-cols-2">
              {metricKeys.system.map(chart)}
            </PanelBody>
          </CollapsiblePanel>
        )}

        {sampleSteps.length > 0 && (
          <Panel>
            <PanelHeader title={t('training.compareSamples')} />
            <PanelBody className="space-y-5">
              {sampleSteps.map((step) => (
                <div key={step}>
                  <Badge tone="outline">
                    {t('training.step')} {step}
                  </Badge>
                  <div
                    className="mt-2 grid gap-3"
                    style={{ gridTemplateColumns: `repeat(${bundles.length}, minmax(0, 1fr))` }}
                  >
                    {bundles.map((bundle) => {
                      const items = bundle.samples.samples.filter((item) => item.step === step)
                      return (
                        <div
                          key={bundle.job.id}
                          className="rounded-panel border border-line bg-surface-sunken p-3"
                        >
                          <p className="label-caps truncate">{bundle.job.name}</p>
                          {items.length === 0 ? (
                            <p className="mt-2 text-2xs text-ink-faint">{t('app.empty')}</p>
                          ) : (
                            items.slice(0, 2).map((item, index) => (
                              <div key={index} className="mt-2">
                                <p className="truncate text-2xs text-ink-faint">{item.prompt}</p>
                                <p className="mt-1 whitespace-pre-wrap font-mono text-2xs leading-relaxed text-ink">
                                  {item.output}
                                </p>
                              </div>
                            ))
                          )}
                        </div>
                      )
                    })}
                  </div>
                </div>
              ))}
            </PanelBody>
          </Panel>
        )}

        <Panel>
          <PanelHeader
            title={t('training.compareMetrics')}
            description={t('compare.trainingMetricsHint')}
          />
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-line">
                  <th className="label-caps px-3 py-2 text-left">{t('training.metrics')}</th>
                  {bundles.map((bundle) => (
                    <th key={bundle.job.id} className="label-caps px-3 py-2 text-right">
                      {bundle.job.name}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>{finalRows(finalKeys.quality)}</tbody>
            </table>
          </div>
          {finalKeys.system.length > 0 && (
            <details className="group border-t border-line">
              <summary className="cursor-pointer list-none px-3 py-2 text-xs text-ink-muted hover:text-ink">
                <span className="mr-1.5 inline-block text-ink-faint transition-transform group-open:rotate-90">
                  ›
                </span>
                {t('insights.compare.systemMetrics')} ({finalKeys.system.length})
              </summary>
              <div className="overflow-x-auto">
                <table className="w-full text-xs">
                  <tbody>{finalRows(finalKeys.system)}</tbody>
                </table>
              </div>
            </details>
          )}
        </Panel>
      </PageBody>
    </>
  )
}
