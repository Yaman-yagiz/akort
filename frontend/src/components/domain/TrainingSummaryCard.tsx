import { Code2, Play } from 'lucide-react'
import type { ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import { PreflightFixList, type ChecklistItem } from '@/components/domain/PreflightFixList'
import { VramGauge } from '@/components/domain/VramGauge'
import { Alert, Button, Panel, PanelBody, PanelHeader } from '@/components/ui'
import { formatDuration, formatNumber } from '@/lib/format'
import type { DurationEstimate, FixableIssue, TrainingPreflight } from '@/lib/trainingForm'

/**
 * Sticky summary of the new training form: the selections, estimated VRAM, steps
 * and duration, the preflight checklist and "Kuyruga al" (queue) (R5).
 *
 * The duration comes ONLY from measurement (R23): measured steps/s of past runs
 * on the same template + model + hardware. Without history, "olculmedi" (not
 * measured) and the reason are written instead of a number.
 */
export function TrainingSummaryCard({
  rows,
  preflight,
  vramExpected,
  onApplySuggestion,
  checklist,
  blocking,
  warnings,
  infos,
  onApplyFix,
  onJump,
  canSubmit,
  submitting,
  onSubmit,
  onGetCode,
}: {
  rows: Array<{ label: string; value: ReactNode }>
  preflight: TrainingPreflight | null
  /** Does the template produce a VRAM estimate (templates that need a base model). */
  vramExpected: boolean
  onApplySuggestion: (changes: Record<string, unknown>) => void
  checklist: ChecklistItem[]
  blocking: FixableIssue[]
  warnings: FixableIssue[]
  infos: FixableIssue[]
  onApplyFix: (fix: Record<string, unknown>) => void
  onJump?: (targetId: string) => void
  canSubmit: boolean
  submitting: boolean
  onSubmit: () => void
  onGetCode: () => void
}) {
  const { t } = useTranslation()
  const steps = preflight?.estimated_total_steps ?? null

  return (
    <Panel>
      <PanelHeader title={t('trainingForm.summary.title')} />
      <PanelBody className="space-y-3">
        <dl className="space-y-1 text-xs">
          {rows.map((row) => (
            <div key={row.label} className="flex items-baseline justify-between gap-3">
              <dt className="shrink-0 text-ink-faint">{row.label}</dt>
              <dd className="min-w-0 truncate text-right text-ink">{row.value}</dd>
            </div>
          ))}
        </dl>

        {preflight?.vram?.total_mb ? (
          <VramGauge estimate={preflight.vram} onApplySuggestion={onApplySuggestion} />
        ) : (
          <p className="text-2xs text-ink-faint">
            {vramExpected
              ? t('trainingForm.summary.vramPending')
              : t('trainingForm.summary.vramNotApplicable')}
          </p>
        )}

        <div className="grid grid-cols-2 gap-2">
          <div className="rounded-panel border border-line bg-surface-sunken px-3 py-2">
            <p className="label-caps">{t('trainingForm.summary.steps')}</p>
            <p className="font-mono text-sm text-ink">{steps ? formatNumber(steps) : '—'}</p>
          </div>
          <DurationTile estimate={preflight?.duration_estimate ?? null} />
        </div>
        <DurationNote estimate={preflight?.duration_estimate ?? null} />

        <PreflightFixList
          checklist={checklist}
          blocking={blocking}
          warnings={warnings}
          infos={infos}
          onApplyFix={onApplyFix}
          onJump={onJump}
        />
        {preflight?.can_queue && blocking.length === 0 && (
          <Alert tone="ok">{t('training.preflightOk')}</Alert>
        )}

        <Button
          variant="primary"
          className="w-full"
          disabled={!canSubmit}
          loading={submitting}
          onClick={onSubmit}
          aria-keyshortcuts="Control+Enter Meta+Enter"
        >
          <Play className="h-3.5 w-3.5" aria-hidden />
          {t('training.submit')}
        </Button>
        <div className="flex items-center justify-between gap-2">
          <Button size="sm" variant="ghost" onClick={onGetCode}>
            <Code2 className="h-3.5 w-3.5" aria-hidden />
            {t('trainingForm.summary.getCode')}
          </Button>
          <span className="hidden text-2xs text-ink-faint sm:inline">
            {t('trainingForm.summary.shortcut')}
          </span>
        </div>
      </PanelBody>
    </Panel>
  )
}

function DurationTile({ estimate }: { estimate: DurationEstimate | null }) {
  const { t } = useTranslation()
  const measured = Boolean(estimate?.measured && estimate.seconds_p50 !== undefined)
  return (
    <div className="rounded-panel border border-line bg-surface-sunken px-3 py-2">
      <p className="label-caps">{t('trainingForm.summary.duration')}</p>
      <p
        className={measured ? 'font-mono text-sm text-ink' : 'text-xs text-ink-muted'}
        data-testid="duration-estimate"
      >
        {measured
          ? `≈ ${formatDuration(estimate!.seconds_p50)}`
          : t('trainingForm.summary.notMeasured')}
      </p>
    </div>
  )
}

function DurationNote({ estimate }: { estimate: DurationEstimate | null }) {
  const { t, i18n } = useTranslation()
  if (!estimate) return null
  if (!estimate.measured) {
    const key = `trainingForm.summary.reasons.${estimate.reason ?? 'no_history'}`
    return (
      <p className="text-2xs leading-relaxed text-ink-faint">
        {i18n.exists(key) ? t(key as never) : t('trainingForm.summary.reasons.no_history')}
      </p>
    )
  }
  return (
    <p className="text-2xs leading-relaxed text-ink-faint">
      {t('trainingForm.summary.durationRange', {
        low: formatDuration(estimate.seconds_low),
        high: formatDuration(estimate.seconds_high),
      })}{' '}
      · {t('trainingForm.summary.durationBasis', { count: estimate.n })}
      {estimate.overhead_seconds
        ? ` · ${t('trainingForm.summary.durationOverhead', {
            overhead: formatDuration(estimate.overhead_seconds),
          })}`
        : ''}
      {estimate.config_matched === false && ` ${t('trainingForm.summary.durationScaled')}`}
    </p>
  )
}
