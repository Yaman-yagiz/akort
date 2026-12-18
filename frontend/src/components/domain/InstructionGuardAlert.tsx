import { useMemo } from 'react'
import { useTranslation } from 'react-i18next'
import { Link } from 'react-router-dom'
import { type ChartSeries } from '@/components/charts/MetricChart'
import { Alert } from '@/components/ui/feedback'
import {
  GUARD_DROP_FIELD,
  GUARD_FIELD,
  GUARD_METRIC,
  PROBE_COUNT,
  guardSignal,
} from '@/lib/instructionGuard'
import { guidePath } from '@/lib/guideSections'

/**
 * Result of the instruction-following guard: if the guard stopped training, at
 * which step and which checkpoint was restored; if it only measures, the drop itself.
 * Also shown while the run is in progress, so the user can step in early.
 */
export function InstructionGuardAlert({
  series,
  config,
}: {
  series: ChartSeries[]
  config: Record<string, unknown> | null | undefined
}) {
  const { t, i18n } = useTranslation()
  const mode = typeof config?.[GUARD_FIELD] === 'string' ? String(config[GUARD_FIELD]) : 'off'
  const maxDrop = Number(config?.[GUARD_DROP_FIELD] ?? 2)
  const signal = useMemo(
    () =>
      guardSignal(series.find((item) => item.key === GUARD_METRIC)?.points ?? [], mode, maxDrop),
    [series, mode, maxDrop],
  )
  if (!signal) return null
  const values = {
    latest: signal.latest,
    baseline: signal.baseline,
    total: PROBE_COUNT,
    step: signal.latestStep,
    floor: signal.floor,
  }
  return (
    <Alert
      tone="warn"
      title={
        signal.stoppedAt !== null
          ? t('training.instructionGuard.stoppedTitle')
          : t('training.instructionGuard.droppedTitle')
      }
      actions={
        <Link
          to={guidePath('instructionGuard', i18n.language)}
          className="text-xs font-medium text-signal hover:underline"
        >
          {t('training.instructionGuard.guide')}
        </Link>
      }
    >
      <p>{t('training.instructionGuard.body', values)}</p>
      <p>
        {signal.stoppedAt !== null
          ? signal.restoredStep !== null
            ? t('training.instructionGuard.restored', { step: signal.restoredStep })
            : t('training.instructionGuard.noGoodCheckpoint')
          : t('training.instructionGuard.advice')}
      </p>
    </Alert>
  )
}
