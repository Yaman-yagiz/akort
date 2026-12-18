import { useMemo } from 'react'
import { useTranslation } from 'react-i18next'
import { Link } from 'react-router-dom'
import { type ChartSeries } from '@/components/charts/MetricChart'
import { Alert } from '@/components/ui/feedback'
import { detectOverfit } from '@/lib/overfit'

/** Guide section: "Dogrulama kaybi yukseliyor (asiri ogrenme)". */
export const OVERFIT_GUIDE_PATH =
  '/app/docs/egitim-parametreleri#dogrulama-kaybi-yukseliyor-asiri-ogrenme'

const loss = (value: number) => value.toFixed(4)

/**
 * Warns when the training loss falls while the validation loss keeps failing to improve.
 * Also shown while the run is in progress, so the user can step in early.
 */
export function OverfitAlert({
  series,
  earlyStoppingPatience,
}: {
  series: ChartSeries[]
  earlyStoppingPatience: number
}) {
  const { t } = useTranslation()
  const signal = useMemo(() => {
    const points = (key: string) => series.find((item) => item.key === key)?.points ?? []
    return detectOverfit(points('eval/loss'), points('train/loss'))
  }, [series])
  if (!signal) return null
  return (
    <Alert
      tone="warn"
      title={t('training.overfit.title')}
      actions={
        <Link to={OVERFIT_GUIDE_PATH} className="text-xs font-medium text-signal hover:underline">
          {t('training.overfit.guide')}
        </Link>
      }
    >
      <p>
        {t('training.overfit.body', {
          best: loss(signal.bestValue),
          bestStep: signal.bestStep,
          count: signal.evaluationsSinceBest,
          latest: loss(signal.latestValue),
          latestStep: signal.latestStep,
          trainBefore: loss(signal.trainBefore),
          trainNow: loss(signal.trainNow),
        })}
      </p>
      <p>
        {earlyStoppingPatience > 0
          ? t('training.overfit.earlyStopOn')
          : t('training.overfit.advice', { bestStep: signal.bestStep })}
      </p>
    </Alert>
  )
}
