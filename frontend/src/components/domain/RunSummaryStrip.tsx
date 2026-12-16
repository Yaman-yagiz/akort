import { useTranslation } from 'react-i18next'
import { Badge } from '@/components/ui'
import { useRunEvidence } from '@/hooks/queries'
import { formatDecimal } from '@/lib/format'
import type { ResourceUsage, Uuid } from '@/lib/types'

/**
 * Bitmis bir kosunun hukumleri, tek satirda ve sekmelerin USTUNDE.
 *
 * Tekrarlanabilirlik, on-ucus kalibrasyonu ve enerji uc ayri sekmede
 * duruyordu; kullanici bir kosunun "saglam" olup olmadigini anlamak icin
 * uc yere bakmak zorundaydi. Ayrintilar Kanit sekmesinde kalir; burada
 * yalnizca hukum durur.
 */
export function RunSummaryStrip({ runId, usage }: { runId: Uuid; usage?: ResourceUsage }) {
  const { t } = useTranslation()
  const { data } = useRunEvidence(runId)
  const verdict = data?.environment?.reproducibility.verdict
  const calibration = data?.vram_calibration
  const energy = (usage?.energy ?? {}) as { measured?: boolean; kwh?: number | null }

  return (
    <div className="flex flex-wrap items-center gap-2 text-2xs" data-testid="run-summary">
      <span className="label-caps">{t('runDetail.summary')}</span>
      {verdict && (
        <Badge
          tone={verdict === 'reproducible' ? 'ok' : verdict === 'best_effort' ? 'warn' : 'danger'}
        >
          {t(`evidence.verdict.${verdict}`)}
        </Badge>
      )}
      {calibration &&
        (calibration.measured ? (
          <Badge tone={calibration.within_tolerance ? 'ok' : 'warn'}>
            {t('runDetail.vram')}{' '}
            {calibration.within_tolerance ? t('runDetail.onTarget') : t('runDetail.offTarget')}
          </Badge>
        ) : (
          <Badge tone="neutral">
            {t('runDetail.vram')} {t('runDetail.notMeasured')}
          </Badge>
        ))}
      <Badge tone={energy.measured ? 'ok' : 'neutral'}>
        {t('runDetail.energy')}{' '}
        {energy.measured && energy.kwh != null
          ? `${formatDecimal(energy.kwh, energy.kwh < 0.1 ? 3 : 2)} kWh`
          : t('runDetail.notMeasured')}
      </Badge>
    </div>
  )
}
