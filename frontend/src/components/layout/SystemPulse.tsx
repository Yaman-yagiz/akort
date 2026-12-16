import { useTranslation } from 'react-i18next'
import { Progress } from '@/components/ui'
import { useNavPulse } from '@/hooks/insights'
import { formatPercentPoints, formatRelative, formatVram } from '@/lib/format'
import { isTelemetryStale } from '@/lib/telemetry'
import { useUiStore } from '@/store/ui'

/**
 * Sidebar alt kismindaki canli GPU / disk / kuyruk nabzi.
 *
 * Eskiden her 10 saniyede tam altyapi ozetini cekiyordu (dugumler,
 * telemetri, host ajani, kuyruk listesi). Artik menu rozetleriyle ayni
 * hafif yaniti kullanir: sayfa basina tek yoklama.
 */
export function SystemPulse() {
  const { t } = useTranslation()
  const projectId = useUiStore((state) => state.activeProjectId)
  const { data } = useNavPulse(projectId)
  if (!data) return null

  // Is bittikten sonra kalan son ornek "simdi" gibi gosterilmez.
  const vram = data.vram && !isTelemetryStale(data.vram.ts) ? data.vram : null
  const staleTitle =
    data.vram && !vram
      ? t('infrastructure.telemetryStale', { ago: formatRelative(data.vram.ts) })
      : undefined
  const vramRatio = vram ? vram.used_mb / Math.max(1, vram.total_mb) : 0
  const diskRatio = data.disk.used_percent / 100

  return (
    <div className="space-y-2.5">
      <div className="space-y-1">
        <div className="flex items-center justify-between text-2xs">
          <span className="text-ink-faint">
            {data.vram?.unified_memory
              ? t('infrastructure.unifiedMemoryUsed')
              : t('infrastructure.vram')}
          </span>
          <span className="font-mono text-ink-muted" title={staleTitle}>
            {vram ? formatVram(vram.used_mb) : '—'}
          </span>
        </div>
        <Progress
          value={vramRatio * 100}
          tone={vramRatio > 0.9 ? 'danger' : vramRatio > 0.75 ? 'warn' : 'signal'}
        />
      </div>

      <div className="space-y-1">
        <div className="flex items-center justify-between text-2xs">
          <span className="text-ink-faint">{t('infrastructure.disk')}</span>
          <span className="font-mono text-ink-muted">
            {formatPercentPoints(data.disk.used_percent, 0)}
          </span>
        </div>
        <Progress
          value={diskRatio * 100}
          tone={data.disk.over_threshold ? 'danger' : diskRatio > 0.7 ? 'warn' : 'data'}
        />
      </div>

      {/* Kuyruk VERITABANINDAN sayilir (egitim + export); broker sayaci is
          alinir alinmaz sifira dustugu icin kullanilmaz. */}
      <div className="flex items-center justify-between text-2xs">
        <span className="text-ink-faint">{t('infrastructure.queueLength')}</span>
        <span className="font-mono text-ink-muted">{data.queue_length}</span>
      </div>
    </div>
  )
}
