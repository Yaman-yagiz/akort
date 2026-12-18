import { useTranslation } from 'react-i18next'
import { Progress } from '@/components/ui'
import { useNavPulse } from '@/hooks/insights'
import { formatPercentPoints, formatRelative, formatVram } from '@/lib/format'
import { isTelemetryStale } from '@/lib/telemetry'
import { useUiStore } from '@/store/ui'

/**
 * Live GPU / disk / queue pulse at the bottom of the sidebar.
 *
 * It used to fetch the full infrastructure summary every 10 seconds (nodes,
 * telemetry, host agent, queue list). It now uses the same light response
 * as the menu badges: one poll per page.
 */
export function SystemPulse() {
  const { t } = useTranslation()
  const projectId = useUiStore((state) => state.activeProjectId)
  const { data } = useNavPulse(projectId)
  if (!data) return null

  // The last sample left after a job finishes is not shown as "now".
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

      {/* The queue is counted from the DATABASE (training + export); the broker counter
          is not used because it drops to zero as soon as a job is picked up. */}
      <div className="flex items-center justify-between text-2xs">
        <span className="text-ink-faint">{t('infrastructure.queueLength')}</span>
        <span className="font-mono text-ink-muted">{data.queue_length}</span>
      </div>
    </div>
  )
}
