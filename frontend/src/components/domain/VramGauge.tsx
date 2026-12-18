import { useTranslation } from 'react-i18next'
import { Alert, Badge, Button } from '@/components/ui'
import { formatVram } from '@/lib/format'
import { vramSuggestionText } from '@/lib/serverText'
import { cn } from '@/lib/utils'
import type { VramEstimate } from '@/lib/types'

const ZONE_STYLES = {
  green: { bar: 'bg-ok', text: 'text-ok', tone: 'ok' as const },
  yellow: { bar: 'bg-warn', text: 'text-warn', tone: 'warn' as const },
  red: { bar: 'bg-danger', text: 'text-danger', tone: 'danger' as const },
}

/**
 * VRAM preflight gauge (Section 8.1).
 * Updated live on every change while the user fills in the form.
 */
export function VramGauge({
  estimate,
  onApplySuggestion,
  className,
}: {
  estimate: VramEstimate
  /** The suggestion's config patch; a single field if the server sent no `fix`. */
  onApplySuggestion?: (changes: Record<string, unknown>) => void
  className?: string
}) {
  const { t } = useTranslation()
  const zone = estimate.zone ?? 'green'
  const style = ZONE_STYLES[zone]
  const total = estimate.total_mb ?? 0
  const capacity = estimate.capacity_mb ?? 1
  const ratio = Math.min(1.35, total / capacity)
  const breakdown = estimate.breakdown ?? {}

  // Labels in the UI language; they used to be fixed ASCII Turkish.
  const segments = (
    [
      { key: 'model_weights_mb', color: 'bg-signal' },
      { key: 'activations_mb', color: 'bg-data' },
      { key: 'optimizer_state_mb', color: 'bg-info' },
      { key: 'gradients_mb', color: 'bg-warn' },
      { key: 'lora_params_mb', color: 'bg-ok' },
      { key: 'overhead_mb', color: 'bg-line-strong' },
    ] as const
  )
    .map((segment) => ({ ...segment, label: t(`training.vramParts.${segment.key}`) }))
    .filter((segment) => (breakdown[segment.key] ?? 0) > 0)

  return (
    <div className={cn('space-y-3', className)}>
      <div className="flex items-baseline justify-between gap-3">
        <div>
          <p className="label-caps">{t('training.estimatedVram')}</p>
          <p className={cn('metric-value', style.text)}>{formatVram(total)}</p>
        </div>
        <div className="text-right">
          <p className="label-caps">{t('training.capacity')}</p>
          <p className="font-mono text-sm text-ink-muted">{formatVram(capacity)}</p>
        </div>
      </div>

      <div>
        <div className="relative h-3 overflow-hidden rounded-full bg-surface-sunken">
          <div
            className={cn('h-full transition-[width] duration-300', style.bar)}
            style={{ width: `${Math.min(100, ratio * 100)}%` }}
          />
          {/* 85% yellow zone boundary line */}
          <div className="absolute inset-y-0 left-[85%] w-px bg-line-strong" aria-hidden />
        </div>
        <div className="mt-1.5 flex items-center justify-between">
          <Badge tone={style.tone}>{t(`training.vramZone.${zone}`)}</Badge>
          <span className="font-mono text-2xs text-ink-faint">
            {Math.round((estimate.utilization ?? 0) * 100)}% ·{' '}
            {t(
              `training.vramMethod.${estimate.method === 'calibrated' ? 'calibrated' : 'analytic'}`,
            )}
          </span>
        </div>
      </div>

      {typeof estimate.host_ram_mb === 'number' && (
        <p className="text-2xs text-ink-faint" title={t('training.hostRamEstimateHint')}>
          {t('training.hostRamEstimate', { value: formatVram(estimate.host_ram_mb) })}
        </p>
      )}

      {segments.length > 0 && (
        <div className="space-y-1.5">
          <p className="label-caps">{t('training.vramBreakdown')}</p>
          <div className="flex h-2 overflow-hidden rounded-full">
            {segments.map((segment) => (
              <div
                key={segment.key}
                className={segment.color}
                style={{ width: `${((breakdown[segment.key] ?? 0) / total) * 100}%` }}
                title={`${segment.label}: ${formatVram(breakdown[segment.key])}`}
              />
            ))}
          </div>
          <div className="flex flex-wrap gap-x-3 gap-y-1">
            {segments.map((segment) => (
              <span key={segment.key} className="flex items-center gap-1 text-2xs text-ink-faint">
                <span className={cn('h-2 w-2 rounded-xs', segment.color)} aria-hidden />
                {segment.label} {formatVram(breakdown[segment.key])}
              </span>
            ))}
          </div>
        </div>
      )}

      {(estimate.suggestions?.length ?? 0) > 0 && (
        <Alert tone={zone === 'red' ? 'danger' : 'warn'} title={t('training.suggestions')}>
          <ul className="space-y-1.5">
            {estimate.suggestions?.map((suggestion) => {
              const changes =
                suggestion.fix ??
                (suggestion.field && suggestion.value !== null
                  ? { [suggestion.field]: suggestion.value }
                  : null)
              return (
                <li key={suggestion.code} className="flex items-start justify-between gap-2">
                  <span>{vramSuggestionText(suggestion)}</span>
                  {onApplySuggestion && changes && (
                    <Button
                      size="sm"
                      variant="ghost"
                      className="shrink-0"
                      onClick={() => onApplySuggestion(changes)}
                    >
                      {t('training.applySuggestion')}
                    </Button>
                  )}
                </li>
              )
            })}
          </ul>
        </Alert>
      )}
    </div>
  )
}
