import { useTranslation } from 'react-i18next'
import { Alert, Panel, PanelBody, PanelHeader, Progress } from '@/components/ui'
import { useInferenceCapacity } from '@/hooks/queries'
import { formatVram } from '@/lib/format'

/**
 * Memory summary of transformers (Mac) sessions: MEASURED (the host's free
 * memory, swap) and ESTIMATED (from the sessions' model sizes) are written
 * separately. vLLM's share-based panel is in InferencePage.
 */
export function InferenceCapacityPanel() {
  const { t } = useTranslation()
  const { data } = useInferenceCapacity()
  if (!data || data.engine !== 'transformers') return null
  const host = data.host
  const open = (data.counts.queued ?? 0) + (data.counts.starting ?? 0) + (data.counts.ready ?? 0)
  const used = host ? host.total_mb - host.available_mb : 0
  const tight = host ? host.available_mb - host.reserve_mb < 2048 : false
  // Live: on a 48 GB Mac with 18.5 GB of swap, generation slowed from 7 s per
  // request to minutes. A warning is shown when a quarter of the memory is in swap.
  const swapping = Boolean(host?.swap_used_mb && host.swap_used_mb > 0.25 * host.total_mb)
  return (
    <Panel data-testid="inference-capacity">
      <PanelHeader
        title={t('inference.capacity.title')}
        description={t('inference.capacity.description')}
      />
      <PanelBody className="space-y-2">
        <p className="text-2xs text-ink-muted">
          {t('inference.capacity.sessions', {
            count: open,
            estimate: formatVram(data.estimated_mb),
          })}
        </p>
        {host ? (
          <>
            <Progress value={used} max={host.total_mb || 1} tone={tight ? 'warn' : 'signal'} />
            <p className="text-2xs text-ink-muted">
              {t('inference.capacity.host', {
                available: formatVram(host.available_mb),
                total: formatVram(host.total_mb),
                reserve: formatVram(host.reserve_mb),
                swap: host.swap_used_mb === null ? '—' : formatVram(host.swap_used_mb),
                time: new Date(host.measured_at).toLocaleTimeString(),
              })}
            </p>
            {(tight || swapping) && (
              <Alert tone="warn">
                {swapping
                  ? t('inference.capacity.swapping', { swap: formatVram(host.swap_used_mb) })
                  : t('inference.capacity.tight')}
              </Alert>
            )}
          </>
        ) : (
          <p className="text-2xs text-ink-faint">{t('inference.capacity.notMeasured')}</p>
        )}
      </PanelBody>
    </Panel>
  )
}
