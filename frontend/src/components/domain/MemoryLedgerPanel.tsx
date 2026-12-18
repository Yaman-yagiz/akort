import { useTranslation } from 'react-i18next'
import { Badge, Panel, PanelBody, PanelHeader } from '@/components/ui'
import { KeyValue } from '@/components/ui/table'
import { formatRelative, formatVram } from '@/lib/format'
import type { MemoryLedger, MemoryLedgerDevice, MemoryLedgerEntry } from '@/lib/types'
import { cn } from '@/lib/utils'

/**
 * Memory ledger (with multiple slots): the budget, the share held by running
 * jobs and sessions, the reason pending jobs wait. With a single slot the server
 * returns `memory_ledger: null`; the panel is not drawn. With more than one
 * card each card's budget is drawn separately: a job fits on one card, the top
 * values are totals.
 */
export function MemoryLedgerPanel({ ledger }: { ledger: MemoryLedger }) {
  const { t } = useTranslation()
  const cards = ledger.devices ?? []
  const multiGpu = cards.length > 1

  return (
    <Panel data-testid="memory-ledger">
      <PanelHeader
        title={t('infrastructure.ledger.title')}
        description={t(
          multiGpu ? 'infrastructure.ledger.descriptionMulti' : 'infrastructure.ledger.description',
        )}
      />
      <PanelBody className="space-y-3">
        {multiGpu ? (
          <div className="space-y-2" data-testid="memory-ledger-devices">
            {cards.map((card) => (
              <div key={card.device_index} className="space-y-1">
                <div className="flex items-center justify-between gap-2 text-xs">
                  <span className="truncate text-ink">
                    {t('gpuDevices.card', { index: card.device_index })}
                    {card.device_name ? ` · ${card.device_name}` : ''}
                  </span>
                  <span className="font-mono text-2xs text-ink-faint">
                    {t('infrastructure.ledger.cardFree', {
                      free: formatVram(Math.max(0, card.free_mb)),
                      budget: formatVram(card.budget_mb),
                    })}
                  </span>
                </div>
                <LedgerBar budget={card} />
              </div>
            ))}
          </div>
        ) : (
          <LedgerBar budget={ledger} />
        )}
        <KeyValue
          columns={2}
          items={[
            { label: t('infrastructure.ledger.budget'), value: formatVram(ledger.budget_mb) },
            {
              label: t('infrastructure.ledger.free'),
              value: formatVram(Math.max(0, ledger.free_mb)),
            },
            { label: t('infrastructure.ledger.jobs'), value: formatVram(ledger.held_mb) },
            { label: t('infrastructure.ledger.sessions'), value: formatVram(ledger.sessions_mb) },
          ]}
        />
        <p className="text-2xs text-ink-faint">
          {t(
            multiGpu ? 'infrastructure.ledger.budgetHintMulti' : 'infrastructure.ledger.budgetHint',
            {
              total: formatVram(ledger.total_mb),
            },
          )}
        </p>

        <div className="space-y-1.5">
          <p className="label-caps">{t('infrastructure.ledger.held')}</p>
          {ledger.held.length === 0 ? (
            <p className="text-xs text-ink-faint">{t('infrastructure.ledger.none')}</p>
          ) : (
            ledger.held.map((entry) => (
              <LedgerRow key={entry.id} entry={entry} showDevice={multiGpu} />
            ))
          )}
        </div>
        {ledger.waiting.length > 0 && (
          <div className="space-y-1.5" data-testid="memory-ledger-waiting">
            <p className="label-caps">{t('infrastructure.ledger.waiting')}</p>
            {ledger.waiting.map((entry) => (
              <LedgerRow key={entry.id} entry={entry} waiting showDevice={multiGpu} />
            ))}
          </div>
        )}
      </PanelBody>
    </Panel>
  )
}

function LedgerBar({
  budget,
}: {
  budget: Pick<MemoryLedgerDevice, 'budget_mb' | 'held_mb' | 'sessions_mb' | 'free_mb'>
}) {
  const { t } = useTranslation()
  const total = Math.max(1, budget.budget_mb)
  const jobsShare = Math.min(1, budget.held_mb / total)
  const sessionsShare = Math.min(1 - jobsShare, budget.sessions_mb / total)
  return (
    <div
      className="flex h-2 overflow-hidden rounded-full bg-surface-sunken"
      role="img"
      aria-label={`${t('infrastructure.ledger.jobs')} ${formatVram(budget.held_mb)}, ${t(
        'infrastructure.ledger.sessions',
      )} ${formatVram(budget.sessions_mb)}, ${t('infrastructure.ledger.free')} ${formatVram(
        Math.max(0, budget.free_mb),
      )}`}
    >
      <div className="h-full bg-signal" style={{ width: `${jobsShare * 100}%` }} />
      <div
        className={cn('h-full bg-data', jobsShare > 0 && 'border-l-2 border-surface')}
        style={{ width: `${sessionsShare * 100}%` }}
      />
    </div>
  )
}

/** The allocation's card: where it sits; for a pending one, the requested card or Automatic. */
function entryCard(entry: MemoryLedgerEntry, t: ReturnType<typeof useTranslation>['t']): string {
  const index = entry.device_index ?? entry.requested_device_index
  return index == null ? t('gpuDevices.autoShort') : t('gpuDevices.card', { index })
}

function LedgerRow({
  entry,
  waiting = false,
  showDevice = false,
}: {
  entry: MemoryLedgerEntry
  waiting?: boolean
  showDevice?: boolean
}) {
  const { t } = useTranslation()
  const detail = entry.detail ?? {}
  const label = entry.restricted || !entry.label ? t('infrastructure.restrictedJob') : entry.label
  return (
    <div
      className={cn(
        'rounded-panel border px-3 py-2',
        waiting ? 'border-warn/30 bg-warn/5' : 'border-line bg-surface-sunken',
      )}
    >
      <div className="flex items-center justify-between gap-2">
        <span className="flex min-w-0 items-center gap-2">
          <Badge tone="outline">{t(`infrastructure.ledger.kinds.${entry.kind}` as never)}</Badge>
          {showDevice && <Badge tone="neutral">{entryCard(entry, t)}</Badge>}
          <span
            className={cn('truncate text-xs', entry.restricted ? 'text-ink-muted' : 'text-ink')}
          >
            {label}
          </span>
        </span>
        <span className="font-mono text-2xs text-ink-faint">{formatVram(entry.memory_mb)}</span>
      </div>
      {waiting ? (
        <p className="mt-0.5 text-2xs text-ink-muted">
          {detail.device_missing
            ? t('infrastructure.ledger.deviceMissing', { index: detail.device_index ?? '?' })
            : detail.blocked_by
              ? t('infrastructure.ledger.blockedBy', { label: detail.blocked_by })
              : t('infrastructure.ledger.waitingReason', {
                  needed: formatVram(detail.needed_mb ?? entry.memory_mb),
                  free: formatVram(Math.max(0, detail.free_mb ?? 0)),
                })}
          {entry.requested_at && ` · ${formatRelative(entry.requested_at)}`}
        </p>
      ) : (
        entry.admitted_at && (
          <p className="mt-0.5 text-2xs text-ink-faint">{formatRelative(entry.admitted_at)}</p>
        )
      )}
    </div>
  )
}
