import { MessageSquareText, Plus, RotateCcw } from 'lucide-react'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { useNavigate } from 'react-router-dom'
import { InferenceCapacityPanel } from '@/components/domain/InferenceCapacityPanel'
import { SessionQueueNote } from '@/components/domain/SessionQueueNote'
import { StartInferenceSessionDialog } from '@/components/domain/StartInferenceSessionDialog'
import { PageError } from '@/components/domain/PageError'
import { PageBody, PageHeader } from '@/components/layout/AppShell'
import {
  Alert,
  Badge,
  Button,
  EmptyState,
  LoadingPanel,
  Panel,
  PanelBody,
  PanelHeader,
  Progress,
  toast,
} from '@/components/ui'
import { Column, DataTable } from '@/components/ui/table'
import {
  useInferenceOptions,
  useInferenceSessions,
  useRelaunchInferenceSession,
} from '@/hooks/queries'
import { ApiError } from '@/lib/api'
import { formatDateTime, formatPercent } from '@/lib/format'
import { engineKey, remainingMinutes, statusTone } from '@/lib/inference'
import { useAuthStore } from '@/store/auth'
import { useUiStore } from '@/store/ui'
import type { InferenceSession, InferenceStatus } from '@/lib/types'

export function InferenceStatusBadge({ status }: { status: InferenceStatus }) {
  const { t } = useTranslation()
  return <Badge tone={statusTone(status)}>{t(`inference.statuses.${status}` as never)}</Badge>
}

/** Time left for a ready session; the end time or empty for the others. */
export function SessionRemaining({ session, now }: { session: InferenceSession; now: number }) {
  const { t } = useTranslation()
  if (session.status !== 'ready') return <span className="text-ink-faint">—</span>
  const minutes = remainingMinutes(session.expires_at, now)
  if (minutes === null) return <span className="text-ink-faint">—</span>
  return (
    <span className={minutes <= 10 ? 'text-warn' : 'text-ink-muted'}>
      {minutes === 0 ? t('inference.expired') : t('inference.remaining', { minutes })}
    </span>
  )
}

/**
 * Inference sessions for development.
 *
 * A model is opened in a session: it is tried in the chat screen, its capacity is
 * measured, evaluation sets and the RAG evaluation run against it, and the report is
 * downloaded. The session closes by itself when its time runs out; it is not a
 * service for organisations.
 */
export default function InferencePage() {
  const { t } = useTranslation()
  const navigate = useNavigate()
  const projectId = useUiStore((state) => state.activeProjectId)
  const canRun = useAuthStore((state) => state.can('inference:run', projectId))
  const [open, setOpen] = useState(false)
  const options = useInferenceOptions()
  const sessions = useInferenceSessions(projectId)
  const relaunch = useRelaunchInferenceSession()
  const rows = Array.isArray(sessions.data?.items) ? sessions.data.items : []
  const now = sessions.dataUpdatedAt || Date.now()

  const columns: Column<InferenceSession>[] = [
    {
      key: 'name',
      header: t('inference.columns.name'),
      primary: true,
      cell: (row) => <span className="font-medium text-ink">{row.name}</span>,
    },
    {
      key: 'model',
      header: t('inference.columns.model'),
      cell: (row) => <span className="font-mono text-2xs">{row.source_json?.label ?? '—'}</span>,
    },
    {
      key: 'engine',
      header: t('inference.columns.engine'),
      hideOnMobile: true,
      cell: (row) => (
        <Badge tone="outline">{t(`inference.engines.${engineKey(row.engine)}` as never)}</Badge>
      ),
    },
    {
      key: 'status',
      header: t('inference.columns.status'),
      cell: (row) => (
        <div className="space-y-0.5">
          <InferenceStatusBadge status={row.status} />
          <SessionQueueNote session={row} />
        </div>
      ),
    },
    {
      key: 'memory',
      header: t('inference.columns.memory'),
      align: 'right',
      hideOnMobile: true,
      cell: (row) =>
        row.memory_fraction > 0 ? (
          <span className="font-mono text-2xs">{formatPercent(row.memory_fraction, 0)}</span>
        ) : (
          <span className="text-ink-faint">—</span>
        ),
    },
    {
      key: 'remaining',
      header: t('inference.columns.remaining'),
      cell: (row) => <SessionRemaining session={row} now={now} />,
    },
    {
      key: 'created',
      header: t('inference.columns.created'),
      align: 'right',
      hideOnMobile: true,
      cell: (row) => <span className="text-2xs">{formatDateTime(row.created_at)}</span>,
    },
    {
      key: 'actions',
      header: '',
      align: 'right',
      cell: (row) =>
        canRun && ['stopped', 'failed'].includes(row.status) ? (
          <Button
            size="sm"
            variant="ghost"
            loading={relaunch.isPending && relaunch.variables === row.id}
            onClick={(event) => {
              // A row click goes to the session; this button stays on the list.
              event.stopPropagation()
              relaunch.mutate(row.id, {
                onSuccess: () => toast('ok', t('inference.relaunched')),
                onError: (exception) =>
                  toast(
                    'danger',
                    exception instanceof ApiError ? exception.message : t('errors.unknown'),
                  ),
              })
            }}
          >
            <RotateCcw className="h-3.5 w-3.5" aria-hidden />
            {t('inference.relaunch')}
          </Button>
        ) : null,
    },
  ]

  if (sessions.isError) return <PageError error={sessions.error} onRetry={sessions.refetch} />

  const data = options.data
  const cap = data?.memory_fraction_cap ?? 0
  const used = data?.resident_fraction ?? 0

  return (
    <>
      <PageHeader
        title={t('inference.title')}
        description={t('inference.subtitle')}
        actions={
          canRun && (
            <Button
              variant="primary"
              onClick={() => setOpen(true)}
              disabled={!projectId || data?.supported === false}
            >
              <Plus className="h-3.5 w-3.5" aria-hidden />
              {t('inference.newSession')}
            </Button>
          )
        }
      />
      <PageBody className="space-y-4">
        <Alert tone="info">{t('inference.notServing')}</Alert>
        {data && !data.supported && (
          <Alert tone="warn" title={t('inference.unsupported')}>
            {t('inference.unsupportedReason')}
          </Alert>
        )}
        {!projectId && <Alert tone="info">{t('inference.noProject')}</Alert>}

        {data?.supported && data.engine === 'vllm' && (
          <Panel>
            <PanelHeader
              title={t('inference.memory.title')}
              description={
                data.unified_memory ? t('inference.memory.unified') : t('inference.memory.discrete')
              }
            />
            <PanelBody className="space-y-2">
              <Progress value={used} max={cap || 1} tone={used >= cap ? 'warn' : 'signal'} />
              <p className="text-2xs text-ink-muted">
                {t('inference.memory.used', {
                  used: formatPercent(used, 0),
                  cap: formatPercent(cap, 0),
                })}{' '}
                {t('inference.memory.hint', { min: formatPercent(data.min_job_fraction, 0) })}
              </p>
            </PanelBody>
          </Panel>
        )}

        {data?.supported && data.engine === 'transformers' && <InferenceCapacityPanel />}

        {sessions.isLoading && projectId ? (
          <LoadingPanel rows={4} />
        ) : (
          <Panel>
            <PanelHeader title={t('inference.sessions')} />
            <DataTable
              columns={columns}
              rows={rows}
              rowKey={(row) => row.id}
              onRowClick={(row) => navigate(`/app/inference/${row.id}`)}
              empty={
                <EmptyState
                  icon={MessageSquareText}
                  title={t('inference.empty')}
                  description={t('inference.emptyHint')}
                />
              }
            />
          </Panel>
        )}
      </PageBody>
      <StartInferenceSessionDialog
        open={open}
        onClose={() => setOpen(false)}
        projectId={projectId}
      />
    </>
  )
}
