import { ShieldCheck } from 'lucide-react'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Link } from 'react-router-dom'
import { PendingApproval } from '@/components/domain/ApprovalBanner'
import { PageError } from '@/components/domain/PageError'
import { PageBody, PageHeader } from '@/components/layout/AppShell'
import {
  Badge,
  Code,
  EmptyState,
  LoadingPanel,
  Panel,
  PanelHeader,
  SegmentedControl,
} from '@/components/ui'
import { DataTable } from '@/components/ui/table'
import { useApprovals } from '@/hooks/enterprise'
import { useProject } from '@/hooks/queries'
import { formatDateTime } from '@/lib/format'
import type { ApprovalRequest, ApprovalStatus } from '@/lib/types'
import { useUiStore } from '@/store/ui'

const STATUS_TONE: Record<ApprovalStatus, 'neutral' | 'ok' | 'danger' | 'warn' | 'info'> = {
  pending: 'info',
  executed: 'ok',
  rejected: 'warn',
  cancelled: 'neutral',
  failed: 'danger',
}

/**
 * Two-person rule: operations awaiting approval, and history.
 *
 * Expecting the approver to stumble on the request on a version page would in
 * practice turn the rule into "the request waits forever".
 */
export default function ApprovalsPage() {
  const { t } = useTranslation()
  const projectId = useUiStore((state) => state.activeProjectId)
  const { data: project } = useProject(projectId ?? undefined)
  const [view, setView] = useState<'pending' | 'all'>('pending')
  const { data, isLoading, error, refetch } = useApprovals(
    projectId,
    view === 'pending' ? { status: 'pending' } : {},
  )

  return (
    <>
      <PageHeader
        title={t('enterprise.approvals.pageTitle')}
        description={t('enterprise.approvals.pageSubtitle')}
        badge={
          project?.require_two_person ? (
            <Badge tone="info">{t('enterprise.governance.twoPersonBadge')}</Badge>
          ) : undefined
        }
        actions={
          <SegmentedControl
            aria-label={t('enterprise.approvals.pageTitle')}
            value={view}
            onValueChange={setView}
            options={[
              { value: 'pending', label: t('enterprise.approvals.pending') },
              { value: 'all', label: t('enterprise.approvals.history') },
            ]}
          />
        }
      />
      <PageBody className="space-y-3">
        {!projectId ? (
          <Panel>
            <EmptyState
              icon={ShieldCheck}
              title={t('enterprise.approvals.selectProject')}
              description={t('enterprise.approvals.selectProjectHint')}
            />
          </Panel>
        ) : isLoading ? (
          <LoadingPanel rows={3} />
        ) : error ? (
          // Previously every error was "Beklenmeyen hata"; a permission denial (403) and
          // the server's reason were not visible, and on 403 retrying is useless.
          <PageError error={error} onRetry={() => void refetch()} />
        ) : view === 'pending' ? (
          (data ?? []).length === 0 ? (
            <Panel>
              <EmptyState
                icon={ShieldCheck}
                title={t('enterprise.approvals.noneTitle')}
                description={
                  project?.require_two_person
                    ? t('enterprise.approvals.noneBody')
                    : t('enterprise.approvals.ruleOff')
                }
              />
            </Panel>
          ) : (
            (data ?? []).map((item) => (
              <div key={item.id} className="space-y-1">
                <PendingApproval item={item} showObject />
                <Link
                  to={`/app/models/versions/${item.object_id}`}
                  className="ml-1 text-2xs text-signal hover:underline"
                >
                  {t('enterprise.approvals.openVersion')}
                </Link>
              </div>
            ))
          )
        ) : (
          <Panel>
            <PanelHeader title={t('enterprise.approvals.history')} />
            <DataTable
              empty={<EmptyState icon={ShieldCheck} title={t('enterprise.approvals.noneTitle')} />}
              rows={data ?? []}
              rowKey={(row) => row.id}
              columns={[
                {
                  key: 'action',
                  header: t('enterprise.approvals.action'),
                  primary: true,
                  cell: (row: ApprovalRequest) => (
                    <Link
                      to={`/app/models/versions/${row.object_id}`}
                      className="text-ink hover:text-signal"
                    >
                      {t(`enterprise.approvals.actions.${row.action}`)}{' '}
                      <Code className="text-2xs">{row.object_id.slice(0, 8)}</Code>
                    </Link>
                  ),
                },
                {
                  key: 'status',
                  header: t('infrastructure.status'),
                  cell: (row: ApprovalRequest) => (
                    <Badge tone={STATUS_TONE[row.status]}>
                      {t(`enterprise.approvals.status.${row.status}`)}
                    </Badge>
                  ),
                },
                {
                  key: 'who',
                  header: t('enterprise.approvals.requester'),
                  cell: (row: ApprovalRequest) => (
                    <span className="text-xs">{row.requested_by ?? '—'}</span>
                  ),
                },
                {
                  key: 'decider',
                  header: t('enterprise.approvals.decider'),
                  cell: (row: ApprovalRequest) => (
                    <span className="text-xs">
                      {row.decided_by ?? '—'}
                      {row.decision_note && (
                        <span className="block text-2xs text-ink-faint">{row.decision_note}</span>
                      )}
                    </span>
                  ),
                },
                {
                  key: 'when',
                  header: t('enterprise.webhooks.when'),
                  cell: (row: ApprovalRequest) => (
                    <span className="text-2xs">
                      {formatDateTime(row.decided_at ?? row.created_at)}
                    </span>
                  ),
                },
              ]}
            />
          </Panel>
        )}
      </PageBody>
    </>
  )
}
