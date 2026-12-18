import { Check, ShieldCheck, X } from 'lucide-react'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Alert, Button, Dialog, Field, Textarea, toast } from '@/components/ui'
import { useApprovals, useCancelApproval, useDecideApproval } from '@/hooks/enterprise'
import { ApiError } from '@/lib/api'
import { formatDateTime } from '@/lib/format'
import type { ApprovalRequest, Uuid } from '@/lib/types'
import { useAuthStore } from '@/store/auth'

/**
 * Pending approval requests for a model version.
 *
 * The requester can only cancel; the approve/reject buttons are NEVER shown
 * to them (the server rejects it too, but offering a clickable button and
 * then failing is bad behaviour).
 */
export function ApprovalBanner({ projectId, versionId }: { projectId: Uuid; versionId: Uuid }) {
  const { t } = useTranslation()
  const { data } = useApprovals(projectId, { object_id: versionId })
  const pending = (data ?? []).filter((item) => item.status === 'pending')
  // Only if the LATEST request failed: if a later request was executed, the old
  // error no longer applies.
  const latest = data?.[0]
  const lastFailed = latest?.status === 'failed' ? latest : undefined

  if (pending.length === 0 && !lastFailed) return null
  return (
    <div className="space-y-2">
      {pending.map((item) => (
        <PendingApproval key={item.id} item={item} />
      ))}
      {pending.length === 0 && lastFailed && (
        <Alert tone="danger" title={t('enterprise.approvals.failedTitle')}>
          {String(lastFailed.result?.message ?? '')}
        </Alert>
      )}
    </div>
  )
}

export function PendingApproval({
  item,
  showObject,
}: {
  item: ApprovalRequest
  showObject?: boolean
}) {
  const { t } = useTranslation()
  const user = useAuthStore((state) => state.user)
  // A decision requires `model:approve` (approver, maintainer, owner, admin). Approving a
  // Hub publish also requires `export:publish`: a publish cannot be undone. Rejecting needs
  // only the former.
  const canDecide = useAuthStore((state) => state.can('model:approve', item.project_id))
  const canPublish = useAuthStore((state) => state.can('export:publish', item.project_id))
  const canApprove = canDecide && (item.action !== 'model_version.publish' || canPublish)
  const decide = useDecideApproval()
  const cancel = useCancelApproval()
  const [mode, setMode] = useState<'approve' | 'reject' | null>(null)
  const [note, setNote] = useState('')
  const mine = item.requested_by_id === user?.id

  // Cancel used to be `void mutateAsync`: a rejection was swallowed silently and success
  // was not reported either (with the request still in the list the user could not tell
  // what happened).
  async function cancelRequest() {
    try {
      await cancel.mutateAsync(item.id)
      toast('ok', t('enterprise.approvals.cancelled'))
    } catch (exception) {
      toast('danger', exception instanceof ApiError ? exception.message : t('errors.unknown'))
    }
  }

  async function submit() {
    if (!mode) return
    try {
      await decide.mutateAsync({ id: item.id, decision: mode, note })
      toast(
        'ok',
        mode === 'approve'
          ? t('enterprise.approvals.approved')
          : t('enterprise.approvals.rejected'),
      )
      setMode(null)
      setNote('')
    } catch (exception) {
      // If the gate failed at approval time the request closes as FAILED; the reason shows here.
      toast('danger', exception instanceof ApiError ? exception.message : t('errors.unknown'))
      setMode(null)
    }
  }

  return (
    <Alert tone="security" title={t(`enterprise.approvals.pendingTitle.${item.action}`)}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="text-xs">
          {t('enterprise.approvals.requestedBy', {
            who: item.requested_by ?? '—',
            when: formatDateTime(item.created_at),
          })}
          {showObject && (
            <span className="ml-1 font-mono text-2xs text-ink-faint">
              {item.object_id.slice(0, 8)}
            </span>
          )}
          {item.payload?.override_reason && (
            <span className="mt-1 block text-ink-muted">
              {t('enterprise.approvals.overrideReason')}: {item.payload.override_reason}
            </span>
          )}
        </p>
        <div className="flex gap-2">
          {mine ? (
            <>
              <span className="self-center text-2xs text-ink-faint">
                {t('enterprise.approvals.waitingForOther')}
              </span>
              <Button
                size="sm"
                variant="ghost"
                loading={cancel.isPending}
                onClick={() => void cancelRequest()}
              >
                {t('enterprise.approvals.cancel')}
              </Button>
            </>
          ) : (
            canDecide && (
              <>
                <Button size="sm" variant="secondary" onClick={() => setMode('reject')}>
                  <X className="h-3.5 w-3.5" />
                  {t('enterprise.approvals.reject')}
                </Button>
                {canApprove ? (
                  <Button size="sm" variant="primary" onClick={() => setMode('approve')}>
                    <Check className="h-3.5 w-3.5" />
                    {t('enterprise.approvals.approve')}
                  </Button>
                ) : (
                  <span className="max-w-xs self-center text-2xs text-ink-muted">
                    {t('enterprise.approvals.publishNeedsPermission')}
                  </span>
                )}
              </>
            )
          )}
        </div>
      </div>

      <Dialog
        open={mode !== null}
        onClose={() => setMode(null)}
        title={
          mode === 'approve'
            ? t('enterprise.approvals.approveTitle')
            : t('enterprise.approvals.rejectTitle')
        }
        description={
          mode === 'approve'
            ? t('enterprise.approvals.approveHint')
            : t('enterprise.approvals.rejectHint')
        }
        footer={
          <>
            <Button variant="ghost" onClick={() => setMode(null)}>
              {t('app.cancel')}
            </Button>
            <Button
              variant={mode === 'reject' ? 'danger' : 'primary'}
              loading={decide.isPending}
              disabled={mode === 'reject' && !note.trim()}
              onClick={() => void submit()}
            >
              {mode === 'approve' ? (
                <>
                  <ShieldCheck className="h-3.5 w-3.5" />
                  {t('enterprise.approvals.approveAndRun')}
                </>
              ) : (
                t('enterprise.approvals.reject')
              )}
            </Button>
          </>
        }
      >
        <Field
          label={t('enterprise.approvals.note')}
          hint={mode === 'reject' ? t('enterprise.approvals.noteRequired') : undefined}
          required={mode === 'reject'}
        >
          <Textarea
            rows={3}
            value={note}
            maxLength={2000}
            onChange={(event) => setNote(event.target.value)}
            className="font-sans text-sm"
          />
        </Field>
      </Dialog>
    </Alert>
  )
}
