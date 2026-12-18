import { Lock, Trash2, UserPlus } from 'lucide-react'
import { useEffect, useState } from 'react'
import { useTranslation } from 'react-i18next'
import {
  Alert,
  Badge,
  Button,
  Dialog,
  Field,
  Input,
  LoadingPanel,
  Progress,
  Select,
  Switch,
  Tabs,
  toast,
} from '@/components/ui'
import { DataTable } from '@/components/ui/table'
import {
  useAddMember,
  useProjectMembers,
  useProjectQuota,
  useRemoveMember,
  useRoles,
  useUpdateGovernance,
  useUpdateMemberRole,
} from '@/hooks/enterprise'
import { ApiError } from '@/lib/api'
import { formatDecimal } from '@/lib/format'
import { projectRoleOptions, roleTitle } from '@/lib/roles'
import type { Project, ProjectMember } from '@/lib/types'
import { useAuthStore } from '@/store/auth'
import { ConfirmDeleteDialog } from './ConfirmDialog'

/**
 * State when the section could not be loaded. 403 is NOT CONFUSED with the
 * empty state: a user without permission read "Henuz uye yok" and thought
 * nobody was in the project; the quota section showed a skeleton forever
 * because of the error. Without permission retrying does not help; for
 * other errors retry is offered.
 */
function SectionError({ error, onRetry }: { error: unknown; onRetry: () => void }) {
  const { t } = useTranslation()
  if (error instanceof ApiError && error.status === 403) {
    return (
      <div className="flex items-start gap-2 py-3 text-xs" role="status">
        <Lock className="mt-0.5 h-3.5 w-3.5 shrink-0 text-ink-faint" aria-hidden />
        <div className="space-y-0.5">
          <p className="font-medium text-ink">{t('projects.governanceForbidden')}</p>
          <p className="text-ink-muted">{t('app.unauthorizedBody')}</p>
        </div>
      </div>
    )
  }
  return (
    <Alert
      tone="danger"
      title={t('projects.governanceLoadFailed')}
      actions={
        <Button size="sm" variant="secondary" onClick={onRetry}>
          {t('app.retry')}
        </Button>
      }
    >
      {error instanceof ApiError ? error.message : t('errors.network')}
    </Alert>
  )
}

function parseLimit(value: string): number | null {
  const trimmed = value.trim().replace(',', '.')
  if (!trimmed) return null
  const number = Number(trimmed)
  return Number.isFinite(number) && number >= 0 ? number : null
}

/**
 * Project governance: two-person rule, quotas and members.
 *
 * ONLY an admin changes the rule and the quotas: if the person bound by the
 * rule could turn it off, the rule would be meaningless. Everyone else sees
 * the same screen read-only - knowing what you are subject to matters too.
 */
export function ProjectGovernanceDialog({
  project,
  onClose,
}: {
  project: Project | null
  onClose: () => void
}) {
  const { t } = useTranslation()
  const [tab, setTab] = useState('governance')
  useEffect(() => {
    if (project) setTab('governance')
  }, [project])

  return (
    <Dialog
      open={project !== null}
      onClose={onClose}
      size="lg"
      title={t('enterprise.governance.title', { name: project?.name ?? '' })}
    >
      {project && (
        <div className="space-y-4">
          <Tabs
            active={tab}
            onChange={setTab}
            tabs={[
              { key: 'governance', label: t('enterprise.governance.tab') },
              { key: 'members', label: t('enterprise.members.tab') },
            ]}
          />
          {tab === 'governance' ? (
            <GovernanceForm project={project} />
          ) : (
            <MembersList project={project} />
          )}
        </div>
      )}
    </Dialog>
  )
}

function GovernanceForm({ project }: { project: Project }) {
  const { t } = useTranslation()
  // The two-person rule and quota require `project:governance` (admin); a project owner
  // cannot turn off the four-eyes check on their own project.
  const isAdmin = useAuthStore((state) => state.can('project:governance', project.id))
  const { data: quota, isLoading, error: quotaError, refetch } = useProjectQuota(project.id)
  const update = useUpdateGovernance()
  const [twoPerson, setTwoPerson] = useState(Boolean(project.require_two_person))
  const [gpu, setGpu] = useState(project.quota_gpu_hours_month?.toString() ?? '')
  const [storage, setStorage] = useState(project.quota_storage_gb?.toString() ?? '')
  const [error, setError] = useState<string | null>(null)

  async function save() {
    setError(null)
    try {
      await update.mutateAsync({
        projectId: project.id,
        require_two_person: twoPerson,
        quota_gpu_hours_month: parseLimit(gpu),
        quota_storage_gb: parseLimit(storage),
      })
      toast('ok', t('enterprise.governance.saved'))
    } catch (exception) {
      setError(exception instanceof ApiError ? exception.message : t('errors.unknown'))
    }
  }

  // Non-numeric or negative input used to be sent as `null` (unlimited): an
  // admin typing "12 saat" removed the quota without noticing.
  const gpuInvalid = gpu.trim() !== '' && parseLimit(gpu) === null
  const storageInvalid = storage.trim() !== '' && parseLimit(storage) === null

  const usage = (used: number, limit: number | null | undefined) =>
    limit ? Math.min(100, (used / limit) * 100) : null

  return (
    <div className="space-y-4">
      {!isAdmin && <Alert tone="info">{t('enterprise.governance.adminOnly')}</Alert>}
      {error && <Alert tone="danger">{error}</Alert>}
      <Switch
        label={t('enterprise.governance.twoPerson')}
        description={t('enterprise.governance.twoPersonHint')}
        checked={twoPerson}
        disabled={!isAdmin}
        onChange={(event) => setTwoPerson(event.target.checked)}
      />
      <div className="grid gap-4 sm:grid-cols-2">
        <Field
          label={t('enterprise.governance.gpuQuota')}
          hint={t('enterprise.governance.gpuQuotaHint')}
          error={gpuInvalid ? t('enterprise.governance.invalidLimit') : undefined}
        >
          <Input
            inputMode="decimal"
            value={gpu}
            disabled={!isAdmin}
            placeholder={t('enterprise.governance.unlimited')}
            onChange={(event) => setGpu(event.target.value)}
          />
        </Field>
        <Field
          label={t('enterprise.governance.storageQuota')}
          hint={t('enterprise.governance.storageQuotaHint')}
          error={storageInvalid ? t('enterprise.governance.invalidLimit') : undefined}
        >
          <Input
            inputMode="decimal"
            value={storage}
            disabled={!isAdmin}
            placeholder={t('enterprise.governance.unlimited')}
            onChange={(event) => setStorage(event.target.value)}
          />
        </Field>
      </div>

      <div className="rounded-panel border border-line bg-surface-sunken p-3">
        <p className="mb-2 text-xs font-medium text-ink">{t('enterprise.governance.usage')}</p>
        {isLoading ? (
          <LoadingPanel rows={2} />
        ) : quotaError || !quota ? (
          <SectionError error={quotaError} onRetry={() => void refetch()} />
        ) : (
          <div className="space-y-3 text-xs">
            {[
              {
                key: 'gpu_hours_month',
                label: t('enterprise.governance.gpuUsed'),
                value: `${formatDecimal(quota.gpu_hours, 2)} ${t('enterprise.governance.hours')}`,
                limit: quota.limits.gpu_hours_month,
                percent: usage(quota.gpu_hours, quota.limits.gpu_hours_month),
              },
              {
                key: 'storage_gb',
                label: t('enterprise.governance.storageUsed'),
                value: `${formatDecimal(quota.storage_gb, 2)} GiB`,
                limit: quota.limits.storage_gb,
                percent: usage(quota.storage_gb, quota.limits.storage_gb),
              },
            ].map((row) => (
              <div key={row.key} className="space-y-1">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-ink-muted">{row.label}</span>
                  <span className="font-mono text-ink">
                    {row.value}
                    {row.limit !== null && row.limit !== undefined && (
                      <span className="text-ink-faint"> / {formatDecimal(row.limit, 2)}</span>
                    )}
                    {quota.exceeded.includes(row.key) && (
                      <Badge tone="danger" className="ml-2">
                        {t('enterprise.governance.exceeded')}
                      </Badge>
                    )}
                  </span>
                </div>
                {row.percent !== null && <Progress value={row.percent} />}
              </div>
            ))}
            <p className="text-2xs text-ink-faint">{t('enterprise.governance.usageHint')}</p>
          </div>
        )}
      </div>

      {isAdmin && (
        <div className="flex justify-end">
          <Button
            variant="primary"
            loading={update.isPending}
            disabled={gpuInvalid || storageInvalid}
            onClick={() => void save()}
          >
            {t('app.save')}
          </Button>
        </div>
      )}
    </div>
  )
}

function MembersList({ project }: { project: Project }) {
  const { t } = useTranslation()
  // Membership and project role require `project:members` (owner, admin).
  const canManage = useAuthStore((state) => state.can('project:members', project.id))
  const { data: members, isLoading, error: membersError, refetch } = useProjectMembers(project.id)
  // For custom role names; without `roles:read` (viewer account) the built-in roles are enough.
  const canReadRoles = useAuthStore((state) => state.can('roles:read', null))
  const { data: roles } = useRoles(canReadRoles)
  const add = useAddMember()
  const remove = useRemoveMember()
  const changeRole = useUpdateMemberRole()
  const [email, setEmail] = useState('')
  const [newRole, setNewRole] = useState('contributor')
  const [toRemove, setToRemove] = useState<ProjectMember | null>(null)
  const [error, setError] = useState<string | null>(null)

  async function submit() {
    setError(null)
    try {
      await add.mutateAsync({ projectId: project.id, email: email.trim(), role: newRole })
      setEmail('')
      toast('ok', t('enterprise.members.added'))
    } catch (exception) {
      setError(exception instanceof ApiError ? exception.message : t('errors.unknown'))
    }
  }

  async function setRole(member: ProjectMember, role: string) {
    try {
      await changeRole.mutateAsync({ projectId: project.id, userId: member.user_id, role })
      toast(
        'ok',
        t('enterprise.members.roleChanged', { role: roleTitle(t, 'project', role, roles) }),
      )
    } catch (exception) {
      toast('danger', exception instanceof ApiError ? exception.message : t('errors.unknown'))
    }
  }

  async function confirmRemove(confirmName: string) {
    if (!toRemove) return
    try {
      await remove.mutateAsync({ projectId: project.id, userId: toRemove.user_id, confirmName })
      setToRemove(null)
      toast('ok', t('enterprise.members.removed'))
    } catch (exception) {
      toast('danger', exception instanceof ApiError ? exception.message : t('errors.unknown'))
    }
  }

  return (
    <div className="space-y-3">
      <p className="text-xs text-ink-muted">{t('enterprise.members.hint')}</p>
      {error && <Alert tone="danger">{error}</Alert>}
      {canManage && (
        <form
          className="flex gap-2"
          onSubmit={(event) => {
            event.preventDefault()
            void submit()
          }}
        >
          <Input
            type="email"
            aria-label={t('auth.email')}
            placeholder={t('enterprise.members.emailPlaceholder')}
            value={email}
            onChange={(event) => setEmail(event.target.value)}
          />
          <Select
            aria-label={t('enterprise.members.projectRole')}
            value={newRole}
            onChange={(event) => setNewRole(event.target.value)}
            className="w-40"
          >
            {projectRoleOptions(roles).map((name) => (
              <option key={name} value={name}>
                {roleTitle(t, 'project', name, roles)}
              </option>
            ))}
          </Select>
          <Button
            type="submit"
            variant="secondary"
            loading={add.isPending}
            disabled={!email.trim()}
          >
            <UserPlus className="h-3.5 w-3.5" />
            {t('enterprise.members.add')}
          </Button>
        </form>
      )}
      {isLoading ? (
        <LoadingPanel rows={2} />
      ) : membersError ? (
        <SectionError error={membersError} onRetry={() => void refetch()} />
      ) : (
        <DataTable
          dense
          empty={
            <p className="py-6 text-center text-xs text-ink-faint">
              {t('enterprise.members.empty')}
            </p>
          }
          rows={members ?? []}
          rowKey={(row) => row.user_id}
          columns={[
            {
              key: 'who',
              header: t('auth.email'),
              primary: true,
              cell: (row: ProjectMember) => (
                <div className="min-w-0">
                  <p className="truncate text-ink">{row.display_name || row.email}</p>
                  <p className="truncate text-2xs text-ink-faint">{row.email}</p>
                </div>
              ),
            },
            {
              key: 'projectRole',
              header: t('enterprise.members.projectRole'),
              cell: (row: ProjectMember) =>
                canManage ? (
                  <Select
                    aria-label={t('enterprise.members.projectRoleFor', { email: row.email })}
                    value={row.project_role ?? 'contributor'}
                    onChange={(event) => void setRole(row, event.target.value)}
                    className="w-40"
                  >
                    {projectRoleOptions(roles).map((name) => (
                      <option key={name} value={name}>
                        {roleTitle(t, 'project', name, roles)}
                      </option>
                    ))}
                  </Select>
                ) : (
                  <Badge tone={row.project_role === 'owner' ? 'signal' : 'neutral'}>
                    {roleTitle(t, 'project', row.project_role ?? 'contributor', roles)}
                  </Badge>
                ),
            },
            {
              key: 'roles',
              header: t('enterprise.members.accountRole'),
              cell: (row: ProjectMember) => (
                <span className="flex flex-wrap gap-1">
                  {row.roles.map((role) => (
                    <Badge key={role} tone={role === 'admin' ? 'signal' : 'neutral'}>
                      {roleTitle(t, 'global', role, roles)}
                    </Badge>
                  ))}
                  {row.auth_provider !== 'local' && <Badge tone="info">SSO</Badge>}
                </span>
              ),
            },
            {
              key: 'actions',
              header: '',
              align: 'right',
              cell: (row: ProjectMember) =>
                canManage ? (
                  <Button
                    size="icon"
                    variant="ghost"
                    className="text-danger hover:bg-danger/10"
                    aria-label={t('enterprise.members.remove')}
                    title={t('enterprise.members.remove')}
                    onClick={() => setToRemove(row)}
                  >
                    <Trash2 className="h-4 w-4" />
                  </Button>
                ) : null,
            },
          ]}
        />
      )}
      <ConfirmDeleteDialog
        open={toRemove !== null}
        onClose={() => setToRemove(null)}
        onConfirm={(confirmName) => void confirmRemove(confirmName)}
        title={t('enterprise.members.remove')}
        description={t('enterprise.members.removeWarning')}
        expectedName={toRemove?.email ?? ''}
        loading={remove.isPending}
      />
    </div>
  )
}
