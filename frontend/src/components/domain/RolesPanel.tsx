import { Lock, Pencil, Plus, Trash2 } from 'lucide-react'
import { useMemo, useState } from 'react'
import { useTranslation } from 'react-i18next'
import {
  Alert,
  Badge,
  Button,
  Checkbox,
  Dialog,
  Field,
  Input,
  LoadingPanel,
  Panel,
  PanelBody,
  PanelHeader,
  Select,
  Switch,
  Tabs,
  Textarea,
  toast,
} from '@/components/ui'
import { DataTable } from '@/components/ui/table'
import { ConfirmDeleteDialog } from '@/components/domain/ConfirmDialog'
import { useDeleteRole, usePermissionCatalog, useRoles, useSaveRole } from '@/hooks/enterprise'
import type { RoleDraft } from '@/hooks/enterprise'
import { ApiError } from '@/lib/api'
import {
  GLOBAL_PERMISSIONS,
  PROJECT_PERMISSIONS,
  groupByResource,
  permissionKey,
} from '@/lib/permissions'
import { roleTitle } from '@/lib/roles'
import type { RoleRecord } from '@/lib/types'
import { useAuthStore } from '@/store/auth'

type Scope = 'global' | 'project'

/**
 * Roles and permissions (RBAC). Built-in roles can be read but not changed; an admin
 * (`roles:manage`) defines custom global or project roles. A global role is granted
 * to a user (Settings > Users), a project role to a membership (project > Members).
 * The server decides; this panel only manages the definitions.
 */
export function RolesPanel() {
  const { t } = useTranslation()
  const canManage = useAuthStore((state) => state.can('roles:manage', null))
  const { data: roles, isLoading } = useRoles()
  const [scope, setScope] = useState<Scope>('global')
  const [editing, setEditing] = useState<RoleRecord | 'new' | null>(null)
  const [viewing, setViewing] = useState<RoleRecord | null>(null)
  const [toDelete, setToDelete] = useState<RoleRecord | null>(null)
  const remove = useDeleteRole()

  const rows = (roles ?? []).filter((role) => role.scope === scope)

  async function confirmDelete() {
    if (!toDelete?.id) return
    try {
      await remove.mutateAsync(toDelete.id)
      toast('ok', t('rolesPanel.deleted', { title: toDelete.title }))
      setToDelete(null)
    } catch (exception) {
      toast('danger', exception instanceof ApiError ? exception.message : t('errors.unknown'))
    }
  }

  return (
    <Panel data-testid="roles-panel">
      <PanelHeader
        title={t('rolesPanel.title')}
        description={t('rolesPanel.description')}
        actions={
          canManage ? (
            <Button size="sm" variant="primary" onClick={() => setEditing('new')}>
              <Plus className="h-3.5 w-3.5" />
              {t('rolesPanel.create')}
            </Button>
          ) : undefined
        }
      />
      <PanelBody className="space-y-3">
        <Tabs
          active={scope}
          onChange={(value) => setScope(value as Scope)}
          tabs={[
            { key: 'global', label: t('rolesPanel.scopes.global') },
            { key: 'project', label: t('rolesPanel.scopes.project') },
          ]}
        />
        <p className="text-xs text-ink-muted">{t(`rolesPanel.scopeHints.${scope}`)}</p>
        {isLoading && <LoadingPanel rows={3} />}
        <DataTable
          dense
          rows={rows}
          rowKey={(row) => `${row.scope}:${row.name}`}
          columns={[
            {
              key: 'title',
              header: t('rolesPanel.role'),
              primary: true,
              cell: (row: RoleRecord) => (
                <button type="button" className="min-w-0 text-left" onClick={() => setViewing(row)}>
                  <span className="flex items-center gap-1.5 text-ink">
                    {roleTitle(t, row.scope, row.name, roles)}
                    {row.is_builtin && (
                      <Lock
                        className="h-3 w-3 text-ink-faint"
                        aria-label={t('rolesPanel.builtin')}
                      />
                    )}
                  </span>
                  <span className="block truncate font-mono text-2xs text-ink-faint">
                    {row.name}
                  </span>
                </button>
              ),
            },
            {
              key: 'description',
              header: t('rolesPanel.descriptionColumn'),
              cell: (row: RoleRecord) => (
                <span className="text-xs text-ink-muted">
                  {row.is_builtin
                    ? t(`rolesPanel.builtinDescriptions.${row.scope}.${row.name}`)
                    : row.description || '—'}
                </span>
              ),
            },
            {
              key: 'permissions',
              header: t('rolesPanel.permissions'),
              align: 'right',
              cell: (row: RoleRecord) => (
                <span className="flex items-center justify-end gap-1">
                  {row.read_only && <Badge tone="outline">{t('rolesPanel.readOnly')}</Badge>}
                  <Badge tone="neutral">{row.permissions.length}</Badge>
                </span>
              ),
            },
            {
              key: 'assigned',
              header: t('rolesPanel.assigned'),
              align: 'right',
              cell: (row: RoleRecord) => <span className="font-mono text-xs">{row.assigned}</span>,
            },
            {
              key: 'actions',
              header: '',
              align: 'right',
              cell: (row: RoleRecord) =>
                canManage && !row.is_builtin ? (
                  <span className="inline-flex gap-1">
                    <Button
                      size="icon"
                      variant="ghost"
                      aria-label={t('rolesPanel.edit', { title: row.title })}
                      title={t('rolesPanel.edit', { title: row.title })}
                      onClick={() => setEditing(row)}
                    >
                      <Pencil className="h-4 w-4" />
                    </Button>
                    <Button
                      size="icon"
                      variant="ghost"
                      className="text-danger hover:bg-danger/10"
                      aria-label={t('rolesPanel.delete', { title: row.title })}
                      title={t('rolesPanel.delete', { title: row.title })}
                      onClick={() => setToDelete(row)}
                    >
                      <Trash2 className="h-4 w-4" />
                    </Button>
                  </span>
                ) : null,
            },
          ]}
        />
      </PanelBody>

      {viewing && <RoleView role={viewing} roles={roles} onClose={() => setViewing(null)} />}
      {editing && (
        <RoleEditor
          role={editing === 'new' ? null : editing}
          initialScope={scope}
          onClose={() => setEditing(null)}
        />
      )}
      <ConfirmDeleteDialog
        open={toDelete !== null}
        onClose={() => setToDelete(null)}
        onConfirm={() => void confirmDelete()}
        title={t('rolesPanel.delete', { title: toDelete?.title ?? '' })}
        description={t('rolesPanel.deleteWarning')}
        expectedName={toDelete?.name ?? ''}
        loading={remove.isPending}
      />
    </Panel>
  )
}

function PermissionList({ codes }: { codes: readonly string[] }) {
  const { t } = useTranslation()
  return (
    <div className="space-y-2">
      {groupByResource(codes).map(([resource, items]) => (
        <div key={resource}>
          <p className="label-caps">{t(`permissionResources.${resource}`)}</p>
          <ul className="mt-1 space-y-0.5">
            {items.map((code) => (
              <li key={code} className="flex items-baseline justify-between gap-2 text-xs">
                <span className="text-ink">{t(permissionKey(code))}</span>
                <code className="font-mono text-2xs text-ink-faint">{code}</code>
              </li>
            ))}
          </ul>
        </div>
      ))}
    </div>
  )
}

function RoleView({
  role,
  roles,
  onClose,
}: {
  role: RoleRecord
  roles: readonly RoleRecord[] | undefined
  onClose: () => void
}) {
  const { t } = useTranslation()
  return (
    <Dialog
      open
      size="lg"
      onClose={onClose}
      title={roleTitle(t, role.scope, role.name, roles)}
      description={
        role.is_builtin
          ? t(`rolesPanel.builtinDescriptions.${role.scope}.${role.name}`)
          : (role.description ?? undefined)
      }
      footer={
        <Button variant="ghost" onClick={onClose}>
          {t('app.close')}
        </Button>
      }
    >
      <div className="space-y-3">
        {role.read_only && <Alert tone="info">{t('rolesPanel.readOnlyHint')}</Alert>}
        {role.permissions.length === 0 ? (
          <p className="text-xs text-ink-faint">{t('rolesPanel.noPermissions')}</p>
        ) : (
          <PermissionList codes={role.permissions} />
        )}
      </div>
    </Dialog>
  )
}

function RoleEditor({
  role,
  initialScope,
  onClose,
}: {
  role: RoleRecord | null
  initialScope: Scope
  onClose: () => void
}) {
  const { t } = useTranslation()
  const save = useSaveRole()
  const { data: catalog } = usePermissionCatalog()
  const [draft, setDraft] = useState<RoleDraft>(() => ({
    name: role?.name ?? '',
    scope: role?.scope ?? initialScope,
    title: role?.title ?? '',
    description: role?.description ?? null,
    permissions: role?.permissions ?? [],
    read_only: role?.read_only ?? false,
  }))
  const [error, setError] = useState<string | null>(null)

  const available = useMemo<string[]>(() => {
    const codes =
      draft.scope === 'project'
        ? [...PROJECT_PERMISSIONS]
        : [...GLOBAL_PERMISSIONS, ...PROJECT_PERMISSIONS]
    // A code missing from the server's catalog is not offered (old client, new server).
    const known = catalog?.length ? new Set(catalog.map((item) => item.code)) : null
    return known ? codes.filter((code) => known.has(code)) : codes
  }, [catalog, draft.scope])

  function toggle(code: string, checked: boolean) {
    setDraft((current) => ({
      ...current,
      permissions: checked
        ? [...current.permissions, code]
        : current.permissions.filter((existing) => existing !== code),
    }))
  }

  async function submit() {
    setError(null)
    try {
      const saved = await save.mutateAsync({ id: role?.id ?? null, draft })
      toast('ok', t(role ? 'rolesPanel.updated' : 'rolesPanel.created', { title: saved.title }))
      onClose()
    } catch (exception) {
      setError(exception instanceof ApiError ? exception.message : t('errors.unknown'))
    }
  }

  const valid = /^[a-z][a-z0-9_-]{1,39}$/.test(draft.name) && draft.title.trim().length >= 2

  return (
    <Dialog
      open
      size="lg"
      onClose={onClose}
      title={role ? t('rolesPanel.edit', { title: role.title }) : t('rolesPanel.create')}
      footer={
        <>
          <Button variant="ghost" onClick={onClose}>
            {t('app.cancel')}
          </Button>
          <Button
            variant="primary"
            disabled={!valid}
            loading={save.isPending}
            onClick={() => void submit()}
          >
            {t('app.save')}
          </Button>
        </>
      }
    >
      <div className="space-y-4">
        {error && <Alert tone="danger">{error}</Alert>}
        <div className="grid gap-4 sm:grid-cols-2">
          <Field label={t('rolesPanel.name')} hint={t('rolesPanel.nameHint')} required>
            <Input
              value={draft.name}
              disabled={role !== null}
              onChange={(event) => setDraft({ ...draft, name: event.target.value.trim() })}
              placeholder="ml-reviewer"
            />
          </Field>
          <Field label={t('rolesPanel.scope')} required>
            <Select
              value={draft.scope}
              disabled={role !== null}
              onChange={(event) =>
                setDraft({
                  ...draft,
                  scope: event.target.value as Scope,
                  permissions: [],
                  read_only: false,
                })
              }
            >
              <option value="global">{t('rolesPanel.scopes.global')}</option>
              <option value="project">{t('rolesPanel.scopes.project')}</option>
            </Select>
          </Field>
          <Field label={t('rolesPanel.titleField')} required>
            <Input
              value={draft.title}
              onChange={(event) => setDraft({ ...draft, title: event.target.value })}
              maxLength={80}
            />
          </Field>
          <Field label={t('rolesPanel.descriptionColumn')}>
            <Textarea
              rows={2}
              value={draft.description ?? ''}
              onChange={(event) => setDraft({ ...draft, description: event.target.value || null })}
              maxLength={500}
            />
          </Field>
        </div>
        {draft.scope === 'global' && (
          <Switch
            checked={draft.read_only}
            onChange={(event) => setDraft({ ...draft, read_only: event.target.checked })}
            label={t('rolesPanel.readOnly')}
            description={t('rolesPanel.readOnlyHint')}
          />
        )}
        <div className="space-y-3" data-testid="role-permissions">
          <p className="text-xs text-ink-muted">
            {t(
              draft.scope === 'project'
                ? 'rolesPanel.projectPermissionsHint'
                : 'rolesPanel.globalPermissionsHint',
            )}
          </p>
          {groupByResource(available).map(([resource, codes]) => (
            <fieldset key={resource} className="rounded-panel border border-line p-3">
              <legend className="label-caps px-1">{t(`permissionResources.${resource}`)}</legend>
              <div className="grid gap-1.5 sm:grid-cols-2">
                {codes.map((code) => (
                  <Checkbox
                    key={code}
                    checked={
                      draft.permissions.includes(code) ||
                      (code === 'project:read' && draft.scope === 'project')
                    }
                    disabled={code === 'project:read' && draft.scope === 'project'}
                    onChange={(event) => toggle(code, event.target.checked)}
                    label={t(permissionKey(code))}
                  />
                ))}
              </div>
            </fieldset>
          ))}
        </div>
      </div>
    </Dialog>
  )
}
