import { Pencil, ShieldOff, Trash2 } from 'lucide-react'
import { useEffect, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { ApiTokensPanel } from '@/components/domain/ApiTokensPanel'
import { ConfirmDeleteDialog } from '@/components/domain/ConfirmDialog'
import { CredentialsPanel } from '@/components/domain/CredentialsPanel'
import { EditUserDialog } from '@/components/domain/EditUserDialog'
import { MfaPanel } from '@/components/domain/Mfa'
import { RolesPanel } from '@/components/domain/RolesPanel'
import { WebhooksPanel } from '@/components/domain/WebhooksPanel'
import { SUPPORTED_LANGUAGES, changeLanguage, type LanguageCode } from '@/i18n'
import { PageBody, PageHeader } from '@/components/layout/AppShell'
import {
  Alert,
  Badge,
  Button,
  Code,
  Dialog,
  Field,
  Input,
  Panel,
  PanelBody,
  PanelHeader,
  SegmentedControl,
  Select,
  toast,
} from '@/components/ui'
import { DataTable, KeyValue, Pagination } from '@/components/ui/table'
import { useRoles } from '@/hooks/enterprise'
import { useApiDocsAvailable, useInfrastructure, useUsers } from '@/hooks/queries'
import { ApiError, api, tokenStorage } from '@/lib/api'
import { formatDateTime } from '@/lib/format'
import { globalRoleOptions, roleTitle } from '@/lib/roles'
import { useAuthStore } from '@/store/auth'
import { useUiStore } from '@/store/ui'
import type { RoleName, TokenResponse, User } from '@/lib/types'

export default function SettingsPage() {
  const { t, i18n } = useTranslation()
  const user = useAuthStore((state) => state.user)
  // Sections by permission (RBAC): user list `users:read`, managing them
  // `users:manage`, webhooks `webhooks:manage`, roles `roles:read`.
  const canReadUsers = useAuthStore((state) => state.can('users:read', null))
  const isAdmin = useAuthStore((state) => state.can('users:manage', null))
  const canWebhooks = useAuthStore((state) => state.can('webhooks:manage', null))
  const canRoles = useAuthStore((state) => state.can('roles:read', null))
  const { data: roles } = useRoles(canRoles)
  const theme = useUiStore((state) => state.theme)
  const setTheme = useUiStore((state) => state.setTheme)
  const density = useUiStore((state) => state.density)
  const setDensity = useUiStore((state) => state.setDensity)
  // Users are paginated on the SERVER: a single request used to bring only the
  // server default (50) users, and the 51st user never showed.
  const [userPage, setUserPage] = useState({ limit: 10, offset: 0 })
  const { data: users, refetch } = useUsers(canReadUsers, userPage)
  // When the last user on the last page is deleted, it does not stay on an empty page.
  useEffect(() => {
    if (users && users.items.length === 0 && userPage.offset > 0) {
      setUserPage((page) => ({ ...page, offset: Math.max(0, page.offset - page.limit) }))
    }
  }, [users, userPage.offset])
  // Only the provider and GPU name are shown: no polling needed.
  const apiDocs = useApiDocsAvailable()
  const { data: infrastructure } = useInfrastructure({
    refetchInterval: false,
    staleTime: 5 * 60_000,
  })

  const [passwordOpen, setPasswordOpen] = useState(false)
  const [userOpen, setUserOpen] = useState(false)
  const [userToDelete, setUserToDelete] = useState<User | null>(null)
  const [userToEdit, setUserToEdit] = useState<User | null>(null)
  const [deleting, setDeleting] = useState(false)
  const [mfaToReset, setMfaToReset] = useState<User | null>(null)
  const [resetting, setResetting] = useState(false)
  const [current, setCurrent] = useState('')
  const [next, setNext] = useState('')
  const [newEmail, setNewEmail] = useState('')
  const [newName, setNewName] = useState('')
  const [newPassword, setNewPassword] = useState('')
  const [newRole, setNewRole] = useState<RoleName>('researcher')
  // The two dialogs used to share one `error` state: a rejection in the password dialog
  // showed in the user-creation dialog (and on reopening).
  const [passwordError, setPasswordError] = useState<string | null>(null)
  const [userError, setUserError] = useState<string | null>(null)
  const closePassword = () => {
    setPasswordOpen(false)
    setPasswordError(null)
  }
  const closeUser = () => {
    setUserOpen(false)
    setUserError(null)
  }

  async function changePassword() {
    setPasswordError(null)
    try {
      // When the password changes the server closes all sessions; this session
      // continues with the new tokens that come with the response.
      const session = await api.post<TokenResponse>('/v1/auth/change-password', {
        current_password: current,
        new_password: next,
      })
      tokenStorage.set(session)
      toast('ok', t('auth.passwordChanged'), t('auth.otherSessionsClosed'))
      setPasswordOpen(false)
      setCurrent('')
      setNext('')
    } catch (exception) {
      setPasswordError(exception instanceof ApiError ? exception.message : t('errors.unknown'))
    }
  }

  async function deleteUser(confirmName: string) {
    if (!userToDelete) return
    setDeleting(true)
    try {
      await api.delete(`/v1/users/${userToDelete.id}`, { confirm_name: confirmName })
      setUserToDelete(null)
      await refetch()
      toast('ok', t('settings.userDeleted'))
    } catch (error) {
      toast('danger', error instanceof ApiError ? error.message : t('errors.unknown'))
    } finally {
      setDeleting(false)
    }
  }

  async function resetMfa(confirmName: string) {
    if (!mfaToReset) return
    setResetting(true)
    try {
      await api.post(`/v1/users/${mfaToReset.id}/mfa/reset`, { confirm_name: confirmName })
      setMfaToReset(null)
      await refetch()
      toast('ok', t('settings.mfa.resetDone'))
    } catch (error) {
      toast('danger', error instanceof ApiError ? error.message : t('errors.unknown'))
    } finally {
      setResetting(false)
    }
  }

  async function createUser() {
    setUserError(null)
    try {
      await api.post('/v1/users', {
        email: newEmail,
        password: newPassword,
        display_name: newName,
        roles: [newRole],
      })
      toast('ok', t('settings.userCreated'))
      setUserOpen(false)
      setNewEmail('')
      setNewName('')
      setNewPassword('')
      void refetch()
    } catch (exception) {
      setUserError(exception instanceof ApiError ? exception.message : t('errors.unknown'))
    }
  }

  return (
    <>
      <PageHeader title={t('settings.title')} description={t('settings.subtitle')} />
      <PageBody className="space-y-4">
        <div className="grid gap-4 lg:grid-cols-2">
          <Panel>
            <PanelHeader
              title={t('settings.account')}
              actions={
                <Button size="sm" variant="secondary" onClick={() => setPasswordOpen(true)}>
                  {t('auth.changePassword')}
                </Button>
              }
            />
            <PanelBody>
              <KeyValue
                items={[
                  { label: t('settings.displayName'), value: user?.display_name ?? '—' },
                  { label: t('auth.email'), value: user?.email ?? '—' },
                  {
                    label: t('settings.roles'),
                    value: (
                      <span className="flex gap-1">
                        {user?.roles.map((role) => (
                          <Badge key={role} tone={role === 'admin' ? 'signal' : 'neutral'}>
                            {roleTitle(t, 'global', role, roles)}
                          </Badge>
                        ))}
                      </span>
                    ),
                  },
                  { label: t('settings.lastLogin'), value: formatDateTime(user?.last_login_at) },
                ]}
              />
            </PanelBody>
          </Panel>

          <MfaPanel />

          <Panel>
            <PanelHeader title={t('settings.appearance')} />
            <PanelBody className="space-y-3">
              <Field label={t('settings.appearance')}>
                <Select
                  value={theme}
                  onChange={(event) => setTheme(event.target.value as 'dark' | 'light')}
                >
                  <option value="dark">{t('app.theme.dark')}</option>
                  <option value="light">{t('app.theme.light')}</option>
                </Select>
              </Field>
              <Field label={t('settings.density')} hint={t('settings.densityHint')}>
                <SegmentedControl
                  aria-label={t('settings.density')}
                  value={density}
                  onValueChange={setDensity}
                  options={[
                    { value: 'comfortable', label: t('settings.densityOptions.comfortable') },
                    { value: 'compact', label: t('settings.densityOptions.compact') },
                  ]}
                />
              </Field>
              <Field label={t('settings.language')} hint={t('settings.languageHint')}>
                <Select
                  value={i18n.resolvedLanguage ?? i18n.language}
                  onChange={(event) => changeLanguage(event.target.value as LanguageCode)}
                >
                  {SUPPORTED_LANGUAGES.map((language) => (
                    <option key={language.code} value={language.code}>
                      {language.label}
                    </option>
                  ))}
                </Select>
              </Field>
            </PanelBody>
          </Panel>
        </div>

        <CredentialsPanel />

        <ApiTokensPanel />

        {canWebhooks && <WebhooksPanel />}

        {canRoles && <RolesPanel />}

        <Panel>
          <PanelHeader title={t('settings.system')} />
          <PanelBody>
            <KeyValue
              columns={3}
              items={[
                { label: t('settings.version'), value: <Code>{__APP_VERSION__}</Code> },
                {
                  label: t('settings.computeProvider'),
                  value: <Code>{infrastructure?.compute_provider ?? '—'}</Code>,
                },
                {
                  label: t('infrastructure.gpuModel'),
                  // Node with a fresh heartbeat: list order (first record) does not tell the active
                  // machine.
                  value:
                    infrastructure?.nodes.find((node) => !node.heartbeat_stale && node.gpu_model)
                      ?.gpu_model ??
                    infrastructure?.nodes[0]?.gpu_model ??
                    '—',
                },
                // Docs may be off in prod (API_DOCS_ENABLED): the row then says so.
                {
                  label: t('settings.apiDocs'),
                  value: apiDocs ? (
                    <a href="/api/docs" className="text-signal hover:underline">
                      {'/api/docs'}
                    </a>
                  ) : (
                    <span className="text-ink-muted">{t('settings.apiDocsDisabled')}</span>
                  ),
                },
              ]}
            />
          </PanelBody>
        </Panel>

        {canReadUsers && (
          <Panel>
            <PanelHeader
              title={t('settings.users')}
              actions={
                isAdmin ? (
                  <Button size="sm" variant="primary" onClick={() => setUserOpen(true)}>
                    {t('settings.createUser')}
                  </Button>
                ) : undefined
              }
            />
            <DataTable
              columns={[
                {
                  key: 'name',
                  header: t('settings.displayName'),
                  cell: (row: User) => row.display_name,
                },
                { key: 'email', header: t('auth.email'), cell: (row: User) => row.email },
                {
                  key: 'roles',
                  header: t('settings.roles'),
                  cell: (row: User) => (
                    <span className="flex flex-wrap gap-1">
                      {row.roles.map((role) => (
                        <Badge key={role} tone={role === 'admin' ? 'signal' : 'neutral'}>
                          {roleTitle(t, 'global', role, roles)}
                        </Badge>
                      ))}
                    </span>
                  ),
                },
                {
                  key: 'active',
                  header: t('settings.active'),
                  cell: (row: User) => (
                    <Badge tone={row.is_active ? 'ok' : 'danger'}>
                      {row.is_active ? t('app.yes') : t('app.no')}
                    </Badge>
                  ),
                },
                {
                  key: 'mfa',
                  header: t('settings.mfa.column'),
                  cell: (row: User) =>
                    row.auth_provider && row.auth_provider !== 'local' ? (
                      <Badge tone="neutral">{t('settings.mfa.ssoBadge')}</Badge>
                    ) : (
                      <Badge tone={row.mfa_enabled ? 'ok' : 'neutral'}>
                        {row.mfa_enabled ? t('settings.mfa.on') : t('settings.mfa.off')}
                      </Badge>
                    ),
                },
                {
                  key: 'last',
                  header: t('settings.lastLogin'),
                  cell: (row: User) => (
                    <span className="text-2xs">{formatDateTime(row.last_login_at)}</span>
                  ),
                },
                {
                  key: 'actions',
                  header: '',
                  align: 'right',
                  // The delete-yourself button is NEVER shown: the server rejects it too,
                  // but offering a clickable button and then failing is bad
                  // behaviour.
                  cell: (row: User) =>
                    row.id === user?.id || !isAdmin ? null : (
                      <span className="inline-flex gap-1">
                        <Button
                          size="icon"
                          variant="ghost"
                          aria-label={t('settings.editUser')}
                          title={t('settings.editUser')}
                          onClick={() => setUserToEdit(row)}
                        >
                          <Pencil className="h-4 w-4" />
                        </Button>
                        {/* The MFA of a user who lost their device is removed. */}
                        {row.mfa_enabled && (
                          <Button
                            size="icon"
                            variant="ghost"
                            aria-label={t('settings.mfa.adminReset')}
                            title={t('settings.mfa.adminReset')}
                            onClick={() => setMfaToReset(row)}
                          >
                            <ShieldOff className="h-4 w-4" />
                          </Button>
                        )}
                        <Button
                          size="icon"
                          variant="ghost"
                          className="text-danger hover:bg-danger/10"
                          aria-label={t('settings.deleteUser')}
                          title={t('settings.deleteUser')}
                          onClick={() => setUserToDelete(row)}
                        >
                          <Trash2 className="h-4 w-4" />
                        </Button>
                      </span>
                    ),
                },
              ]}
              rows={users?.items ?? []}
              rowKey={(row) => row.id}
            />
            <Pagination
              total={users?.total ?? 0}
              limit={userPage.limit}
              offset={userPage.offset}
              onChange={(offset) => setUserPage((page) => ({ ...page, offset }))}
              onLimitChange={(limit) => setUserPage({ limit, offset: 0 })}
            />
          </Panel>
        )}
      </PageBody>

      <ConfirmDeleteDialog
        open={userToDelete !== null}
        onClose={() => setUserToDelete(null)}
        onConfirm={(confirmName) => void deleteUser(confirmName)}
        title={t('settings.deleteUser')}
        description={t('settings.deleteUserWarning')}
        // The display name is NOT unique; the email is asked to be typed so the
        // wrong one of two same-name accounts is not deleted.
        expectedName={userToDelete?.email ?? ''}
        loading={deleting}
      />

      <EditUserDialog
        user={userToEdit}
        onClose={() => setUserToEdit(null)}
        onSaved={() => void refetch()}
      />

      <ConfirmDeleteDialog
        open={mfaToReset !== null}
        onClose={() => setMfaToReset(null)}
        onConfirm={(confirmName) => void resetMfa(confirmName)}
        title={t('settings.mfa.adminResetTitle')}
        description={t('settings.mfa.adminResetDescription')}
        expectedName={mfaToReset?.email ?? ''}
        loading={resetting}
      />

      <Dialog
        open={passwordOpen}
        onClose={closePassword}
        title={t('auth.changePassword')}
        footer={
          <>
            <Button variant="ghost" onClick={closePassword}>
              {t('app.cancel')}
            </Button>
            <Button variant="primary" disabled={next.length < 8} onClick={changePassword}>
              {t('app.save')}
            </Button>
          </>
        }
      >
        <div className="space-y-4">
          {passwordError && <Alert tone="danger">{passwordError}</Alert>}
          <Field label={t('auth.currentPassword')} required>
            <Input
              type="password"
              value={current}
              onChange={(event) => setCurrent(event.target.value)}
            />
          </Field>
          <Field label={t('auth.newPassword')} hint={t('auth.passwordMin')} required>
            <Input type="password" value={next} onChange={(event) => setNext(event.target.value)} />
          </Field>
        </div>
      </Dialog>

      <Dialog
        open={userOpen}
        onClose={closeUser}
        title={t('settings.createUser')}
        footer={
          <>
            <Button variant="ghost" onClick={closeUser}>
              {t('app.cancel')}
            </Button>
            <Button
              variant="primary"
              disabled={!newEmail || newPassword.length < 8 || !newName}
              onClick={createUser}
            >
              {t('app.create')}
            </Button>
          </>
        }
      >
        <div className="space-y-4">
          {userError && <Alert tone="danger">{userError}</Alert>}
          <Field label={t('auth.email')} required>
            <Input
              type="email"
              value={newEmail}
              onChange={(event) => setNewEmail(event.target.value)}
            />
          </Field>
          <Field label={t('settings.displayName')} required>
            <Input value={newName} onChange={(event) => setNewName(event.target.value)} />
          </Field>
          <Field label={t('auth.password')} hint={t('auth.passwordMin')} required>
            <Input
              type="password"
              value={newPassword}
              onChange={(event) => setNewPassword(event.target.value)}
            />
          </Field>
          <Field label={t('settings.roles')} required>
            <Select
              value={newRole}
              onChange={(event) => setNewRole(event.target.value as RoleName)}
            >
              {globalRoleOptions(roles).map((role) => (
                <option key={role} value={role}>
                  {roleTitle(t, 'global', role, roles)}
                </option>
              ))}
            </Select>
          </Field>
        </div>
      </Dialog>
    </>
  )
}
