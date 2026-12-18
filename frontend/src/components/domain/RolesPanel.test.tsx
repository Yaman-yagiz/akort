import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'
import i18n from '@/i18n'
import { renderWithProviders } from '@/test/utils'
import { useAuthStore } from '@/store/auth'
import type { RoleRecord } from '@/lib/types'
import { useToastStore } from '@/components/ui/feedback'
import { apiError, stubApi, type RecordedCall } from './lifecycle.testing'
import { RolesPanel } from './RolesPanel'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

const ROLES: RoleRecord[] = [
  {
    id: 'r-admin',
    name: 'admin',
    scope: 'global',
    title: 'Yonetici',
    description: null,
    permissions: ['users:manage', 'roles:manage'],
    is_builtin: true,
    read_only: false,
    assigned: 1,
  },
  {
    id: 'r-custom',
    name: 'ml-reviewer',
    scope: 'global',
    title: 'ML gozden gecirici',
    description: 'Denetim okur',
    permissions: ['audit:read'],
    is_builtin: false,
    read_only: true,
    assigned: 0,
  },
  {
    id: 'r-owner',
    name: 'owner',
    scope: 'project',
    title: 'Sahip',
    description: null,
    permissions: ['project:read', 'project:members'],
    is_builtin: true,
    read_only: false,
    assigned: 3,
  },
]

function signIn(manage: boolean): void {
  useAuthStore.setState({
    user: {
      id: 'u1',
      email: 'a@example.com',
      display_name: 'A',
      is_active: true,
      last_login_at: null,
      roles: [manage ? 'admin' : 'researcher'],
      permissions: {
        global: manage ? ['roles:read', 'roles:manage'] : ['roles:read'],
        all_projects: [],
        projects: {},
        read_only: false,
      },
    },
    isReady: true,
  })
}

describe('Roles and permissions panel', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('built-in roles are locked; a custom role is edited and deleted (roles:manage only)', async () => {
    signIn(true)
    stubApi({ '/v1/roles': ROLES, '/v1/roles/permissions': [] })
    renderWithProviders(<RolesPanel />)
    const panel = await screen.findByTestId('roles-panel')
    expect(await within(panel).findByText('ML gozden gecirici')).toBeInTheDocument()
    expect(within(panel).getByText(t('settings.roleNames.admin'))).toBeInTheDocument()
    expect(
      within(panel).getByRole('button', {
        name: t('rolesPanel.edit', { title: 'ML gozden gecirici' }),
      }),
    ).toBeInTheDocument()
    expect(
      within(panel).queryByRole('button', { name: t('rolesPanel.edit', { title: 'Yonetici' }) }),
    ).toBeNull()
    // Project roles tab.
    await userEvent.click(within(panel).getByRole('tab', { name: t('rolesPanel.scopes.project') }))
    expect(within(panel).getByText(t('settings.projectRoleNames.owner'))).toBeInTheDocument()
  })

  it('a new project role is created with the chosen permissions', async () => {
    signIn(true)
    const created = {
      ...ROLES[1]!,
      id: 'r-new',
      name: 'veri-ekibi',
      scope: 'project',
      title: 'Veri ekibi',
    }
    const { calls } = stubApi({
      '/v1/roles': ROLES,
      '/v1/roles/permissions': [],
      'POST /v1/roles': created,
    })
    renderWithProviders(<RolesPanel />)
    await userEvent.click(await screen.findByRole('button', { name: t('rolesPanel.create') }))
    const dialog = await screen.findByRole('dialog')
    await userEvent.type(within(dialog).getByPlaceholderText('ml-reviewer'), 'veri-ekibi')
    await userEvent.click(
      within(dialog).getByRole('button', { name: new RegExp(t('rolesPanel.scope')) }),
    )
    await userEvent.click(
      await screen.findByRole('option', { name: t('rolesPanel.scopes.project') }),
    )
    await userEvent.type(
      within(dialog).getByRole('textbox', { name: new RegExp(t('rolesPanel.titleField')) }),
      'Veri ekibi',
    )
    await userEvent.click(
      within(dialog).getByRole('switch', { name: t('permissions.dataset.write') }),
    )
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.save') }))
    await waitFor(() =>
      expect(calls.find((c) => c.method === 'POST' && c.path === '/v1/roles')?.body).toEqual({
        name: 'veri-ekibi',
        scope: 'project',
        title: 'Veri ekibi',
        description: null,
        permissions: ['dataset:write'],
        read_only: false,
      }),
    )
  })

  it('clicking a role name shows its permissions grouped by resource; a read-only note appears', async () => {
    signIn(false)
    stubApi({
      '/v1/roles': [
        ...ROLES,
        {
          ...ROLES[0]!,
          id: 'r-empty',
          name: 'bos-rol',
          title: 'Bos',
          is_builtin: false,
          permissions: [],
        },
      ],
      '/v1/roles/permissions': [],
    })
    renderWithProviders(<RolesPanel />)
    await userEvent.click(await screen.findByRole('button', { name: /^ML gozden gecirici/ }))
    const dialog = await screen.findByRole('dialog', { name: 'ML gozden gecirici' })
    expect(within(dialog).getByText('Denetim okur')).toBeInTheDocument()
    expect(within(dialog).getByText(t('rolesPanel.readOnlyHint'))).toBeInTheDocument()
    expect(within(dialog).getByText(t('permissionResources.audit'))).toBeInTheDocument()
    expect(within(dialog).getByText(t('permissions.audit.read'))).toBeInTheDocument()
    expect(within(dialog).getByText('audit:read')).toBeInTheDocument()
    await userEvent.click(
      within(dialog)
        .getAllByRole('button', { name: t('app.close') })
        .at(-1)!,
    )
    expect(screen.queryByRole('dialog')).toBeNull()

    // An unauthorized role shows an explanation instead of an empty list.
    await userEvent.click(screen.getByRole('button', { name: /^Bos/ }))
    expect(
      within(await screen.findByRole('dialog')).getByText(t('rolesPanel.noPermissions')),
    ).toBeInTheDocument()
  })

  it('a custom role is edited: name and scope are locked, PATCH sends only the editable fields', async () => {
    signIn(true)
    const { calls } = stubApi({
      '/v1/roles': ROLES,
      '/v1/roles/permissions': [],
      'PATCH /v1/roles/r-custom': (call: RecordedCall) => ({
        ...ROLES[1]!,
        ...(call.body as object),
      }),
    })
    useToastStore.setState({ toasts: [] })
    renderWithProviders(<RolesPanel />)
    await userEvent.click(
      await screen.findByRole('button', {
        name: t('rolesPanel.edit', { title: 'ML gozden gecirici' }),
      }),
    )
    const dialog = await screen.findByRole('dialog', {
      name: t('rolesPanel.edit', { title: 'ML gozden gecirici' }),
    })
    expect(within(dialog).getByPlaceholderText('ml-reviewer')).toBeDisabled()
    expect(within(dialog).getByPlaceholderText('ml-reviewer')).toHaveValue('ml-reviewer')
    expect(
      within(dialog).getByRole('button', { name: new RegExp(t('rolesPanel.scope')) }),
    ).toBeDisabled()

    const title = within(dialog).getByRole('textbox', {
      name: new RegExp(t('rolesPanel.titleField')),
    })
    await userEvent.clear(title)
    await userEvent.type(title, 'Denetim okuyucu')
    const description = within(dialog).getByLabelText(t('rolesPanel.descriptionColumn'))
    await userEvent.clear(description)
    await userEvent.type(description, 'Kullanicilari da gorur')
    await userEvent.click(within(dialog).getByRole('switch', { name: /^Read-only/ }))
    await userEvent.click(within(dialog).getByRole('switch', { name: t('permissions.audit.read') }))
    await userEvent.click(within(dialog).getByRole('switch', { name: t('permissions.users.read') }))
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.save') }))

    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        tone: 'ok',
        title: t('rolesPanel.updated', { title: 'Denetim okuyucu' }),
      }),
    )
    expect(calls.find((call) => call.method === 'PATCH')?.body).toEqual({
      title: 'Denetim okuyucu',
      description: 'Kullanicilari da gorur',
      permissions: ['users:read'],
      read_only: false,
    })
    expect(screen.queryByRole('dialog')).toBeNull()
  })

  it('not saved with an invalid name; a server rejection is shown in the dialog', async () => {
    signIn(true)
    stubApi({
      '/v1/roles': ROLES,
      '/v1/roles/permissions': [],
      'POST /v1/roles': apiError(409, 'role_exists_for_test', 'Bu rol adi kullaniliyor.'),
    })
    renderWithProviders(<RolesPanel />)
    await userEvent.click(await screen.findByRole('button', { name: t('rolesPanel.create') }))
    const dialog = await screen.findByRole('dialog')
    const save = within(dialog).getByRole('button', { name: t('app.save') })
    // A name starting with an uppercase letter breaks the rule.
    await userEvent.type(within(dialog).getByPlaceholderText('ml-reviewer'), 'Ekip')
    await userEvent.type(
      within(dialog).getByRole('textbox', { name: new RegExp(t('rolesPanel.titleField')) }),
      'Ekip rolu',
    )
    expect(save).toBeDisabled()
    await userEvent.clear(within(dialog).getByPlaceholderText('ml-reviewer'))
    await userEvent.type(within(dialog).getByPlaceholderText('ml-reviewer'), 'ml-reviewer')
    await userEvent.click(save)
    expect(await within(dialog).findByText('Bu rol adi kullaniliyor.')).toBeInTheDocument()
    // The inputs are kept.
    expect(within(dialog).getByPlaceholderText('ml-reviewer')).toHaveValue('ml-reviewer')
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.cancel') }))
    expect(screen.queryByRole('dialog')).toBeNull()
  })

  it('the permission list offers only the codes in the server catalog', async () => {
    signIn(true)
    stubApi({
      '/v1/roles': ROLES,
      '/v1/roles/permissions': [
        { code: 'audit:read', scope: 'global', description: '', read: true },
        { code: 'dataset:write', scope: 'project', description: '', read: false },
      ],
    })
    renderWithProviders(<RolesPanel />)
    await userEvent.click(await screen.findByRole('button', { name: t('rolesPanel.create') }))
    const permissions = within(await screen.findByRole('dialog')).getByTestId('role-permissions')
    await waitFor(() => expect(within(permissions).getAllByRole('switch')).toHaveLength(2))
    expect(
      within(permissions).getByRole('switch', { name: t('permissions.audit.read') }),
    ).toBeInTheDocument()
    expect(
      within(permissions).queryByRole('switch', { name: t('permissions.users.manage') }),
    ).toBeNull()
  })

  it('cancelling the delete dialog does not delete the role', async () => {
    signIn(true)
    const { calls } = stubApi({ '/v1/roles': ROLES, '/v1/roles/permissions': [] })
    renderWithProviders(<RolesPanel />)
    await userEvent.click(
      await screen.findByRole('button', {
        name: t('rolesPanel.delete', { title: 'ML gozden gecirici' }),
      }),
    )
    const dialog = await screen.findByRole('dialog')
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.cancel') }))
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(calls.some((call) => call.method === 'DELETE')).toBe(false)
  })

  it('a custom role is deleted: the role name is typed, DELETE is sent; rejection and success are reported', async () => {
    signIn(true)
    let refuse = true
    const { calls } = stubApi({
      '/v1/roles': ROLES,
      '/v1/roles/permissions': [],
      'DELETE /v1/roles/r-custom': () =>
        refuse ? apiError(409, 'role_in_use_for_test', 'Rol hala atanmis.') : ROLES[1],
    })
    useToastStore.setState({ toasts: [] })
    renderWithProviders(<RolesPanel />)
    await userEvent.click(
      await screen.findByRole('button', {
        name: t('rolesPanel.delete', { title: 'ML gozden gecirici' }),
      }),
    )
    const dialog = await screen.findByRole('dialog', {
      name: t('rolesPanel.delete', { title: 'ML gozden gecirici' }),
    })
    const confirm = within(dialog).getByRole('button', { name: t('app.confirm') })
    expect(confirm).toBeDisabled()
    await userEvent.type(within(dialog).getByRole('textbox'), 'ml-reviewer')
    await userEvent.click(confirm)
    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        tone: 'danger',
        title: 'Rol hala atanmis.',
      }),
    )
    expect(screen.getByRole('dialog')).toBeInTheDocument()

    refuse = false
    await userEvent.click(confirm)
    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        tone: 'ok',
        title: t('rolesPanel.deleted', { title: 'ML gozden gecirici' }),
      }),
    )
    expect(calls.filter((call) => call.method === 'DELETE')).toHaveLength(2)
    expect(screen.queryByRole('dialog')).toBeNull()
  })

  it('read-only without roles:manage', async () => {
    signIn(false)
    stubApi({ '/v1/roles': ROLES, '/v1/roles/permissions': [] })
    renderWithProviders(<RolesPanel />)
    expect(await screen.findByText('ML gozden gecirici')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: t('rolesPanel.create') })).toBeNull()
    expect(
      screen.queryByRole('button', { name: t('rolesPanel.edit', { title: 'ML gozden gecirici' }) }),
    ).toBeNull()
  })
})
