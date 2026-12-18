import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { ProjectGovernanceDialog } from './ProjectGovernanceDialog'
import i18n from '@/i18n'
import { renderWithProviders } from '@/test/utils'
import { PROJECT_ID, apiError, stubApi } from './lifecycle.testing'
import { useAuthStore } from '@/store/auth'
import { useToastStore } from '@/components/ui/feedback'
import { formatDecimal } from '@/lib/format'
import type { Project } from '@/lib/types'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

const PROJECT: Project = {
  id: PROJECT_ID,
  org_id: 'org-1',
  name: 'Cyber',
  slug: 'cyber',
  description: null,
  domain: 'cybersecurity',
  created_at: '2026-09-20T10:00:00Z',
  updated_at: '2026-09-20T10:00:00Z',
  created_by_id: 'u-owner',
  require_two_person: false,
  quota_gpu_hours_month: null,
  quota_storage_gb: null,
}

function signInAsViewer(): void {
  useAuthStore.setState({
    user: {
      id: 'u-viewer',
      email: 'viewer@example.com',
      display_name: 'Viewer',
      is_active: true,
      last_login_at: null,
      roles: ['viewer'],
    },
    isReady: true,
  })
}

function mount() {
  return renderWithProviders(<ProjectGovernanceDialog project={PROJECT} onClose={() => {}} />)
}

describe('Governance dialog: loading, permission, error and empty state are separate', () => {
  beforeEach(() => signInAsViewer())
  afterEach(() => vi.unstubAllGlobals())

  it('quota 403: the skeleton does not spin forever, says "you do not have permission"', async () => {
    stubApi({
      [`/v1/projects/${PROJECT_ID}/quota`]: apiError(
        403,
        'forbidden',
        'Bu projeye erisiminiz yok.',
      ),
    })
    mount()
    const dialog = await screen.findByRole('dialog')
    expect(await within(dialog).findByText(t('projects.governanceForbidden'))).toBeInTheDocument()
    expect(dialog.querySelector('[aria-busy="true"]')).toBeNull()
    // Retrying does not help on a permission error.
    expect(within(dialog).queryByRole('button', { name: t('app.retry') })).toBeNull()
  })

  it('members 403: a permission message, NOT "No members yet"', async () => {
    stubApi({
      [`/v1/projects/${PROJECT_ID}/quota`]: apiError(403, 'forbidden', 'yok'),
      [`/v1/projects/${PROJECT_ID}/members`]: apiError(403, 'forbidden', 'yok'),
    })
    mount()
    await userEvent.click(await screen.findByRole('tab', { name: t('enterprise.members.tab') }))
    expect(await screen.findByText(t('projects.governanceForbidden'))).toBeInTheDocument()
    expect(screen.queryByText(t('enterprise.members.empty'))).toBeNull()
  })

  it('empty state while members are empty (200 []); no empty state while loading', async () => {
    let release: (value: unknown) => void = () => {}
    const pending = new Promise((resolve) => {
      release = resolve
    })
    stubApi({
      [`/v1/projects/${PROJECT_ID}/quota`]: {
        gpu_hours: 0,
        storage_gb: 0,
        limits: { gpu_hours_month: null, storage_gb: null },
        exceeded: [],
      },
      [`/v1/projects/${PROJECT_ID}/members`]: [],
    })
    // The members request is held until it is released (loading state).
    const inner = globalThis.fetch
    vi.stubGlobal('fetch', async (input: RequestInfo | URL, init?: RequestInit) => {
      if (String(input).includes('/members')) await pending
      return inner(input, init)
    })
    mount()
    await userEvent.click(await screen.findByRole('tab', { name: t('enterprise.members.tab') }))
    // "No members" is not said before the request finishes.
    expect(screen.queryByText(t('enterprise.members.empty'))).toBeNull()
    release(null)
    expect(await screen.findByText(t('enterprise.members.empty'))).toBeInTheDocument()
    expect(screen.queryByText(t('projects.governanceForbidden'))).toBeNull()
  })

  it('other errors (500) offer a retry and request again', async () => {
    let attempts = 0
    const { calls } = stubApi({
      [`/v1/projects/${PROJECT_ID}/quota`]: () => {
        attempts += 1
        return attempts === 1
          ? apiError(500, 'internal', 'Sunucu hatasi')
          : {
              gpu_hours: 1.5,
              storage_gb: 2,
              limits: { gpu_hours_month: null, storage_gb: null },
              exceeded: [],
            }
      },
    })
    mount()
    const retry = await screen.findByRole('button', { name: t('app.retry') })
    expect(screen.getByText(t('projects.governanceLoadFailed'))).toBeInTheDocument()
    await userEvent.click(retry)
    await waitFor(() =>
      expect(calls.filter((call) => call.path.endsWith('/quota'))).toHaveLength(2),
    )
    expect(await screen.findByText(t('enterprise.governance.gpuUsed'))).toBeInTheDocument()
  })
})

const QUOTA = {
  period_start: '2026-10-01T00:00:00Z',
  gpu_hours: 0,
  running_runs_counted: 0,
  storage_bytes: 0,
  storage_gb: 0,
  limits: { gpu_hours_month: null, storage_gb: null },
  exceeded: [],
}

describe('Governance dialog: saving the rule and quotas', () => {
  afterEach(() => vi.unstubAllGlobals())
  beforeEach(() => {
    useToastStore.setState({ toasts: [] })
    useAuthStore.setState({
      user: {
        id: 'u-admin',
        email: 'admin@example.com',
        display_name: 'Admin',
        is_active: true,
        last_login_at: null,
        roles: ['admin'],
      },
      isReady: true,
    })
  })

  const gpuInput = () => screen.getByRole('textbox', { name: t('enterprise.governance.gpuQuota') })
  const storageInput = () =>
    screen.getByRole('textbox', { name: t('enterprise.governance.storageQuota') })

  it('an admin saves the rule and quotas: a decimal with a comma is accepted, an empty field goes as unlimited', async () => {
    const { calls } = stubApi({
      [`/v1/projects/${PROJECT_ID}/quota`]: {
        ...QUOTA,
        gpu_hours: 14,
        storage_gb: 3.5,
        limits: { gpu_hours_month: 10, storage_gb: null },
        exceeded: ['gpu_hours_month'],
      },
      [`PUT /v1/projects/${PROJECT_ID}/governance`]: { ...PROJECT, require_two_person: true },
    })
    renderWithProviders(
      <ProjectGovernanceDialog project={{ ...PROJECT, quota_storage_gb: 50 }} onClose={() => {}} />,
    )
    // Shown with the usage limit, and marked if exceeded.
    expect(await screen.findByText(t('enterprise.governance.exceeded'))).toBeInTheDocument()
    expect(screen.getByText(`/ ${formatDecimal(10, 2)}`, { exact: false })).toBeInTheDocument()
    expect(storageInput()).toHaveValue('50')

    await userEvent.click(
      screen.getByRole('switch', { name: new RegExp(t('enterprise.governance.twoPerson')) }),
    )
    await userEvent.type(gpuInput(), '12,5')
    await userEvent.clear(storageInput())
    await userEvent.click(screen.getByRole('button', { name: t('app.save') }))

    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        tone: 'ok',
        title: t('enterprise.governance.saved'),
      }),
    )
    expect(calls.find((call) => call.method === 'PUT')?.body).toEqual({
      require_two_person: true,
      quota_gpu_hours_month: 12.5,
      quota_storage_gb: null,
    })
  })

  it('a non-numeric or negative quota is not saved; the reason is written under the field', async () => {
    const { calls } = stubApi({ [`/v1/projects/${PROJECT_ID}/quota`]: QUOTA })
    renderWithProviders(
      <ProjectGovernanceDialog
        project={{ ...PROJECT, quota_gpu_hours_month: 40 }}
        onClose={() => {}}
      />,
    )
    const save = await screen.findByRole('button', { name: t('app.save') })
    await userEvent.clear(gpuInput())
    await userEvent.type(gpuInput(), '12 saat')
    expect(screen.getByText(t('enterprise.governance.invalidLimit'))).toBeInTheDocument()
    expect(save).toBeDisabled()
    await userEvent.clear(gpuInput())
    await userEvent.type(gpuInput(), '-3')
    expect(save).toBeDisabled()
    await userEvent.type(storageInput(), 'cok')
    expect(screen.getAllByText(t('enterprise.governance.invalidLimit'))).toHaveLength(2)
    await userEvent.clear(gpuInput())
    await userEvent.clear(storageInput())
    expect(screen.queryByText(t('enterprise.governance.invalidLimit'))).toBeNull()
    expect(save).toBeEnabled()
    expect(calls.some((call) => call.method === 'PUT')).toBe(false)
  })

  it('a save rejection is shown in the dialog', async () => {
    stubApi({
      [`/v1/projects/${PROJECT_ID}/quota`]: QUOTA,
      [`PUT /v1/projects/${PROJECT_ID}/governance`]: apiError(
        409,
        'quota_below_usage_for_test',
        'Kota mevcut kullanimin altinda.',
      ),
    })
    mount()
    await userEvent.type(await waitFor(gpuInput), '1')
    await userEvent.click(screen.getByRole('button', { name: t('app.save') }))
    expect(await screen.findByText('Kota mevcut kullanimin altinda.')).toBeInTheDocument()
    expect(useToastStore.getState().toasts).toHaveLength(0)
  })

  it('a non-admin user cannot change the rule and quotas', async () => {
    signInAsViewer()
    stubApi({ [`/v1/projects/${PROJECT_ID}/quota`]: QUOTA })
    mount()
    expect(await screen.findByText(t('enterprise.governance.adminOnly'))).toBeInTheDocument()
    expect(
      screen.getByRole('switch', { name: new RegExp(t('enterprise.governance.twoPerson')) }),
    ).toBeDisabled()
    expect(gpuInput()).toBeDisabled()
    expect(screen.queryByRole('button', { name: t('app.save') })).toBeNull()
  })
})

describe('Governance dialog: project roles (RBAC)', () => {
  afterEach(() => vi.unstubAllGlobals())

  function signInAsOwner(): void {
    useAuthStore.setState({
      user: {
        id: 'u-owner',
        email: 'owner@example.com',
        display_name: 'Sahip',
        is_active: true,
        last_login_at: null,
        roles: ['researcher'],
        permissions: {
          global: ['projects:create'],
          all_projects: [],
          projects: { [PROJECT_ID]: ['project:read', 'project:members', 'project:archive'] },
          read_only: false,
        },
      },
      isReady: true,
    })
  }

  const MEMBERS = [
    {
      user_id: 'u-owner',
      email: 'owner@example.com',
      display_name: 'Sahip',
      roles: ['researcher'],
      project_role: 'owner',
      auth_provider: 'local',
      added_at: '2026-10-15T10:00:00Z',
    },
    {
      user_id: 'u-2',
      email: 'ayse@example.com',
      display_name: 'Ayse',
      roles: ['viewer'],
      project_role: 'viewer',
      auth_provider: 'local',
      added_at: '2026-10-15T10:00:00Z',
    },
  ]

  it("the owner changes a member's project role and adds a new member with the chosen role", async () => {
    signInAsOwner()
    const { calls } = stubApi({
      [`/v1/projects/${PROJECT_ID}/quota`]: {
        period_start: '2026-10-01T00:00:00Z',
        gpu_hours: 0,
        running_runs_counted: 0,
        storage_bytes: 0,
        storage_gb: 0,
        limits: { gpu_hours_month: null, storage_gb: null },
        exceeded: [],
      },
      [`/v1/projects/${PROJECT_ID}/members`]: MEMBERS,
      '/v1/roles': [],
      [`PATCH /v1/projects/${PROJECT_ID}/members/u-2`]: {
        user_id: 'u-2',
        project_role: 'approver',
      },
      [`POST /v1/projects/${PROJECT_ID}/members`]: {
        user_id: 'u-3',
        email: 'yeni@example.com',
        added: true,
        project_role: 'maintainer',
      },
    })
    mount()
    await userEvent.click(await screen.findByRole('tab', { name: t('enterprise.members.tab') }))
    const roleSelect = await screen.findByRole('button', {
      name: new RegExp(t('enterprise.members.projectRoleFor', { email: 'ayse@example.com' })),
    })
    await userEvent.click(roleSelect)
    await userEvent.click(
      await screen.findByRole('option', { name: t('settings.projectRoleNames.approver') }),
    )
    await waitFor(() =>
      expect(calls.find((c) => c.method === 'PATCH')?.body).toEqual({ role: 'approver' }),
    )

    await userEvent.type(
      screen.getByPlaceholderText(t('enterprise.members.emailPlaceholder')),
      'yeni@example.com',
    )
    await userEvent.click(screen.getByRole('button', { name: t('enterprise.members.projectRole') }))
    await userEvent.click(
      await screen.findByRole('option', { name: t('settings.projectRoleNames.maintainer') }),
    )
    await userEvent.click(screen.getByRole('button', { name: t('enterprise.members.add') }))
    await waitFor(() =>
      expect(calls.find((c) => c.method === 'POST' && c.path.endsWith('/members'))?.body).toEqual({
        email: 'yeni@example.com',
        role: 'maintainer',
      }),
    )
  })

  it('role change and member add rejections are shown to the user; the typed email is kept', async () => {
    signInAsOwner()
    useToastStore.setState({ toasts: [] })
    stubApi({
      [`/v1/projects/${PROJECT_ID}/quota`]: QUOTA,
      [`/v1/projects/${PROJECT_ID}/members`]: MEMBERS,
      '/v1/roles': [],
      [`PATCH /v1/projects/${PROJECT_ID}/members/u-2`]: apiError(
        409,
        'last_owner_for_test',
        'Projenin son sahibi degistirilemez.',
      ),
      [`POST /v1/projects/${PROJECT_ID}/members`]: apiError(
        404,
        'user_not_found_for_test',
        'Bu e-postayla kullanici yok.',
      ),
    })
    mount()
    await userEvent.click(await screen.findByRole('tab', { name: t('enterprise.members.tab') }))
    await userEvent.click(
      await screen.findByRole('button', {
        name: new RegExp(t('enterprise.members.projectRoleFor', { email: 'ayse@example.com' })),
      }),
    )
    await userEvent.click(
      await screen.findByRole('option', { name: t('settings.projectRoleNames.owner') }),
    )
    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        tone: 'danger',
        title: 'Projenin son sahibi degistirilemez.',
      }),
    )

    const email = screen.getByPlaceholderText(t('enterprise.members.emailPlaceholder'))
    await userEvent.type(email, 'yok@example.com')
    // The form also submits with Enter.
    await userEvent.type(email, '{Enter}')
    expect(await screen.findByText('Bu e-postayla kullanici yok.')).toBeInTheDocument()
    expect(email).toHaveValue('yok@example.com')
  })

  it('a successful add shows a notification and clears the field', async () => {
    signInAsOwner()
    useToastStore.setState({ toasts: [] })
    stubApi({
      [`/v1/projects/${PROJECT_ID}/quota`]: QUOTA,
      [`/v1/projects/${PROJECT_ID}/members`]: MEMBERS,
      '/v1/roles': [],
      [`POST /v1/projects/${PROJECT_ID}/members`]: { user_id: 'u-3', added: true },
    })
    mount()
    await userEvent.click(await screen.findByRole('tab', { name: t('enterprise.members.tab') }))
    const email = await screen.findByPlaceholderText(t('enterprise.members.emailPlaceholder'))
    expect(screen.getByRole('button', { name: t('enterprise.members.add') })).toBeDisabled()
    await userEvent.type(email, '  yeni@example.com ')
    await userEvent.click(screen.getByRole('button', { name: t('enterprise.members.add') }))
    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        tone: 'ok',
        title: t('enterprise.members.added'),
      }),
    )
    expect(email).toHaveValue('')
  })

  it('cancelling the removal confirmation keeps the member and leaves the governance dialog open', async () => {
    signInAsOwner()
    const { calls } = stubApi({
      [`/v1/projects/${PROJECT_ID}/quota`]: QUOTA,
      [`/v1/projects/${PROJECT_ID}/members`]: MEMBERS,
      '/v1/roles': [],
    })
    mount()
    await userEvent.click(await screen.findByRole('tab', { name: t('enterprise.members.tab') }))
    const row = (await screen.findByText('ayse@example.com')).closest('tr')!
    await userEvent.click(within(row).getByRole('button', { name: t('enterprise.members.remove') }))
    const confirmDialog = await screen.findByRole('dialog', {
      name: t('enterprise.members.remove'),
    })
    await userEvent.click(within(confirmDialog).getByRole('button', { name: t('app.cancel') }))
    expect(screen.queryByRole('dialog', { name: t('enterprise.members.remove') })).toBeNull()
    expect(
      screen.getByRole('dialog', { name: t('enterprise.governance.title', { name: 'Cyber' }) }),
    ).toBeInTheDocument()
    expect(calls.some((call) => call.path.endsWith('/remove'))).toBe(false)
  })

  it('a member is removed: the email is typed, the removal request is sent; rejection and success are reported', async () => {
    signInAsOwner()
    useToastStore.setState({ toasts: [] })
    let refuse = true
    const { calls } = stubApi({
      [`/v1/projects/${PROJECT_ID}/quota`]: QUOTA,
      [`/v1/projects/${PROJECT_ID}/members`]: MEMBERS,
      '/v1/roles': [],
      [`POST /v1/projects/${PROJECT_ID}/members/u-2/remove`]: () =>
        refuse ? apiError(409, 'member_busy_for_test', 'Uyenin calisan isi var.') : {},
    })
    mount()
    await userEvent.click(await screen.findByRole('tab', { name: t('enterprise.members.tab') }))
    const row = (await screen.findByText('ayse@example.com')).closest('tr')!
    await userEvent.click(within(row).getByRole('button', { name: t('enterprise.members.remove') }))
    const confirmDialog = await screen.findByRole('dialog', {
      name: t('enterprise.members.remove'),
    })
    await userEvent.type(within(confirmDialog).getByRole('textbox'), 'ayse@example.com')
    const confirm = within(confirmDialog).getByRole('button', { name: t('app.confirm') })
    await userEvent.click(confirm)
    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        tone: 'danger',
        title: 'Uyenin calisan isi var.',
      }),
    )
    expect(screen.getByRole('dialog', { name: t('enterprise.members.remove') })).toBeInTheDocument()

    refuse = false
    await userEvent.click(confirm)
    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        tone: 'ok',
        title: t('enterprise.members.removed'),
      }),
    )
    expect(calls.filter((call) => call.path.endsWith('/u-2/remove')).at(-1)?.body).toEqual({
      confirm_name: 'ayse@example.com',
    })
    expect(screen.queryByRole('dialog', { name: t('enterprise.members.remove') })).toBeNull()
  })

  it('if members fail to load, retry requests the members again', async () => {
    signInAsOwner()
    let attempts = 0
    const { calls } = stubApi({
      [`/v1/projects/${PROJECT_ID}/quota`]: QUOTA,
      [`/v1/projects/${PROJECT_ID}/members`]: () =>
        ++attempts === 1 ? apiError(502, 'upstream_for_test', 'Gecici hata.') : MEMBERS,
      '/v1/roles': [],
    })
    mount()
    await userEvent.click(await screen.findByRole('tab', { name: t('enterprise.members.tab') }))
    expect(await screen.findByText('Gecici hata.')).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: t('app.retry') }))
    expect(await screen.findByText('ayse@example.com')).toBeInTheDocument()
    expect(calls.filter((call) => call.path.endsWith('/members'))).toHaveLength(2)
  })

  it('roles without membership permission only read', async () => {
    signInAsViewer()
    stubApi({
      [`/v1/projects/${PROJECT_ID}/quota`]: {
        period_start: '2026-10-01T00:00:00Z',
        gpu_hours: 0,
        running_runs_counted: 0,
        storage_bytes: 0,
        storage_gb: 0,
        limits: { gpu_hours_month: null, storage_gb: null },
        exceeded: [],
      },
      [`/v1/projects/${PROJECT_ID}/members`]: MEMBERS,
      '/v1/roles': [],
    })
    mount()
    await userEvent.click(await screen.findByRole('tab', { name: t('enterprise.members.tab') }))
    expect(await screen.findByText(t('settings.projectRoleNames.owner'))).toBeInTheDocument()
    expect(screen.queryByPlaceholderText(t('enterprise.members.emailPlaceholder'))).toBeNull()
  })
})
