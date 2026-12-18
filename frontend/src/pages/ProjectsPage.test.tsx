import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import ProjectsPage from './ProjectsPage'
import i18n from '@/i18n'
import { renderWithProviders } from '@/test/utils'
import {
  apiError,
  page,
  signInAsResearcher,
  stubApi,
  type RecordedCall,
} from '@/components/domain/lifecycle.testing'
import { useToastStore } from '@/components/ui/feedback'
import { useAuthStore } from '@/store/auth'
import { useUiStore } from '@/store/ui'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

interface ProjectRow {
  id: string
  name: string
  created_by_id: string
  archived_at: string | null
  [field: string]: unknown
}

function project(id: string, name: string, extra: Record<string, unknown> = {}): ProjectRow {
  return {
    id,
    org_id: 'org-1',
    name,
    slug: name.toLowerCase(),
    description: null,
    domain: 'general',
    created_at: '2026-09-20T10:00:00Z',
    updated_at: '2026-09-20T10:00:00Z',
    created_by_id: 'u-admin',
    require_two_person: false,
    quota_gpu_hours_month: null,
    quota_storage_gb: null,
    archived_at: null,
    ...extra,
  }
}

function signInAsAdmin(): void {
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
}

/** Behaves like the server: an archived project drops out of the default list. */
function serverWith(initial: ProjectRow[]) {
  let rows = initial.map((row) => ({ ...row }))
  return stubApi({
    '/v1/projects': (call: RecordedCall) =>
      page(
        call.query.get('include_archived') === 'true'
          ? rows
          : rows.filter((row) => row.archived_at === null),
      ),
    'POST /v1/projects/p-qa/archive': () => {
      rows = rows.map((row) =>
        row.id === 'p-qa' ? { ...row, archived_at: '2026-09-26T09:00:00Z' } : row,
      )
      return { message: 'Proje arsivlendi.' }
    },
    'POST /v1/projects/p-old/unarchive': () => {
      rows = rows.map((row) => (row.id === 'p-old' ? { ...row, archived_at: null } : row))
      return rows.find((row) => row.id === 'p-old')
    },
  })
}

describe('Projects: archiving', () => {
  afterEach(() => {
    useUiStore.setState({ activeProjectId: null })
    vi.unstubAllGlobals()
  })

  describe('admin', () => {
    beforeEach(() => signInAsAdmin())

    it('archives by typing the name; the project drops out of the list, the active project is released', async () => {
      useUiStore.setState({ activeProjectId: 'p-qa' })
      const { calls } = serverWith([project('p-demo', 'Demo'), project('p-qa', 'QA ui 2ea686')])
      renderWithProviders(<ProjectsPage />)

      await userEvent.click(
        await screen.findByRole('button', { name: `${t('projects.archive')} · QA ui 2ea686` }),
      )
      const dialog = await screen.findByRole('dialog', { name: t('projects.archive') })
      // States the result (no data is deleted) BEFORE confirmation.
      expect(dialog).toHaveTextContent(t('projects.archiveConsequence'))
      const confirm = within(dialog).getByRole('button', { name: t('app.confirm') })
      await userEvent.type(within(dialog).getByRole('textbox'), 'QA ui')
      expect(confirm).toBeDisabled()
      await userEvent.type(within(dialog).getByRole('textbox'), ' 2ea686')
      await userEvent.click(confirm)

      await waitFor(() =>
        expect(calls.find((call) => call.path === '/v1/projects/p-qa/archive')?.body).toEqual({
          confirm_name: 'QA ui 2ea686',
        }),
      )
      await waitFor(() => expect(screen.queryByText('QA ui 2ea686')).toBeNull())
      expect(screen.getByText('Demo')).toBeInTheDocument()
      expect(useUiStore.getState().activeProjectId).toBeNull()
    })

    it('"Show archived" shows the archived one with a marker; it can be restored', async () => {
      const { calls } = serverWith([
        project('p-demo', 'Demo'),
        project('p-old', 'Eski', { archived_at: '2026-09-01T09:00:00Z' }),
      ])
      renderWithProviders(<ProjectsPage />)
      await screen.findByText('Demo')
      expect(screen.queryByText('Eski')).toBeNull()

      await userEvent.click(screen.getByRole('switch', { name: t('projects.showArchived') }))
      const card = (await screen.findByText('Eski')).closest('[data-testid="project-p-old"]')!
      expect(within(card as HTMLElement).getByText(t('projects.archivedBadge'))).toBeInTheDocument()
      const listCall = calls.filter((call) => call.path === '/v1/projects').at(-1)
      expect(listCall?.query.get('include_archived')).toBe('true')
      // An archived project has no "etkin yap" (make active) or archive again.
      expect(
        within(card as HTMLElement).queryByRole('button', { name: t('projects.makeActive') }),
      ).toBeNull()

      await userEvent.click(
        within(card as HTMLElement).getByRole('button', {
          name: `${t('projects.unarchive')} · Eski`,
        }),
      )
      await waitFor(() =>
        expect(calls.some((call) => call.path === '/v1/projects/p-old/unarchive')).toBe(true),
      )
      await waitFor(() =>
        expect(within(card as HTMLElement).queryByText(t('projects.archivedBadge'))).toBeNull(),
      )
    })
  })

  it("a project owner archives and restores their own project; not someone else's", async () => {
    signInAsResearcher()
    // Permissions come from the server (`/auth/me`): `project:archive` on projects the user owns.
    const owner = ['project:read', 'project:archive', 'project:members']
    useAuthStore.setState((state) => ({
      user: state.user && {
        ...state.user,
        permissions: {
          global: ['projects:create'],
          all_projects: [],
          projects: { 'p-mine': owner, 'p-live': owner, 'p-other': ['project:read'] },
          read_only: false,
        },
      },
    }))
    serverWith([
      project('p-mine', 'Benim', { created_by_id: 'u1', archived_at: '2026-09-01T09:00:00Z' }),
      project('p-other', 'Baskasinin', { archived_at: '2026-09-01T09:00:00Z' }),
      project('p-live', 'Canli', { created_by_id: 'u1' }),
    ])
    renderWithProviders(<ProjectsPage />)
    await screen.findByText('Canli')
    expect(
      screen.getByRole('button', { name: `${t('projects.archive')} · Canli` }),
    ).toBeInTheDocument()

    await userEvent.click(screen.getByRole('switch', { name: t('projects.showArchived') }))
    expect(
      await screen.findByRole('button', { name: `${t('projects.unarchive')} · Benim` }),
    ).toBeInTheDocument()
    expect(
      screen.queryByRole('button', { name: `${t('projects.unarchive')} · Baskasinin` }),
    ).toBeNull()
  })

  describe('creation and selection', () => {
    beforeEach(() => {
      signInAsAdmin()
      useToastStore.setState({ toasts: [] })
    })

    it('an admin creates a project: request body, notification, the new project becomes active and shows in the list', async () => {
      const rows = [project('p-demo', 'Demo')]
      const { calls } = stubApi({
        '/v1/projects': () => page(rows),
        'POST /v1/projects': (call: RecordedCall) => {
          const body = call.body as { name: string; domain: string; description: string }
          const created = project('p-new', body.name, {
            domain: body.domain,
            description: body.description,
          })
          rows.push(created)
          return created
        },
      })
      renderWithProviders(<ProjectsPage />)
      await screen.findByText('Demo')
      await userEvent.click(screen.getByRole('button', { name: t('projects.create') }))
      const dialog = await screen.findByRole('dialog', { name: t('projects.create') })
      const create = within(dialog).getByRole('button', { name: t('app.create') })
      expect(create).toBeDisabled()
      await userEvent.type(within(dialog).getByLabelText(`${t('projects.name')}*`), 'SOC Analiz')
      await userEvent.click(within(dialog).getByRole('button', { name: t('projects.domain') }))
      await userEvent.click(
        await screen.findByRole('option', { name: t('projects.domains.cybersecurity') }),
      )
      await userEvent.type(
        within(dialog).getByLabelText(t('projects.description')),
        'Alarm siniflandirma',
      )
      await userEvent.click(create)

      await waitFor(() =>
        expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
          tone: 'ok',
          title: t('projects.created'),
          description: 'SOC Analiz',
        }),
      )
      expect(calls.find((call) => call.method === 'POST')?.body).toEqual({
        name: 'SOC Analiz',
        description: 'Alarm siniflandirma',
        domain: 'cybersecurity',
      })
      expect(useUiStore.getState().activeProjectId).toBe('p-new')
      expect(screen.queryByRole('dialog')).toBeNull()
      const card = (await screen.findByText('SOC Analiz')).closest('[data-testid="project-p-new"]')!
      expect(
        within(card as HTMLElement).getByText(t('projects.domains.cybersecurity')),
      ).toBeInTheDocument()
      expect(within(card as HTMLElement).getByText('Alarm siniflandirma')).toBeInTheDocument()
      // The active project's button states its status.
      expect(
        within(card as HTMLElement).getByRole('button', { name: t('projects.activeProject') }),
      ).toHaveAttribute('aria-pressed', 'true')
    })

    it('a creation rejection shows in the dialog; after closing and reopening the old error is gone', async () => {
      stubApi({
        '/v1/projects': page([project('p-demo', 'Demo')]),
        'POST /v1/projects': apiError(409, 'project_exists_for_test', 'Bu adla proje var.'),
      })
      renderWithProviders(<ProjectsPage />)
      await screen.findByText('Demo')
      await userEvent.click(screen.getByRole('button', { name: t('projects.create') }))
      const dialog = await screen.findByRole('dialog')
      await userEvent.type(within(dialog).getByLabelText(`${t('projects.name')}*`), 'Demo')
      await userEvent.click(within(dialog).getByRole('button', { name: t('app.create') }))
      expect(await within(dialog).findByText('Bu adla proje var.')).toBeInTheDocument()
      expect(within(dialog).getByLabelText(`${t('projects.name')}*`)).toHaveValue('Demo')
      await userEvent.click(within(dialog).getByRole('button', { name: t('app.cancel') }))
      expect(screen.queryByRole('dialog')).toBeNull()

      await userEvent.click(screen.getByRole('button', { name: t('projects.create') }))
      expect(within(await screen.findByRole('dialog')).queryByText('Bu adla proje var.')).toBeNull()
    })

    it('on an empty list the create button opens the dialog', async () => {
      stubApi({ '/v1/projects': page([]) })
      renderWithProviders(<ProjectsPage />)
      expect(await screen.findByText(t('projects.emptyTitle'))).toBeInTheDocument()
      const buttons = screen.getAllByRole('button', { name: t('projects.create') })
      // Title and empty state: both open the same dialog.
      expect(buttons).toHaveLength(2)
      await userEvent.click(buttons[1]!)
      expect(await screen.findByRole('dialog', { name: t('projects.create') })).toBeInTheDocument()
    })

    it('Make active makes the chosen project the active project', async () => {
      useUiStore.setState({ activeProjectId: 'p-demo' })
      stubApi({ '/v1/projects': page([project('p-demo', 'Demo'), project('p-qa', 'QA')]) })
      renderWithProviders(<ProjectsPage />)
      const card = (await screen.findByText('QA')).closest('[data-testid="project-p-qa"]')!
      await userEvent.click(
        within(card as HTMLElement).getByRole('button', { name: t('projects.makeActive') }),
      )
      expect(useUiStore.getState().activeProjectId).toBe('p-qa')
      expect(
        within(card as HTMLElement).getByRole('button', { name: t('projects.activeProject') }),
      ).toHaveAttribute('aria-pressed', 'true')
      const demo = screen.getByText('Demo').closest('[data-testid="project-p-demo"]')!
      expect(
        within(demo as HTMLElement).getByRole('button', { name: t('projects.makeActive') }),
      ).toHaveAttribute('aria-pressed', 'false')
    })

    it("the governance button opens and closes the project's governance dialog", async () => {
      stubApi({
        '/v1/projects': page([project('p-demo', 'Demo', { require_two_person: true })]),
        '/v1/projects/p-demo/quota': {
          gpu_hours: 0,
          storage_gb: 0,
          limits: { gpu_hours_month: null, storage_gb: null },
          exceeded: [],
        },
      })
      renderWithProviders(<ProjectsPage />)
      expect(await screen.findByText(t('enterprise.governance.twoPersonBadge'))).toBeInTheDocument()
      await userEvent.click(screen.getByRole('button', { name: t('enterprise.governance.open') }))
      const dialog = await screen.findByRole('dialog', {
        name: t('enterprise.governance.title', { name: 'Demo' }),
      })
      expect(
        within(dialog).getByRole('switch', {
          name: new RegExp(t('enterprise.governance.twoPerson')),
        }),
      ).toHaveAttribute('aria-checked', 'true')
      await userEvent.click(within(dialog).getByRole('button', { name: t('app.close') }))
      expect(screen.queryByRole('dialog')).toBeNull()
    })

    it('if the list fails to load an error and a retry appear', async () => {
      let attempts = 0
      const { calls } = stubApi({
        '/v1/projects': () =>
          ++attempts === 1
            ? apiError(503, 'db_unavailable_for_test', 'Veritabani yanit vermiyor.')
            : page([project('p-demo', 'Demo')]),
      })
      renderWithProviders(<ProjectsPage />)
      expect(await screen.findByText('Veritabani yanit vermiyor.')).toBeInTheDocument()
      await userEvent.click(screen.getByRole('button', { name: t('app.retry') }))
      expect(await screen.findByText('Demo')).toBeInTheDocument()
      expect(calls.filter((call) => call.path === '/v1/projects')).toHaveLength(2)
    })

    it('archive and restore rejections are shown with a notification; the archive dialog stays open', async () => {
      stubApi({
        '/v1/projects': (call: RecordedCall) =>
          page(
            call.query.get('include_archived') === 'true'
              ? [
                  project('p-qa', 'QA'),
                  project('p-old', 'Eski', { archived_at: '2026-09-01T09:00:00Z' }),
                ]
              : [project('p-qa', 'QA')],
          ),
        'POST /v1/projects/p-qa/archive': apiError(409, 'jobs_running_for_test', 'Calisan is var.'),
        'POST /v1/projects/p-old/unarchive': apiError(409, 'quota_for_test', 'Kota dolu.'),
      })
      renderWithProviders(<ProjectsPage />)
      await userEvent.click(
        await screen.findByRole('button', { name: `${t('projects.archive')} · QA` }),
      )
      const dialog = await screen.findByRole('dialog', { name: t('projects.archive') })
      await userEvent.type(within(dialog).getByRole('textbox'), 'QA')
      await userEvent.click(within(dialog).getByRole('button', { name: t('app.confirm') }))
      await waitFor(() =>
        expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
          tone: 'danger',
          title: 'Calisan is var.',
        }),
      )
      expect(screen.getByRole('dialog', { name: t('projects.archive') })).toBeInTheDocument()
      await userEvent.click(within(dialog).getByRole('button', { name: t('app.cancel') }))
      expect(screen.queryByRole('dialog')).toBeNull()

      await userEvent.click(screen.getByRole('switch', { name: t('projects.showArchived') }))
      await userEvent.click(
        await screen.findByRole('button', { name: `${t('projects.unarchive')} · Eski` }),
      )
      await waitFor(() =>
        expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
          tone: 'danger',
          title: 'Kota dolu.',
        }),
      )
    })
  })

  it('in an old session without a permission list a researcher cannot archive', async () => {
    signInAsResearcher()
    serverWith([project('p-live', 'Canli', { created_by_id: 'u1' })])
    renderWithProviders(<ProjectsPage />)
    await screen.findByText('Canli')
    expect(screen.queryByRole('button', { name: new RegExp(t('projects.archive')) })).toBeNull()
  })
})
