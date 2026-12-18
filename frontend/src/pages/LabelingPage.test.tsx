import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import LabelingPage from './LabelingPage'
import {
  PROJECT_ID,
  apiError,
  page,
  signInAsMaintainer,
  stubApi,
  type RecordedCall,
} from '@/components/domain/lifecycle.testing'
import { useToastStore } from '@/components/ui/feedback'
import i18n from '@/i18n'
import { useAuthStore } from '@/store/auth'
import { useUiStore } from '@/store/ui'
import { findRawKeys } from '@/test/rawKeys'
import { renderWithProviders } from '@/test/utils'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

const DATASET = { id: 'ds-1', project_id: PROJECT_ID, name: 'SOC loglari' }
const VERSIONS = [
  { id: 'dsv-2', dataset_id: 'ds-1', version_no: 2, status: 'validating' },
  { id: 'dsv-1', dataset_id: 'ds-1', version_no: 1, status: 'ready' },
]

function labelProject(overrides: Record<string, unknown> = {}) {
  return {
    id: 'lp-1',
    project_id: PROJECT_ID,
    name: 'Saldiri etiketleri',
    description: null,
    kind: 'text-classification',
    source_dataset_version_id: 'dsv-1',
    label_schema_json: { labels: ['benign', 'xss'], multi_label: true, version: '1' },
    guideline_md: null,
    status: 'active',
    created_at: '2026-10-20T10:00:00Z',
    ...overrides,
  }
}

/** Server state: the created project is added to the list. */
function mount(create: (call: RecordedCall) => unknown = () => labelProject()) {
  const projects: unknown[] = []
  const api = stubApi({
    'GET /v1/labeling/projects': () => projects,
    'GET /v1/datasets': page([DATASET]),
    'GET /v1/datasets/ds-1/versions': VERSIONS,
    'POST /v1/labeling/projects': (call: RecordedCall) => {
      const result = create(call)
      if (!(result instanceof Response)) projects.push(result)
      return result
    },
  })
  renderWithProviders(<LabelingPage />)
  return api
}

const named = (label: string) => (name: string) => name.startsWith(label)

async function choose(label: string, option: string) {
  await userEvent.click(screen.getByRole('button', { name: named(label) }))
  await userEvent.click(await screen.findByRole('option', { name: option }))
}

describe('Labeling projects', () => {
  beforeEach(() => {
    useUiStore.setState({ activeProjectId: PROJECT_ID })
    useToastStore.setState({ toasts: [] })
    signInAsMaintainer()
  })
  afterEach(() => vi.unstubAllGlobals())

  it('a project is created from the empty list: only ready versions can be chosen, labels are parsed', async () => {
    const { calls } = mount()
    expect(await screen.findByText(t('labeling.emptyTitle'))).toBeInTheDocument()
    const [, fromEmpty] = screen.getAllByRole('button', { name: t('labeling.create') })
    await userEvent.click(fromEmpty!)
    const dialog = await screen.findByRole('dialog', { name: t('labeling.create') })
    const create = within(dialog).getByRole('button', { name: t('app.create') })
    expect(create).toBeDisabled()

    await userEvent.type(within(dialog).getByLabelText(named(t('labeling.projectName'))), 'Etiket')
    await choose(t('datasets.title'), 'SOC loglari')
    await userEvent.click(screen.getByRole('button', { name: named(t('labeling.sourceVersion')) }))
    // A version that is being validated cannot be a source for labeling.
    expect(screen.queryByRole('option', { name: 'v2' })).toBeNull()
    await userEvent.click(await screen.findByRole('option', { name: 'v1' }))
    await userEvent.type(
      within(dialog).getByPlaceholderText('benign, sql_injection, xss'),
      'benign, xss , ',
    )
    await userEvent.click(within(dialog).getByRole('switch', { name: t('labeling.multiLabel') }))
    expect(create).toBeEnabled()
    await userEvent.click(create)

    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)?.title).toBe(t('labeling.created')),
    )
    expect(screen.queryByRole('dialog')).toBeNull()
    const post = calls.find((call) => call.method === 'POST')
    expect(post?.body).toEqual({
      project_id: PROJECT_ID,
      name: 'Etiket',
      kind: 'text-classification',
      source_dataset_version_id: 'dsv-1',
      label_schema: { labels: ['benign', 'xss'], multi_label: true, version: '1' },
    })
    // The list refreshes: the card comes with the translated status and labels.
    expect(await screen.findByText('Saldiri etiketleri')).toBeInTheDocument()
    expect(screen.getByText(t('labeling.statuses.active'))).toBeInTheDocument()
    expect(screen.getByText('xss')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: t('labeling.annotate') })).toHaveAttribute(
      'href',
      '/app/labeling/lp-1',
    )
  })

  it('a rejection is shown in the dialog; after cancelling and reopening the old error is gone; the transcript type needs no labels', async () => {
    let attempts = 0
    const { calls } = mount(() =>
      ++attempts === 1
        ? apiError(409, 'conflict', 'Bu adla bir proje var')
        : labelProject({ kind: 'transcript-correction', label_schema_json: { language: 'tr' } }),
    )
    const open = await screen.findAllByRole('button', { name: t('labeling.create') })
    await userEvent.click(open[0]!)
    let dialog = await screen.findByRole('dialog', { name: t('labeling.create') })
    await userEvent.type(within(dialog).getByLabelText(named(t('labeling.projectName'))), 'Ses')
    await choose(t('labeling.kind'), t('labeling.kinds.transcript-correction'))
    expect(within(dialog).queryByPlaceholderText('benign, sql_injection, xss')).toBeNull()
    await choose(t('datasets.title'), 'SOC loglari')
    await choose(t('labeling.sourceVersion'), 'v1')
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.create') }))
    expect(await within(dialog).findByText('Bu adla bir proje var')).toBeInTheDocument()

    await userEvent.click(within(dialog).getByRole('button', { name: t('app.cancel') }))
    expect(screen.queryByRole('dialog')).toBeNull()
    await userEvent.click(open[0]!)
    dialog = await screen.findByRole('dialog', { name: t('labeling.create') })
    expect(within(dialog).queryByText('Bu adla bir proje var')).toBeNull()

    // The dialog state is kept (name, type, version): it is retried.
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.create') }))
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
    expect(calls.filter((call) => call.method === 'POST').at(-1)?.body).toMatchObject({
      name: 'Ses',
      kind: 'transcript-correction',
      label_schema: { language: 'tr', version: '1' },
    })
    expect(await screen.findByText(t('labeling.kinds.transcript-correction'))).toBeInTheDocument()
  })

  it('status badges are translated; without manage permission no create button is shown', async () => {
    useAuthStore.setState({
      user: {
        id: 'u-viewer',
        email: 'izleyici@example.com',
        display_name: 'Izleyici',
        is_active: true,
        last_login_at: null,
        roles: ['viewer'],
      },
      isReady: true,
    })
    stubApi({
      'GET /v1/labeling/projects': [
        labelProject({ id: 'a', name: 'Biten', status: 'completed' }),
        labelProject({ id: 'b', name: 'Arsiv', status: 'archived' }),
        labelProject({ id: 'c', name: 'Garip', status: 'paused', kind: 'yeni-tur' }),
      ],
      'GET /v1/datasets': page([]),
    })
    renderWithProviders(<LabelingPage />)
    expect(await screen.findByText(t('labeling.statuses.completed'))).toBeInTheDocument()
    expect(screen.getByText(t('labeling.statuses.archived'))).toBeInTheDocument()
    // An unknown status and type show as the raw value (not a translation key).
    expect(screen.getByText('paused')).toBeInTheDocument()
    expect(screen.getByText('yeni-tur')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: t('labeling.create') })).toBeNull()
    expect(findRawKeys()).toEqual([])
  })
})
