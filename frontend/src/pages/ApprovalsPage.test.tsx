import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import ApprovalsPage from './ApprovalsPage'
import { apiError, stubApi, type RecordedCall } from '@/components/domain/lifecycle.testing'
import i18n from '@/i18n'
import type { ApprovalRequest, User } from '@/lib/types'
import { useAuthStore } from '@/store/auth'
import { useUiStore } from '@/store/ui'
import { renderWithProviders } from '@/test/utils'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

const APPROVER = {
  id: 'u-approver',
  email: 'onay@example.com',
  display_name: 'Onay',
  is_active: true,
  last_login_at: null,
  roles: ['researcher'],
  permissions: {
    global: [],
    all_projects: [],
    projects: { p1: ['project:read', 'model:approve'] },
    read_only: false,
  },
} as User

function request(overrides: Partial<ApprovalRequest> = {}): ApprovalRequest {
  return {
    id: 'a1',
    project_id: 'p1',
    action: 'model_version.promote',
    object_type: 'model_version',
    object_id: 'v1abcdef-0000',
    payload: { override_reason: null, config: {} },
    status: 'pending',
    requested_by: 'arastirmaci@example.com',
    requested_by_id: 'u-requester',
    decided_by: null,
    decided_at: null,
    decision_note: null,
    result: {},
    created_at: '2026-10-24T09:00:00Z',
    ...overrides,
  }
}

function projectDetail(requireTwoPerson: boolean) {
  return { id: 'p1', name: 'Cyber', slug: 'cyber', require_two_person: requireTwoPerson }
}

const approvalQueries = (calls: RecordedCall[]) =>
  calls.filter((call) => call.path === '/v1/approval-requests').map((call) => call.query)

describe('ApprovalsPage', () => {
  beforeEach(() => {
    vi.unstubAllGlobals()
    useAuthStore.setState({ user: APPROVER, isReady: true })
    useUiStore.setState({ activeProjectId: 'p1' })
  })
  afterEach(() => useUiStore.setState({ activeProjectId: null }))

  it('no request is sent before a project is chosen; it asks to choose a project first', async () => {
    useUiStore.setState({ activeProjectId: null })
    const { calls } = stubApi({})
    renderWithProviders(<ApprovalsPage />)
    expect(screen.getByText(t('enterprise.approvals.selectProject'))).toBeInTheDocument()
    await new Promise((resolve) => setTimeout(resolve, 0))
    expect(calls).toHaveLength(0)
  })

  it('pending requests are listed with decision buttons and a version link', async () => {
    const { calls } = stubApi({
      'GET /v1/projects/p1': projectDetail(true),
      'GET /v1/approval-requests': [request()],
    })
    renderWithProviders(<ApprovalsPage />)
    expect(
      await screen.findByText(t('enterprise.approvals.pendingTitle.model_version.promote')),
    ).toBeInTheDocument()
    expect(screen.getByRole('button', { name: t('enterprise.approvals.approve') })).toBeEnabled()
    expect(
      screen.getByRole('link', { name: t('enterprise.approvals.openVersion') }),
    ).toHaveAttribute('href', '/app/models/versions/v1abcdef-0000')
    expect(await screen.findByText(t('enterprise.governance.twoPersonBadge'))).toBeInTheDocument()
    expect(approvalQueries(calls)[0]?.get('status')).toBe('pending')
    expect(approvalQueries(calls)[0]?.get('project_id')).toBe('p1')
  })

  it('with nothing pending it says so while the rule is off', async () => {
    stubApi({
      'GET /v1/projects/p1': projectDetail(false),
      'GET /v1/approval-requests': [],
    })
    renderWithProviders(<ApprovalsPage />)
    expect(await screen.findByText(t('enterprise.approvals.noneTitle'))).toBeInTheDocument()
    expect(await screen.findByText(t('enterprise.approvals.ruleOff'))).toBeInTheDocument()
  })

  it('the history tab shows all requests with state, decider and note', async () => {
    const { calls } = stubApi({
      'GET /v1/projects/p1': projectDetail(true),
      'GET /v1/approval-requests': (call: RecordedCall) =>
        call.query.get('status') === 'pending'
          ? []
          : [
              request({
                id: 'a2',
                status: 'rejected',
                decided_by: 'onay@example.com',
                decided_at: '2026-10-24T10:00:00Z',
                decision_note: 'Veri kaynagi eksik.',
              }),
              request({ id: 'a3', action: 'model_version.publish', status: 'executed' }),
            ],
    })
    renderWithProviders(<ApprovalsPage />)
    await screen.findByText(t('enterprise.approvals.noneTitle'))
    await userEvent.click(screen.getByRole('radio', { name: t('enterprise.approvals.history') }))

    const rejected = (await screen.findByText('Veri kaynagi eksik.')).closest('tr')!
    expect(
      within(rejected).getByText(t('enterprise.approvals.status.rejected')),
    ).toBeInTheDocument()
    expect(within(rejected).getByText('onay@example.com')).toBeInTheDocument()
    expect(within(rejected).getByRole('link')).toHaveAttribute(
      'href',
      '/app/models/versions/v1abcdef-0000',
    )
    expect(
      within(rejected).getByText(t('enterprise.approvals.actions.model_version.promote'), {
        exact: false,
      }),
    ).toBeInTheDocument()
    const published = screen
      .getByText(t('enterprise.approvals.actions.model_version.publish'), { exact: false })
      .closest('tr')!
    expect(
      within(published).getByText(t('enterprise.approvals.status.executed')),
    ).toBeInTheDocument()
    // The history request is sent without a status filter.
    await waitFor(() => expect(approvalQueries(calls).at(-1)?.get('status')).toBeNull())
  })

  it("if the list fails to load the server's reason and a retry appear", async () => {
    let attempts = 0
    const { calls } = stubApi({
      'GET /v1/projects/p1': projectDetail(true),
      'GET /v1/approval-requests': () =>
        ++attempts === 1
          ? apiError(503, 'approvals_unavailable_for_test', 'Onay servisi yanit vermiyor.')
          : [request()],
    })
    renderWithProviders(<ApprovalsPage />)
    expect(await screen.findByText('Onay servisi yanit vermiyor.')).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: t('app.retry') }))
    expect(
      await screen.findByText(t('enterprise.approvals.pendingTitle.model_version.promote')),
    ).toBeInTheDocument()
    expect(approvalQueries(calls)).toHaveLength(2)
  })

  it('no retry is offered on a permission rejection', async () => {
    stubApi({
      'GET /v1/projects/p1': projectDetail(true),
      'GET /v1/approval-requests': apiError(403, 'forbidden_for_test', 'yasak'),
    })
    renderWithProviders(<ApprovalsPage />)
    expect(await screen.findByText(t('errors.forbidden'))).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: t('app.retry') })).toBeNull()
  })
})
