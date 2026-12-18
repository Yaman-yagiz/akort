import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { Route, Routes } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import RunDetailPage from './RunDetailPage'
import i18n from '@/i18n'
import { renderWithProviders } from '@/test/utils'
import {
  CHECKPOINTS,
  JOB_ID,
  RUN_ID,
  apiError,
  makeJob,
  page,
  signInAsResearcher,
  stubApi,
  type RecordedCall,
} from '@/components/domain/lifecycle.testing'
import { useToastStore } from '@/components/ui'
import { useAuthStore } from '@/store/auth'
import type { Checkpoint } from '@/lib/types'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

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

/** Server state: keep/delete calls change the list (like the real API). */
function mount(extra: Record<string, unknown> = {}) {
  let rows: Checkpoint[] = CHECKPOINTS.map((row) => ({ ...row }))
  const api = stubApi({
    [`/v1/training/jobs/${JOB_ID}`]: makeJob(),
    [`/v1/runs/${RUN_ID}/metrics`]: [],
    [`/v1/runs/${RUN_ID}/logs`]: [],
    [`/v1/runs/${RUN_ID}/checkpoints`]: () => rows,
    [`/v1/runs/${RUN_ID}/samples`]: { run_id: RUN_ID, steps: [], samples: [] },
    '/v1/model-versions': page([]),
    '/v1/templates': [],
    '/v1/models': page([]),
    '/v1/evaluation-suites': [],
    '/v1/stream-tickets': { ticket: 'bilet', expires_in: 60 },
    'POST /v1/checkpoints/ckpt-50/protect': (call: RecordedCall) => {
      const protect = call.query.get('protect') === 'true'
      rows = rows.map((row) => (row.id === 'ckpt-50' ? { ...row, is_protected: protect } : row))
      return rows.find((row) => row.id === 'ckpt-50')
    },
    'POST /v1/checkpoints/ckpt-50/delete': () => {
      rows = rows.filter((row) => row.id !== 'ckpt-50')
      return { message: 'Checkpoint silindi.' }
    },
    ...extra,
  })
  renderWithProviders(
    <Routes>
      <Route path="/app/runs/:jobId" element={<RunDetailPage />} />
    </Routes>,
    // `?tab=` opens the tab directly (links from the compliance file).
    { route: `/app/runs/${JOB_ID}?tab=checkpoints` },
  )
  return api
}

describe('Run detail: checkpoint protection', () => {
  beforeEach(() => {
    signInAsResearcher()
    useToastStore.setState({ toasts: [] })
  })
  afterEach(() => vi.unstubAllGlobals())

  it('shield: the accessible name states the checkpoint, the badge comes without a reload', async () => {
    const { calls } = mount()
    const shield = await screen.findByRole('button', {
      name: `${t('training.protect')} · step-50`,
    })
    const row = shield.closest('tr') as HTMLElement
    expect(within(row).queryByText(t('training.checkpointProtected'))).toBeNull()

    await userEvent.click(shield)

    // The badge shows without a page reload because the query is invalidated.
    expect(await within(row).findByText(t('training.checkpointProtected'))).toBeInTheDocument()
    expect(
      within(row).getByRole('button', { name: `${t('training.unprotect')} · step-50` }),
    ).toBeInTheDocument()
    const post = calls.find((call) => call.method === 'POST' && call.path.endsWith('/protect'))
    expect(post?.query.get('protect')).toBe('true')
    expect(useToastStore.getState().toasts.at(-1)?.title).toBe(
      t('training.checkpointProtectedToast', { step: 50 }),
    )
  })

  it('the error is caught and reported to the user', async () => {
    mount({
      'POST /v1/checkpoints/ckpt-50/protect': apiError(403, 'forbidden', 'Yetkiniz yok.'),
    })
    await userEvent.click(
      await screen.findByRole('button', { name: `${t('training.protect')} · step-50` }),
    )
    await waitFor(() => {
      const last = useToastStore.getState().toasts.at(-1)
      expect(last?.tone).toBe('danger')
      expect(last?.title).toBe(t('training.checkpointProtectFailed', { step: 50 }))
      expect(last?.description).toBe('Yetkiniz yok.')
    })
  })

  it('a researcher does not see the delete button (the server allows it only for admins)', async () => {
    mount()
    await screen.findByRole('button', { name: `${t('training.protect')} · step-50` })
    expect(
      screen.queryByRole('button', { name: `${t('training.deleteCheckpoint')} · step-50` }),
    ).toBeNull()
  })
})

describe('Run detail: checkpoint deletion', () => {
  beforeEach(() => {
    signInAsAdmin()
    useToastStore.setState({ toasts: [] })
  })
  afterEach(() => vi.unstubAllGlobals())

  it('confirmed by typing the name; the list refreshes', async () => {
    const { calls } = mount()
    await userEvent.click(
      await screen.findByRole('button', { name: `${t('training.deleteCheckpoint')} · step-50` }),
    )
    const dialog = await screen.findByRole('dialog', { name: t('training.deleteCheckpoint') })
    const confirm = within(dialog).getByRole('button', { name: t('app.confirm') })
    expect(confirm).toBeDisabled()
    await userEvent.type(within(dialog).getByRole('textbox'), 'step-50')
    await userEvent.click(confirm)

    await waitFor(() =>
      expect(screen.queryByRole('dialog', { name: t('training.deleteCheckpoint') })).toBeNull(),
    )
    const deletion = calls.find((call) => call.path === '/v1/checkpoints/ckpt-50/delete')
    expect(deletion?.body).toMatchObject({ confirm_name: 'step-50' })
    await waitFor(() =>
      expect(
        screen.queryByRole('button', { name: `${t('training.deleteCheckpoint')} · step-50` }),
      ).toBeNull(),
    )
    // The list was requested again (the deleted row is gone).
    expect(
      calls.filter((call) => call.path === `/v1/runs/${RUN_ID}/checkpoints`).length,
    ).toBeGreaterThan(1)
  })

  it('if the server rejects, the reason stays above the table', async () => {
    mount({
      'POST /v1/checkpoints/ckpt-100/delete': apiError(
        409,
        'checkpoint_in_use',
        'Bu checkpoint model versiyonunun agirligi.',
      ),
    })
    // Best checkpoint: the dialog states the reason up front.
    await userEvent.click(
      await screen.findByRole('button', { name: `${t('training.deleteCheckpoint')} · step-100` }),
    )
    const dialog = await screen.findByRole('dialog', { name: t('training.deleteCheckpoint') })
    expect(
      within(dialog).getAllByText(new RegExp(t('training.checkpointDeleteBestHint').slice(0, 20)))
        .length,
    ).toBeGreaterThan(0)
    await userEvent.type(within(dialog).getByRole('textbox'), 'step-100')
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.confirm') }))

    const alert = await screen.findByText(t('training.checkpointDeleteRefused', { step: 100 }))
    expect(alert.closest('[role="alert"]')).toHaveTextContent(
      'Bu checkpoint model versiyonunun agirligi.',
    )
    expect(screen.queryByRole('dialog', { name: t('training.deleteCheckpoint') })).toBeNull()
  })

  it('on a best-checkpoint rejection it can still be deleted with explicit confirmation', async () => {
    const api = mount({
      'POST /v1/checkpoints/ckpt-100/delete': (call: RecordedCall) =>
        call.query.get('allow_best') === 'true'
          ? { message: 'Checkpoint silindi.' }
          : apiError(409, 'checkpoint_best', 'En iyi checkpoint silinemez.'),
    })
    await userEvent.click(
      await screen.findByRole('button', { name: `${t('training.deleteCheckpoint')} · step-100` }),
    )
    const dialog = await screen.findByRole('dialog', { name: t('training.deleteCheckpoint') })
    await userEvent.type(within(dialog).getByRole('textbox'), 'step-100')
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.confirm') }))

    const force = await screen.findByRole('button', {
      name: t('training.checkpointDeleteBestForce'),
    })
    await userEvent.click(force)
    await waitFor(() =>
      expect(
        api.calls.some(
          (call) =>
            call.path === '/v1/checkpoints/ckpt-100/delete' &&
            call.query.get('allow_best') === 'true' &&
            (call.body as { confirm_name?: string } | undefined)?.confirm_name === 'step-100',
        ),
      ).toBe(true),
    )
    await waitFor(() =>
      expect(
        screen.queryByRole('button', { name: t('training.checkpointDeleteBestForce') }),
      ).toBeNull(),
    )
  })

  it('deletion is cancelled; the rejection warning is closed; that checkpoint is evaluated from the row', async () => {
    const { calls } = mount({
      'POST /v1/checkpoints/ckpt-150/delete': apiError(
        409,
        'checkpoint_protected',
        'Korunan checkpoint silinemez.',
      ),
    })
    const remove = await screen.findByRole('button', {
      name: `${t('training.deleteCheckpoint')} · step-150`,
    })
    await userEvent.click(remove)
    let dialog = await screen.findByRole('dialog', { name: t('training.deleteCheckpoint') })
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.cancel') }))
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(calls.some((call) => call.path === '/v1/checkpoints/ckpt-150/delete')).toBe(false)

    await userEvent.click(remove)
    dialog = await screen.findByRole('dialog', { name: t('training.deleteCheckpoint') })
    await userEvent.type(within(dialog).getByRole('textbox'), 'step-150')
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.confirm') }))
    // A known rejection code in the UI language; the alert can be dismissed.
    const title = await screen.findByText(t('training.checkpointDeleteRefused', { step: 150 }))
    const alert = title.closest('[role="alert"]') as HTMLElement
    expect(alert).toHaveTextContent(t('training.checkpointDeleteProtectedHint'))
    await userEvent.click(within(alert).getByRole('button', { name: t('app.close') }))
    expect(screen.queryByText(t('training.checkpointDeleteRefused', { step: 150 }))).toBeNull()

    await userEvent.click(
      screen.getByRole('button', { name: `${t('evaluations.run')} · step-150` }),
    )
    const evaluation = await screen.findByRole('dialog', { name: t('evaluations.run') })
    expect(within(evaluation).getByText('log-siniflandirici · step-150')).toBeInTheDocument()
  })

  it('a known rejection code is explained in the UI language', async () => {
    mount({
      'POST /v1/checkpoints/ckpt-50/delete': new Response(
        JSON.stringify({
          code: 'checkpoint_in_use',
          message: 'sunucu metni',
          detail: { model_versions: ['log-siniflandirici v2'] },
        }),
        { status: 409, headers: { 'content-type': 'application/json' } },
      ),
    })
    await userEvent.click(
      await screen.findByRole('button', { name: `${t('training.deleteCheckpoint')} · step-50` }),
    )
    const dialog = await screen.findByRole('dialog', { name: t('training.deleteCheckpoint') })
    await userEvent.type(within(dialog).getByRole('textbox'), 'step-50')
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.confirm') }))
    expect(
      await screen.findByText(
        t('training.checkpointDeleteInUse', { versions: 'log-siniflandirici v2' }),
      ),
    ).toBeInTheDocument()
  })
})
