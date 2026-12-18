import { screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { Route, Routes } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import LabelingWorkspacePage from './LabelingWorkspacePage'
import {
  apiError,
  signInAsMaintainer,
  stubApi,
  type RecordedCall,
} from '@/components/domain/lifecycle.testing'
import { useToastStore } from '@/components/ui/feedback'
import i18n from '@/i18n'
import { useAuthStore } from '@/store/auth'
import { renderWithProviders } from '@/test/utils'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)
const LP = 'lp-1'

function makeProject(overrides: Record<string, unknown> = {}) {
  return {
    id: LP,
    project_id: 'p1',
    name: 'Saldiri etiketleri',
    description: null,
    kind: 'text-classification',
    source_dataset_version_id: 'dsv-1',
    label_schema_json: { labels: ['benign', 'sql_injection', 'xss'], multi_label: false },
    guideline_md: 'Belirsizse "belirsiz" isaretleyin.',
    status: 'active',
    created_at: '2026-10-20T10:00:00Z',
    progress: {
      total: 3,
      counts: { skipped: 1, uncertain: 0, pending: 2 },
      annotated: 1,
      progress: 1 / 3,
      golden: {
        measured: true,
        accuracy: 0.5,
        correct: 1,
        answered: 2,
        misses: [{ order_index: 2 }],
      },
    },
    ...overrides,
  }
}

const task = (index: number, payload: Record<string, unknown> = {}) => ({
  id: `task-${index}`,
  label_project_id: LP,
  order_index: index,
  payload_json: { text: `gorev metni ${index}`, ...payload },
  status: 'pending',
})

/** The next task by `after_index`: 0 -> 1 -> 2 -> done. */
function mount(extra: Record<string, unknown> = {}, project = makeProject()) {
  const api = stubApi({
    [`GET /v1/labeling/projects/${LP}`]: project,
    [`GET /v1/labeling/projects/${LP}/next-task`]: (call: RecordedCall) => {
      const after = call.query.get('after_index')
      const next = after === null ? 0 : Number(after) + 1
      return next > 2 ? null : task(next, next === 0 ? { existing_label: 'benign' } : {})
    },
    ...extra,
  })
  renderWithProviders(
    <Routes>
      <Route path="/app/labeling/:labelProjectId" element={<LabelingWorkspacePage />} />
    </Routes>,
    { route: `/app/labeling/${LP}` },
  )
  return api
}

const annotations = (calls: RecordedCall[]) =>
  calls
    .filter((call) => call.method === 'POST' && call.path.endsWith('/annotate'))
    .map((call): Record<string, unknown> => ({ path: call.path, ...(call.body as object) }))

/** jsdom's File object does not provide `text()` (browsers do). */
function jsonFile(content: string, name: string): File {
  const file = new File([content], name, { type: 'application/json' })
  if (typeof file.text !== 'function') {
    Object.defineProperty(file, 'text', { value: async () => content })
  }
  return file
}
const lastToast = () => useToastStore.getState().toasts.at(-1)
const saveButton = () =>
  screen.getByRole('button', { name: new RegExp(`^${t('labeling.annotate')}`) })

describe('Labeling workspace', () => {
  beforeEach(() => {
    signInAsMaintainer()
    useToastStore.setState({ toasts: [] })
  })
  afterEach(() => {
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
  })

  it('a label is clicked and chosen with a digit; save, uncertain and skip move to the next task', async () => {
    const { calls } = mount({
      'POST /v1/labeling/tasks/task-0/annotate': { ok: true },
      'POST /v1/labeling/tasks/task-1/annotate': { ok: true },
      'POST /v1/labeling/tasks/task-2/skip': { ok: true },
    })
    expect(await screen.findByText('gorev metni 0')).toBeInTheDocument()
    expect(screen.getByText('Belirsizse "belirsiz" isaretleyin.')).toBeInTheDocument()
    expect(screen.getByText(`${t('evaluations.trueLabel')}: benign`)).toBeInTheDocument()
    // Gold sample hit rate and missed tasks.
    expect(screen.getByText(t('labeling.goldenMisses', { indices: '#3' }))).toBeInTheDocument()

    expect(saveButton()).toBeDisabled()
    await userEvent.click(screen.getByRole('button', { name: /sql_injection/ }))
    expect(saveButton()).toBeEnabled()
    // In a single-label project a digit changes the selection.
    await userEvent.keyboard('3')
    await userEvent.click(saveButton())
    expect(await screen.findByText('#2')).toBeInTheDocument()

    await userEvent.keyboard('1')
    await userEvent.click(
      screen.getByRole('button', { name: new RegExp(t('labeling.markUncertain')) }),
    )
    expect(await screen.findByText('#3')).toBeInTheDocument()

    await userEvent.click(screen.getByRole('button', { name: new RegExp(t('labeling.skip')) }))
    expect(await screen.findByText(t('labeling.allDone'))).toBeInTheDocument()

    expect(annotations(calls)).toEqual([
      expect.objectContaining({
        path: '/v1/labeling/tasks/task-0/annotate',
        value: { labels: ['xss'] },
        is_uncertain: false,
      }),
      expect.objectContaining({
        path: '/v1/labeling/tasks/task-1/annotate',
        value: { labels: ['benign'] },
        is_uncertain: true,
      }),
    ])
    expect(calls.some((call) => call.path === '/v1/labeling/tasks/task-2/skip')).toBe(true)
  })

  it('shortcuts: Enter saves, U uncertain, S skips; in a multi-label project a digit toggles', async () => {
    const { calls } = mount(
      {
        'POST /v1/labeling/tasks/task-0/annotate': { ok: true },
        'POST /v1/labeling/tasks/task-1/annotate': { ok: true },
        'POST /v1/labeling/tasks/task-2/skip': { ok: true },
      },
      makeProject({
        label_schema_json: { labels: ['benign', 'sql_injection', 'xss'], multi_label: true },
      }),
    )
    await screen.findByText('gorev metni 0')
    // Enter without an answer does not save.
    await userEvent.keyboard('{Enter}')
    await userEvent.keyboard('1')
    await userEvent.keyboard('3')
    await userEvent.keyboard('1')
    await userEvent.click(screen.getByRole('button', { name: /sql_injection/ }))
    await userEvent.click(screen.getByRole('button', { name: /sql_injection/ }))
    await userEvent.click(screen.getByRole('button', { name: /benign/ }))
    // Enter saves even while a button is focused (it does not click the button).
    await userEvent.keyboard('{Enter}')
    expect(await screen.findByText('#2')).toBeInTheDocument()

    await userEvent.keyboard('2')
    await userEvent.keyboard('u')
    expect(await screen.findByText('#3')).toBeInTheDocument()
    await userEvent.keyboard('s')
    expect(await screen.findByText(t('labeling.allDone'))).toBeInTheDocument()

    expect(annotations(calls).map((entry) => [entry.value, entry.is_uncertain])).toEqual([
      [{ labels: ['xss', 'benign'] }, false],
      [{ labels: ['sql_injection'] }, true],
    ])
  })

  it('save and skip rejections stay on the task and write the reason', async () => {
    const { calls } = mount({
      'POST /v1/labeling/tasks/task-0/annotate': apiError(409, 'conflict', 'Gorev kilitli'),
      'POST /v1/labeling/tasks/task-0/skip': apiError(409, 'conflict', 'Gorev baskasina atandi'),
    })
    await screen.findByText('gorev metni 0')
    await userEvent.click(screen.getByRole('button', { name: /xss/ }))
    await userEvent.click(saveButton())
    expect(await screen.findByText('Gorev kilitli')).toBeInTheDocument()
    expect(screen.getByText('gorev metni 0')).toBeInTheDocument()

    // A rejected skip used to go uncaught: the button and the S shortcut stayed silent.
    await userEvent.click(screen.getByRole('button', { name: new RegExp(t('labeling.skip')) }))
    expect(await screen.findByText('Gorev baskasina atandi')).toBeInTheDocument()
    expect(screen.queryByText('Gorev kilitli')).toBeNull()
    expect(screen.getByText('#1')).toBeInTheDocument()
    expect(calls.filter((call) => call.path.endsWith('/skip'))).toHaveLength(1)
  })

  it('a new dataset version is produced; Label Studio is downloaded and imported; rejections are reported', async () => {
    let exports = 0
    let downloads = 0
    let imports = 0
    const { calls } = mount({
      [`POST /v1/labeling/projects/${LP}/export/dataset-version`]: () =>
        ++exports === 1 ? apiError(409, 'conflict', 'Etiketlenmis gorev yok') : { id: 'dsv-9' },
      [`GET /v1/labeling/projects/${LP}/export/label-studio`]: () =>
        ++downloads === 1
          ? apiError(403, 'forbidden', 'Disa aktarma yetkiniz yok')
          : [{ id: 1, data: { text: 'x' } }],
      [`POST /v1/labeling/projects/${LP}/import/label-studio`]: () =>
        ++imports === 1 ? apiError(422, 'conflict', 'Gorev kimligi bilinmiyor') : { imported: 2 },
    })
    await screen.findByText('gorev metni 0')

    const produce = screen.getByRole('button', { name: t('labeling.exportDataset') })
    await userEvent.click(produce)
    await waitFor(() =>
      expect(lastToast()).toMatchObject({ tone: 'danger', title: 'Etiketlenmis gorev yok' }),
    )
    await userEvent.click(produce)
    await waitFor(() =>
      expect(lastToast()).toMatchObject({ tone: 'ok', title: t('labeling.exported') }),
    )

    const original = { create: URL.createObjectURL, revoke: URL.revokeObjectURL }
    const files: string[] = []
    URL.createObjectURL = vi.fn(() => 'blob:ls')
    URL.revokeObjectURL = vi.fn()
    vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (
      this: HTMLAnchorElement,
    ) {
      files.push(this.download)
    })
    try {
      const download = screen.getByRole('button', { name: t('labeling.exportLabelStudio') })
      await userEvent.click(download)
      await waitFor(() =>
        expect(lastToast()).toMatchObject({ tone: 'danger', title: 'Disa aktarma yetkiniz yok' }),
      )
      expect(files).toEqual([])
      await userEvent.click(download)
      await waitFor(() => expect(files).toEqual([`label-studio-${LP}.json`]))
    } finally {
      URL.createObjectURL = original.create
      URL.revokeObjectURL = original.revoke
    }

    const input = screen.getByLabelText(t('labeling.importLabelStudio')) as HTMLInputElement
    // A broken file does not go to the server; the reason is given.
    await userEvent.upload(input, jsonFile('{bozuk', 'bozuk.json'))
    await waitFor(() =>
      expect(lastToast()).toMatchObject({ tone: 'danger', title: t('labeling.importInvalid') }),
    )
    const tasks = [
      { id: 1, annotations: [] },
      { id: 2, annotations: [] },
    ]
    const good = jsonFile(JSON.stringify(tasks), 'ls.json')
    await userEvent.upload(input, good)
    await waitFor(() =>
      expect(lastToast()).toMatchObject({ tone: 'danger', title: 'Gorev kimligi bilinmiyor' }),
    )
    // The same file can be selected again.
    await userEvent.upload(input, good)
    await waitFor(() =>
      expect(lastToast()).toMatchObject({
        tone: 'ok',
        title: t('labeling.imported', { count: 2 }),
      }),
    )
    const sent = calls.filter((call) => call.path.endsWith('/import/label-studio'))
    expect(sent).toHaveLength(2)
    expect(sent[1]!.body).toEqual({ tasks })
  })

  it('the transcript is corrected; letters are not shortcuts in the text field, Ctrl+Enter saves', async () => {
    const { calls } = mount(
      { 'POST /v1/labeling/tasks/task-0/annotate': { ok: true } },
      makeProject({ kind: 'transcript-correction', label_schema_json: { language: 'tr' } }),
    )
    const box = await screen.findByRole('textbox', { name: t('labeling.transcript') })
    expect(box).toHaveValue('gorev metni 0')
    await userEvent.clear(box)
    await userEvent.type(box, 'duzeltilmis metin su')
    expect(calls.some((call) => call.path.endsWith('/skip'))).toBe(false)
    await userEvent.keyboard('{Control>}{Enter}{/Control}')
    expect(await screen.findByText('#2')).toBeInTheDocument()
    expect(annotations(calls)[0]).toMatchObject({ value: { text: 'duzeltilmis metin su' } })
  })

  it('without labeling permission no task is requested and the reason is written', async () => {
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
    const { calls } = mount()
    expect(
      await screen.findByText(
        t('errors.permission_denied', { permission: t('permissions.labeling.annotate') }),
      ),
    ).toBeInTheDocument()
    expect(calls.some((call) => call.path.endsWith('/next-task'))).toBe(false)
    expect(screen.queryByRole('button', { name: t('labeling.exportDataset') })).toBeNull()
  })

  it('if the project and task fail to load "retry" requests them again', async () => {
    let projectReads = 0
    let taskReads = 0
    mount({
      [`GET /v1/labeling/projects/${LP}`]: () =>
        ++projectReads === 1 ? apiError(500, 'internal_error', 'x') : makeProject(),
      [`GET /v1/labeling/projects/${LP}/next-task`]: () =>
        ++taskReads === 1 ? apiError(500, 'internal_error', 'x') : task(0),
    })
    await userEvent.click(await screen.findByRole('button', { name: t('app.retry') }))
    expect(await screen.findByRole('heading', { name: 'Saldiri etiketleri' })).toBeInTheDocument()
    await waitFor(() => expect(taskReads).toBe(1))
    await userEvent.click(await screen.findByRole('button', { name: t('app.retry') }))
    expect(await screen.findByText('gorev metni 0')).toBeInTheDocument()
    expect([projectReads, taskReads]).toEqual([2, 2])
  })
})

describe('Judge reference: shortcuts and agreement rejection', () => {
  beforeEach(() => signInAsMaintainer())
  afterEach(() => vi.unstubAllGlobals())

  it('a digit picks the score on the scale, a digit outside the scale is ignored; an agreement rejection is written', async () => {
    const { calls } = mount(
      {
        'POST /v1/labeling/tasks/task-0/annotate': { ok: true },
        [`POST /v1/labeling/projects/${LP}/judge-agreement`]: apiError(
          409,
          'conflict',
          'Puanlanmis gorev yok',
        ),
      },
      makeProject({
        kind: 'judge-score',
        source_eval_run_id: 'eval-1',
        label_schema_json: { scale: [1, 5], criterion: 'dogruluk' },
      }),
    )
    await screen.findByRole('group', { name: t('labeling.judgeScore') })
    await userEvent.keyboard('7')
    expect(screen.getByRole('button', { name: '5' })).toHaveAttribute('aria-pressed', 'false')
    await userEvent.keyboard('5')
    expect(screen.getByRole('button', { name: '5' })).toHaveAttribute('aria-pressed', 'true')
    await userEvent.keyboard('{Enter}')
    await waitFor(() => expect(annotations(calls)[0]).toMatchObject({ value: { score: 5 } }))

    await userEvent.click(screen.getByRole('button', { name: t('labeling.judgeAgreementCompute') }))
    expect(await screen.findByText('Puanlanmis gorev yok')).toBeInTheDocument()
  })
})
