import { cleanup, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { Route, Routes } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import ModelVersionPage from './ModelVersionPage'
import { CommandPalette } from '@/components/layout/CommandPalette'
import { useToastStore } from '@/components/ui/feedback'
import i18n from '@/i18n'
import { renderWithProviders } from '@/test/utils'
import {
  CHECKPOINTS,
  JOB_ID,
  PROJECT_ID,
  RUN_ID,
  VERSION_ID,
  apiError,
  makeGate,
  makeJob,
  makeSuite,
  makeVersion,
  page,
  signInAsMaintainer,
  signInAsResearcher,
  stubApi,
  type RecordedCall,
} from '@/components/domain/lifecycle.testing'
import type { ModelVersionDetail, PromoteGateResult } from '@/lib/types'
import { useAuthStore } from '@/store/auth'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

const GOLD_EVALUATION = {
  id: 'eval-1',
  suite_id: 'suite-gold',
  project_id: PROJECT_ID,
  model_version_id: VERSION_ID,
  checkpoint_id: null,
  status: 'completed',
  baseline_kind: 'majority',
  is_mock: false,
  started_at: '2026-09-25T11:00:00Z',
  finished_at: '2026-09-25T11:05:00Z',
  error_message: null,
  created_at: '2026-09-25T11:00:00Z',
  model_name: 'log-siniflandirici v2',
  headline_metric: { key: 'f1_macro', value: 0.8412, lower_is_better: false },
}

function mount({
  version = makeVersion(),
  gate = makeGate(),
  evaluations = [] as unknown[],
  route = `/app/models/versions/${VERSION_ID}`,
  targets = [] as unknown[],
  extra = {} as Record<string, unknown>,
}: {
  version?: ModelVersionDetail
  gate?: PromoteGateResult
  evaluations?: unknown[]
  route?: string
  targets?: unknown[]
  /** Extra or replaced routes (file list, exports...). */
  extra?: Record<string, unknown>
} = {}) {
  const api = stubApi({
    [`/v1/model-versions/${VERSION_ID}`]: version,
    [`/v1/model-versions/${VERSION_ID}/files`]: {
      model_version_id: VERSION_ID,
      files: [],
      total_size_bytes: 0,
    },
    [`/v1/model-versions/${VERSION_ID}/card`]: {
      generated_markdown: '# kart',
      edited_markdown: null,
      effective_markdown: '# kart',
    },
    [`/v1/model-versions/${VERSION_ID}/promote-gate`]: gate,
    [`POST /v1/model-versions/${VERSION_ID}/status`]: { ...version, status: 'validated' },
    [`PUT /v1/model-versions/${VERSION_ID}/card`]: {
      generated_markdown: '# kart',
      edited_markdown: '# duzenlenmis kart',
      effective_markdown: '# duzenlenmis kart',
    },
    '/v1/exports': page([]),
    '/v1/exports/targets': targets,
    '/v1/evaluation-runs': page(evaluations),
    '/v1/evaluation-suites': [makeSuite()],
    [`/v1/projects/${PROJECT_ID}`]: { id: PROJECT_ID, name: 'Cyber', require_two_person: false },
    [`/v1/runs/${RUN_ID}`]: { id: RUN_ID, job_id: JOB_ID, project_id: PROJECT_ID },
    [`/v1/training/jobs/${JOB_ID}`]: makeJob(),
    '/v1/dataset-versions/dsv-1': { id: 'dsv-1', dataset_id: 'ds-1', version_no: 1 },
    [`/v1/runs/${RUN_ID}/checkpoints`]: CHECKPOINTS,
    '/v1/approval-requests': [],
    '/v1/models': page([]),
    ...extra,
  })
  renderWithProviders(
    <>
      <Routes>
        <Route path="/app/models/versions/:versionId" element={<ModelVersionPage />} />
        <Route path="/app/evaluations/:id" element={<p>degerlendirme sayfasi</p>} />
      </Routes>
      <CommandPalette />
    </>,
    { route },
  )
  return api
}

/** The page header (the h1's header); panel titles use <header> too. */
async function pageHeader(): Promise<HTMLElement> {
  const title = await screen.findByRole('heading', { level: 1 })
  return title.closest('header') as HTMLElement
}

describe('Model version: decision center', () => {
  beforeEach(() => signInAsResearcher())

  it('the promotion gate is read when the page opens; the readiness list is visible without a dialog', async () => {
    const { calls } = mount()
    const readiness = await screen.findByTestId('readiness')
    await waitFor(() => expect(within(readiness).getByText(makeGate().reason)).toBeInTheDocument())
    expect(calls.some((call) => call.path.endsWith('/promote-gate'))).toBe(true)
    // No dialog was opened.
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(within(readiness).getByText(t('flows.readiness.goldMissing'))).toBeInTheDocument()
    expect(
      within(readiness).getByText(t('flows.readiness.dossierMissing', { count: 1 })),
    ).toBeInTheDocument()
  })

  it('on an unevaluated draft the single primary action is "Evaluate"; Promote is not shown', async () => {
    mount()
    await screen.findByTestId('readiness')
    const header = await pageHeader()
    const primary = within(header)
      .getAllByRole('button')
      .filter((button) => button.className.includes('bg-signal'))
    expect(primary).toHaveLength(1)
    expect(primary[0]).toHaveTextContent(t('flows.nextSteps.evaluate'))
    expect(within(header).queryByRole('button', { name: t('models.promote') })).toBeNull()
  })

  it('on an evaluated draft the primary action is "Validate" and it sets the state to validated', async () => {
    const { calls } = mount({ evaluations: [GOLD_EVALUATION] })
    const header = await pageHeader()
    const validate = await within(header).findByRole('button', {
      name: t('flows.version.validate'),
    })
    expect(validate.className).toContain('bg-signal')
    await userEvent.click(validate)
    await waitFor(() =>
      expect(calls.find((call) => call.method === 'POST')?.body).toEqual({ status: 'validated' }),
    )
  })

  it('on a validated version the promotion dialog shows the comparison as a TABLE', async () => {
    signInAsMaintainer()
    mount({
      version: makeVersion({ status: 'validated' }),
      evaluations: [GOLD_EVALUATION],
      gate: makeGate({
        allowed: true,
        requires_override: false,
        reason: "Gold set 'f1_macro' metriginde mevcut versiyondan iyi (0.84 / 0.8).",
        dossier: { complete: true, missing_items: [], gaps: [] },
        comparison: {
          primary_metric: 'f1_macro',
          candidate: 0.84,
          incumbent: 0.8,
          incumbent_version_no: 1,
          is_better: true,
          delta: 0.04,
          latency: { measured: false },
          significance: { sample_count: 500, below_detectable: false, intervals_overlap: false },
        },
      }),
    })
    const header = await pageHeader()
    const promote = await within(header).findByRole('button', { name: t('models.promote') })
    expect(promote.className).toContain('bg-signal')
    await userEvent.click(promote)
    const dialog = await screen.findByRole('dialog', { name: t('models.promoteGate') })
    expect(within(dialog).getByRole('table')).toBeInTheDocument()
    expect(within(dialog).getByText(t('flows.promote.better'))).toBeInTheDocument()
    expect(dialog.textContent).not.toContain('"primary_metric"')
  })

  it('the lineage chain uses names and links instead of short UUIDs', async () => {
    mount()
    const lineage = await screen.findByTestId('lineage')
    const run = await within(lineage).findByRole('link', { name: /log-siniflandirici/ })
    expect(run).toHaveAttribute('href', `/app/runs/${JOB_ID}`)
    expect(await within(lineage).findByRole('link', { name: /SOC logs v1/ })).toHaveAttribute(
      'href',
      '/app/datasets/ds-1',
    )
    expect(await within(lineage).findByText('step-100 ★')).toBeInTheDocument()
  })

  it('evaluations tab: translated state and headline metric', async () => {
    mount({ evaluations: [GOLD_EVALUATION] })
    await userEvent.click(await screen.findByRole('tab', { name: `${t('evaluations.title')} (1)` }))
    const table = await screen.findByRole('table')
    expect(within(table).getByText(t('training.statuses.completed'))).toBeInTheDocument()
    expect(within(table).getByText('0.8412')).toBeInTheDocument()
    expect(within(table).getByText('SOC gold')).toBeInTheDocument()
  })

  it('all metrics grouped; the primary metric marked, a duplicate eval_loss is deduplicated', async () => {
    mount()
    const groups = await screen.findByTestId('metric-groups')
    const primaryRow = groups.querySelector('[data-primary="true"]')
    expect(primaryRow).toHaveTextContent('eval/f1_macro')
    const evaluation = within(groups).getByRole('region', {
      name: t('flows.metrics.groups.evaluation'),
    })
    expect(within(evaluation).queryByText('eval_loss')).toBeNull()
    const system = within(groups).getByRole('region', { name: t('flows.metrics.groups.system') })
    expect(within(system).getByText('train/total_flos')).toBeInTheDocument()
  })

  it('the version is archived; it says the weights are not deleted and it can be undone', async () => {
    signInAsMaintainer()
    const { calls } = mount()
    const header = await pageHeader()
    await userEvent.click(within(header).getByRole('button', { name: t('models.archive.action') }))
    const dialog = await screen.findByRole('dialog')
    expect(within(dialog).getByText(t('models.archive.description'))).toBeInTheDocument()
    expect(within(dialog).queryByText(t('models.archive.promotedWarning'))).toBeNull()
    await userEvent.click(within(dialog).getByRole('button', { name: t('models.archive.confirm') }))
    await waitFor(() =>
      expect(
        calls.find((call) => call.method === 'POST' && call.path.endsWith('/status'))?.body,
      ).toEqual({ status: 'archived' }),
    )
  })

  it('a contributor does not see the archive, promote and Hub publish buttons (no permission)', async () => {
    mount({ version: makeVersion({ status: 'validated' }) })
    const header = await pageHeader()
    expect(within(header).queryByRole('button', { name: t('models.archive.action') })).toBeNull()
    expect(within(header).queryByRole('button', { name: t('models.promote') })).toBeNull()
    expect(within(header).queryByRole('button', { name: t('exports.publish.title') })).toBeNull()
    // Validation and export are available to a contributor.
    expect(within(header).getByRole('button', { name: t('exports.create') })).toBeInTheDocument()
  })

  it('archiving a promoted version warns that no live version will be left', async () => {
    signInAsMaintainer()
    mount({ version: makeVersion({ status: 'promoted' }) })
    const header = await pageHeader()
    await userEvent.click(within(header).getByRole('button', { name: t('models.archive.action') }))
    expect(await screen.findByText(t('models.archive.promotedWarning'))).toBeInTheDocument()
  })

  it('an archived version is restored to draft', async () => {
    const { calls } = mount({ version: makeVersion({ status: 'archived' }) })
    const header = await pageHeader()
    expect(within(header).queryByRole('button', { name: t('models.archive.action') })).toBeNull()
    await userEvent.click(within(header).getByRole('button', { name: t('models.archive.restore') }))
    await waitFor(() =>
      expect(
        calls.find((call) => call.method === 'POST' && call.path.endsWith('/status'))?.body,
      ).toEqual({ status: 'draft' }),
    )
  })

  it('a version is deleted after its full name is typed', async () => {
    signInAsMaintainer()
    useToastStore.setState({ toasts: [] })
    const { calls } = mount({
      extra: {
        [`POST /v1/model-versions/${VERSION_ID}/delete`]: { model_id: 'model-1', version_no: 2 },
      },
    })
    const header = await pageHeader()
    await userEvent.click(within(header).getByRole('button', { name: t('models.delete.action') }))
    const dialog = await screen.findByRole('dialog')
    expect(within(dialog).getByText(t('models.delete.description'))).toBeInTheDocument()
    const confirm = within(dialog).getByRole('button', { name: t('app.confirm') })
    expect(confirm).toBeDisabled()
    await userEvent.type(within(dialog).getByRole('textbox'), 'log-siniflandirici v2')
    await userEvent.click(confirm)
    await waitFor(() =>
      expect(
        calls.find((call) => call.method === 'POST' && call.path.endsWith('/delete'))?.body,
      ).toEqual({ confirm_name: 'log-siniflandirici v2' }),
    )
    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        tone: 'ok',
        title: t('models.delete.done'),
      }),
    )
  })

  it('a refused delete names what still uses the version and keeps the dialog', async () => {
    signInAsMaintainer()
    useToastStore.setState({ toasts: [] })
    mount({
      extra: {
        [`POST /v1/model-versions/${VERSION_ID}/delete`]: apiError(
          409,
          'version_has_exports',
          'Exports were made from this version; delete them on the Exports page first.',
          { exports: 2 },
        ),
      },
    })
    const header = await pageHeader()
    await userEvent.click(within(header).getByRole('button', { name: t('models.delete.action') }))
    const dialog = await screen.findByRole('dialog')
    await userEvent.type(within(dialog).getByRole('textbox'), 'log-siniflandirici v2')
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.confirm') }))
    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        tone: 'danger',
        title: t('errors.version_has_exports', { exports: 2 }),
      }),
    )
    expect(screen.getByRole('dialog')).toBeInTheDocument()
  })

  it('a promoted version and a contributor get no delete button', async () => {
    signInAsMaintainer()
    mount({ version: makeVersion({ status: 'promoted' }) })
    let header = await pageHeader()
    expect(within(header).queryByRole('button', { name: t('models.delete.action') })).toBeNull()
    cleanup()
    signInAsResearcher()
    mount()
    header = await pageHeader()
    expect(within(header).queryByRole('button', { name: t('models.delete.action') })).toBeNull()
  })

  it('export targets in the UI language; the Hub publish stays in its own dialog', async () => {
    // The server name and description are ASCII Turkish; the Hub target returned
    // `hub_repo_id_empty` in this dialog with an empty configuration.
    const target = (key: string, name: string, description: string) => ({
      target: key,
      name,
      description,
      requires_gpu: false,
      options: {},
      available: true,
      unavailable_reason: null,
    })
    mount({
      route: `/app/models/versions/${VERSION_ID}?action=export`,
      targets: [
        target(
          'adapter-only',
          'Yalnizca adapter',
          'LoRA agirliklari + adapter_config.json + README.',
        ),
        target('gguf', 'GGUF (llama.cpp)', 'convert_hf_to_gguf.py + quantize.'),
        target('huggingface-hub', "Hugging Face Hub'a yayinla", 'Hub.'),
      ],
    })
    const dialog = await screen.findByRole('dialog')
    expect(within(dialog).getByTestId('export-target-description')).toHaveTextContent(
      t('exports.targetDescriptions.adapter-only'),
    )
    await userEvent.click(
      within(dialog).getByRole('button', { name: new RegExp(t('exports.target')) }),
    )
    const options = (await screen.findAllByRole('option')).map((option) => option.textContent)
    expect(options).toEqual([t('exports.targets.adapter-only'), t('exports.targets.gguf')])
    expect(screen.queryByText('Yalnizca adapter')).toBeNull()
  })

  it('a target that does not work on this install cannot be chosen', async () => {
    mount({
      route: `/app/models/versions/${VERSION_ID}?action=export`,
      targets: [
        {
          target: 'adapter-only',
          name: 'Yalnizca adapter',
          description: 'LoRA.',
          requires_gpu: false,
          options: {},
          available: true,
          unavailable_reason: null,
        },
        {
          target: 'vllm-ready',
          name: 'vLLM',
          description: 'vLLM.',
          requires_gpu: true,
          options: {},
          available: false,
          unavailable_reason: 'host',
        },
      ],
    })
    const dialog = await screen.findByRole('dialog')
    await userEvent.click(
      within(dialog).getByRole('button', { name: new RegExp(t('exports.target')) }),
    )
    const blocked = (await screen.findAllByRole('option')).find((option) =>
      option.textContent?.includes(t('exports.unavailableHere')),
    )
    expect(blocked).toHaveAttribute('aria-disabled', 'true')
  })

  it('the model card is edited; saving sends the edited text', async () => {
    // The model card used to be read-only; editing was in the API.
    const { calls } = mount()
    await userEvent.click(await screen.findByRole('tab', { name: t('models.card') }))
    await userEvent.click(await screen.findByRole('button', { name: t('datasets.cardEdit') }))
    const box = screen.getByRole('textbox')
    expect(box).toHaveValue('# kart')
    await userEvent.clear(box)
    await userEvent.type(box, '# duzenlenmis kart')
    await userEvent.click(screen.getByRole('button', { name: t('dataOps.cardSave') }))
    await waitFor(() =>
      expect(
        calls.find((call) => call.method === 'PUT' && call.path.endsWith('/card'))?.body,
      ).toEqual({ edited_markdown: '# duzenlenmis kart' }),
    )
  })

  it('?action=promote opens the promotion dialog (coming from the evaluation detail)', async () => {
    mount({ route: `/app/models/versions/${VERSION_ID}?action=promote` })
    expect(await screen.findByRole('dialog', { name: t('models.promoteGate') })).toBeInTheDocument()
    // A draft version cannot be promoted: the reason and the fix are in the dialog.
    expect(screen.getByText(t('flows.version.draftTitle'))).toBeInTheDocument()
  })
})

const TARGETS = [
  {
    target: 'adapter-only',
    name: 'Yalnizca adapter',
    description: 'LoRA.',
    requires_gpu: false,
    options: {},
    available: true,
    unavailable_reason: null,
  },
  {
    target: 'gguf',
    name: 'GGUF',
    description: 'llama.cpp.',
    requires_gpu: false,
    options: {},
    available: true,
    unavailable_reason: null,
  },
]

function viewer(): void {
  useAuthStore.setState({
    user: {
      id: 'u-view',
      email: 'viewer@example.com',
      display_name: 'Viewer',
      is_active: true,
      last_login_at: null,
      roles: ['viewer'],
    },
    isReady: true,
  })
}

/** Finds the dialog by name and closes it with "Vazgec" or close (X). */
async function closeDialog(name: string, via: 'cancel' | 'close' = 'cancel') {
  const dialog = await screen.findByRole('dialog', { name })
  await userEvent.click(
    within(dialog).getByRole('button', { name: t(via === 'cancel' ? 'app.cancel' : 'app.close') }),
  )
  await waitFor(() => expect(screen.queryByRole('dialog', { name })).toBeNull())
}

describe('Model version: action buttons and dialogs', () => {
  beforeEach(() => {
    signInAsResearcher()
    useToastStore.setState({ toasts: [] })
  })
  afterEach(() => {
    vi.unstubAllGlobals()
    Object.defineProperty(navigator, 'clipboard', { value: undefined, configurable: true })
  })

  it('the evaluation dialog opens from the header, the decision panel, the readiness list and the empty tab', async () => {
    mount()
    const header = await pageHeader()
    await userEvent.click(
      within(header).getByRole('button', { name: t('flows.nextSteps.evaluate') }),
    )
    await closeDialog(t('evaluations.run'))

    await userEvent.click(screen.getByRole('button', { name: t('flows.decision.evaluateGold') }))
    await closeDialog(t('evaluations.run'), 'close')

    const readiness = screen.getByTestId('readiness')
    await userEvent.click(
      await within(readiness).findByRole('button', { name: t('flows.nextSteps.evaluate') }),
    )
    await closeDialog(t('evaluations.run'))

    await userEvent.click(screen.getByRole('tab', { name: `${t('evaluations.title')} (0)` }))
    expect(await screen.findByText(t('flows.version.notEvaluatedHint'))).toBeInTheDocument()
    const emptyAction = screen
      .getAllByRole('button', { name: t('flows.nextSteps.evaluate') })
      .find((button) => !header.contains(button) && !readiness.contains(button))!
    await userEvent.click(emptyAction)
    const dialog = await screen.findByRole('dialog', { name: t('evaluations.run') })
    // The target is this version; the gold set is suggested.
    expect(within(dialog).getByText('log-siniflandirici v2')).toBeInTheDocument()
  })

  it('clicking an evaluation row opens the result', async () => {
    mount({ evaluations: [GOLD_EVALUATION] })
    await userEvent.click(await screen.findByRole('tab', { name: `${t('evaluations.title')} (1)` }))
    await userEvent.click(await screen.findByText('0.8412', { selector: 'td *' }))
    expect(await screen.findByText('degerlendirme sayfasi')).toBeInTheDocument()
  })

  it('files tab: the download opens and the command is copied; a large file gets a warning', async () => {
    const writeText = vi.fn<(text: string) => Promise<void>>(async () => undefined)
    Object.defineProperty(navigator, 'clipboard', { value: { writeText }, configurable: true })
    const open = vi.spyOn(window, 'open').mockImplementation(() => null)
    const file = (name: string, path: string, size: number) => ({
      name,
      path,
      size_bytes: size,
      sha256: 'abcdef0123456789abcdef',
      created_at: null,
      artifact_id: null,
      artifact_type: 'adapter',
      bucket: 'models',
    })
    const { calls } = mount({
      extra: {
        [`/v1/model-versions/${VERSION_ID}/files`]: {
          model_version_id: VERSION_ID,
          files: [
            file('adapter_model.safetensors', 'versions/ver-1/adapter_model.safetensors', 1024),
            file('model-00001.safetensors', 'versions/ver-1/model-00001.safetensors', 3e9),
          ],
          total_size_bytes: 3e9 + 1024,
        },
        [`/v1/model-versions/${VERSION_ID}/download-url`]: ({ query }: RecordedCall) => ({
          url: `https://minio.local/${query.get('path')}`,
          curl: `curl -o out '${query.get('path')}'`,
          large_file_warning: String(query.get('path')).includes('00001'),
        }),
      },
    })
    await userEvent.click(await screen.findByRole('tab', { name: t('models.files') }))
    const table = await screen.findByRole('table')
    expect(within(table).getByText('versions/ver-1/adapter_model.safetensors')).toBeInTheDocument()
    expect(within(table).getAllByText('abcdef012345')).toHaveLength(2)

    await userEvent.click(
      screen.getByRole('button', {
        name: `${t('models.downloadCommand')} · adapter_model.safetensors`,
      }),
    )
    await waitFor(() =>
      expect(open).toHaveBeenCalledWith(
        'https://minio.local/versions/ver-1/adapter_model.safetensors',
        '_blank',
        'noopener',
      ),
    )
    expect(writeText).toHaveBeenCalledWith("curl -o out 'versions/ver-1/adapter_model.safetensors'")
    expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
      tone: 'ok',
      title: t('app.copied'),
    })
    const request = calls.find((c) => c.path.endsWith('/download-url'))
    expect(request?.query.get('bucket')).toBe('models')

    await userEvent.click(
      screen.getByRole('button', {
        name: `${t('models.downloadCommand')} · model-00001.safetensors`,
      }),
    )
    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        tone: 'warn',
        title: t('models.largeFileWarning'),
      }),
    )
    expect(open).toHaveBeenCalledTimes(2)
    open.mockRestore()
  })

  it('export: target and quantization go into the body; a rejection shows in the dialog, cancel closes it', async () => {
    let refuse = true
    const { calls } = mount({
      targets: TARGETS,
      extra: {
        'POST /v1/exports': () =>
          refuse
            ? apiError(409, 'export_target_busy', 'Bu hedefte suren bir disa aktarim var.')
            : { id: 'exp-1', status: 'queued' },
      },
    })
    const header = await pageHeader()
    const openExport = () =>
      userEvent.click(within(header).getByRole('button', { name: t('exports.create') }))
    await openExport()
    await closeDialog(t('exports.create'))
    await openExport()
    await closeDialog(t('exports.create'), 'close')

    await openExport()
    const dialog = await screen.findByRole('dialog', { name: t('exports.create') })
    await userEvent.click(
      within(dialog).getByRole('button', { name: new RegExp(`^${t('exports.target')}`) }),
    )
    await userEvent.click(await screen.findByRole('option', { name: t('exports.targets.gguf') }))
    await userEvent.click(
      within(dialog).getByRole('button', { name: new RegExp(`^${t('exports.quantizations')}`) }),
    )
    await userEvent.click(await screen.findByRole('option', { name: 'Q8_0' }))
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.create') }))
    // The rejection reason is read inside the open dialog (it does not stay on the page behind).
    expect(
      await within(dialog).findByText('Bu hedefte suren bir disa aktarim var.'),
    ).toBeInTheDocument()

    refuse = false
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.create') }))
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
    expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
      tone: 'ok',
      title: t('exports.started'),
    })
    const posts = calls.filter((c) => c.method === 'POST' && c.path === '/v1/exports')
    expect(posts.at(-1)?.body).toEqual({
      model_version_id: VERSION_ID,
      target: 'gguf',
      config: { quantizations: ['Q8_0'] },
    })
  })

  it('the readiness list and the lineage bar lead to the relevant tab or dialog', async () => {
    mount({
      targets: TARGETS,
      extra: {
        '/v1/exports': page([
          {
            id: 'exp-1',
            model_version_id: VERSION_ID,
            target: 'gguf',
            status: 'completed',
            created_at: '2026-09-25T12:00:00Z',
          },
        ]),
      },
    })
    const readiness = await screen.findByTestId('readiness')
    await userEvent.click(within(readiness).getByRole('button', { name: t('dossier.tab') }))
    expect(screen.getByRole('tab', { name: t('dossier.tab') })).toHaveAttribute(
      'aria-selected',
      'true',
    )

    await userEvent.click(within(readiness).getByRole('button', { name: t('exports.create') }))
    await closeDialog(t('exports.create'))

    const lineage = screen.getByTestId('lineage')
    await userEvent.click(within(lineage).getByRole('button', { name: /Exports/ }))
    expect(screen.getByRole('tab', { name: t('exports.title') })).toHaveAttribute(
      'aria-selected',
      'true',
    )
    const link = await screen.findByRole('link', { name: t('exports.targets.gguf') })
    expect(link).toHaveAttribute('href', '/app/exports?export=exp-1')
    const row = link.closest('tr')!
    expect(within(row).getByText(t('exports.statuses.completed'))).toBeInTheDocument()
  })

  it('without an export, an export is started from the empty tab', async () => {
    mount({ targets: TARGETS })
    await userEvent.click(await screen.findByRole('tab', { name: t('exports.title') }))
    expect(await screen.findByText(t('exports.emptyTitle'))).toBeInTheDocument()
    const header = await pageHeader()
    const emptyAction = screen
      .getAllByRole('button', { name: t('exports.create') })
      .find(
        (button) => !header.contains(button) && !screen.getByTestId('readiness').contains(button),
      )!
    await userEvent.click(emptyAction)
    expect(await screen.findByRole('dialog', { name: t('exports.create') })).toBeInTheDocument()
  })

  it('the Hub publish, archive and promotion dialogs close with cancel and close; no request is sent', async () => {
    signInAsMaintainer()
    const { calls } = mount({
      version: makeVersion({ status: 'validated' }),
      evaluations: [GOLD_EVALUATION],
      extra: { '/v1/exports/publish-readiness/ver-1': { can_publish: true, blockers: [] } },
    })
    const header = await pageHeader()
    await userEvent.click(within(header).getByRole('button', { name: t('exports.publish.title') }))
    await closeDialog(t('exports.publish.title'))

    await userEvent.click(within(header).getByRole('button', { name: t('models.archive.action') }))
    const archiveTitle = t('models.archive.title', { name: 'log-siniflandirici v2' })
    await closeDialog(archiveTitle)
    await userEvent.click(within(header).getByRole('button', { name: t('models.archive.action') }))
    await closeDialog(archiveTitle, 'close')

    await userEvent.click(within(header).getByRole('button', { name: t('models.promote') }))
    await closeDialog(t('models.promoteGate'))
    await userEvent.click(within(header).getByRole('button', { name: t('models.promote') }))
    await closeDialog(t('models.promoteGate'), 'close')

    expect(calls.some((c) => c.method === 'POST')).toBe(false)
  })

  it('a missing evaluation in the promotion gate: an authorized user opens the dialog, a viewer goes to the tab', async () => {
    const gate = makeGate({
      dossier: {
        complete: false,
        missing_items: ['2c'],
        gaps: ['evaluation.evidence_complete'],
      },
    })
    mount({ gate, route: `/app/models/versions/${VERSION_ID}?action=promote` })
    let dialog = await screen.findByRole('dialog', { name: t('models.promoteGate') })
    await userEvent.click(
      within(within(dialog).getByTestId('dossier-gaps')).getByRole('button', {
        name: t('models.gateGaps.open.evaluate'),
      }),
    )
    expect(await screen.findByRole('dialog', { name: t('evaluations.run') })).toBeInTheDocument()
    expect(screen.queryByRole('dialog', { name: t('models.promoteGate') })).toBeNull()
    cleanup()

    viewer()
    mount({ gate, route: `/app/models/versions/${VERSION_ID}?action=promote` })
    dialog = await screen.findByRole('dialog', { name: t('models.promoteGate') })
    await userEvent.click(
      within(within(dialog).getByTestId('dossier-gaps')).getByRole('button', {
        name: t('models.gateGaps.open.evaluate'),
      }),
    )
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
    expect(screen.getByRole('tab', { name: `${t('evaluations.title')} (0)` })).toHaveAttribute(
      'aria-selected',
      'true',
    )
  })

  it("if the gate does not report a gold suite the project's gold suite is used", async () => {
    // Even if the promote gate does not return the gold set ID, "evaluated with gold" is known.
    mount({ gate: makeGate({ gold_suite_id: null }), evaluations: [GOLD_EVALUATION] })
    const readiness = await screen.findByTestId('readiness')
    expect(
      await within(readiness).findByText(t('flows.readiness.goldEvaluated')),
    ).toBeInTheDocument()
    // On an evaluated draft the primary action is validation.
    const header = await pageHeader()
    expect(
      within(header).getByRole('button', { name: t('flows.version.validate') }).className,
    ).toContain('bg-signal')
  })

  it('if the version fails to load, retry requests the same version again', async () => {
    let fail = true
    const { calls } = mount({
      extra: {
        [`/v1/model-versions/${VERSION_ID}`]: () =>
          fail
            ? apiError(503, 'registry_unavailable', 'Kayit servisi yanit vermiyor.')
            : makeVersion(),
      },
    })
    const retry = await screen.findByRole('button', { name: t('app.retry') })
    fail = false
    await userEvent.click(retry)
    expect(
      await screen.findByRole('heading', { level: 1, name: /log-siniflandirici v2/ }),
    ).toBeInTheDocument()
    expect(
      calls.filter((c) => c.path === `/v1/model-versions/${VERSION_ID}`).length,
    ).toBeGreaterThanOrEqual(2)
  })

  it('page actions in the command palette open the dialogs and the compliance dossier', async () => {
    signInAsMaintainer()
    mount({
      version: makeVersion({ status: 'validated' }),
      evaluations: [GOLD_EVALUATION],
      extra: { '/v1/exports/publish-readiness/ver-1': { can_publish: true, blockers: [] } },
    })
    await pageHeader()
    const runCommand = async (label: string) => {
      await userEvent.keyboard('{Meta>}k{/Meta}')
      await screen.findByRole('combobox')
      await userEvent.click(
        await screen.findByRole('option', { name: new RegExp(`^${escapeRe(label)}`) }),
      )
    }
    await runCommand(t('evaluations.run'))
    await closeDialog(t('evaluations.run'))
    await runCommand(t('palette.runPromoteGate'))
    await closeDialog(t('models.promoteGate'))
    await runCommand(t('exports.create'))
    await closeDialog(t('exports.create'))
    await runCommand(t('exports.publish.title'))
    await closeDialog(t('exports.publish.title'))
    await runCommand(t('dossier.tab'))
    expect(screen.getByRole('tab', { name: t('dossier.tab') })).toHaveAttribute(
      'aria-selected',
      'true',
    )
  })
})

function escapeRe(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
}
