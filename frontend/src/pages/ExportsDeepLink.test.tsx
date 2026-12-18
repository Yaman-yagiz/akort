import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { Route, Routes, useLocation } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import ExportsPage from './ExportsPage'
import { useToastStore } from '@/components/ui/feedback'
import i18n from '@/i18n'
import { renderWithProviders } from '@/test/utils'
import {
  apiError,
  page,
  signInAsMaintainer,
  signInAsResearcher,
  stubApi,
} from '@/components/domain/lifecycle.testing'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

const LISTED = 'aaaaaaaa-1111-2222-3333-444444444444'
const OLDER = 'dddddddd-1111-2222-3333-444444444444'

function job(id: string) {
  return {
    id,
    project_id: 'p1',
    model_version_id: 'mv1',
    target: 'bundle-zip',
    status: 'completed',
    stage: null,
    progress_percent: 100,
    queued_at: null,
    started_at: null,
    finished_at: null,
    duration_seconds: 12,
    output_artifact_ids: [],
    tool_versions_json: {},
    base_model_license: 'apache-2.0',
    error_code: null,
    error_message: null,
    requires_gpu: false,
    created_at: '2026-01-01T00:00:00Z',
    model_name: 'qa-clf',
    version_no: 1,
    artifact_count: 1,
    total_size_bytes: 91_826_611,
  }
}

function detail(id: string) {
  return {
    ...job(id),
    config_json: {},
    // The server labels host paths as `<workspace>` (backend test).
    log_tail:
      '[export] Checkpoint downloaded: 12 files -> <workspace>/input/checkpoint\n' +
      '[export] Archive created: qa-clf-v1.zip (87.57 MiB)',
    artifacts: [
      {
        name: 'qa-clf-v1.zip',
        path: `exports/mv1/bundle-zip/${id}/qa-clf-v1.zip`,
        size_bytes: 91_826_611,
        sha256: null,
        created_at: null,
        artifact_id: null,
        artifact_type: 'bundle',
        bucket: 'exports',
      },
    ],
  }
}

function LocationProbe() {
  const location = useLocation()
  return <output data-testid="location">{`${location.pathname}${location.search}`}</output>
}

function mount(route: string) {
  const api = stubApi({
    '/v1/exports': page([job(LISTED)]),
    [`/v1/exports/${LISTED}`]: detail(LISTED),
    [`/v1/exports/${OLDER}`]: detail(OLDER),
  })
  renderWithProviders(
    <Routes>
      <Route
        path="/app/exports"
        element={
          <>
            <ExportsPage />
            <LocationProbe />
          </>
        }
      />
    </Routes>,
    { route },
  )
  return api
}

describe('Export detail: deep link', () => {
  beforeEach(() => signInAsResearcher())
  afterEach(() => vi.unstubAllGlobals())

  it('?export=<id> opens the detail; the size is in the same binary unit as the log', async () => {
    mount(`/app/exports?export=${LISTED}`)
    const section = await screen.findByTestId('export-detail')
    expect(await within(section).findByText('qa-clf-v1.zip')).toBeInTheDocument()
    expect(section).toHaveAccessibleName(new RegExp(t('exports.detailOf')))
    // The size on screen and in the log use the same definition: MiB.
    expect(within(section).getByText('87.57 MiB')).toBeInTheDocument()
    expect(section.textContent).toContain('(87.57 MiB)')
    expect(section.textContent).not.toMatch(/\/Users\//)
  })

  it('an (old) record not in the list also opens from the address', async () => {
    mount(`/app/exports?export=${OLDER}`)
    const section = await screen.findByTestId('export-detail')
    expect(await within(section).findByText('qa-clf-v1.zip')).toBeInTheDocument()
  })

  it('clicking a row updates the address; closing removes the parameter', async () => {
    mount('/app/exports')
    const link = await screen.findByRole('link', { name: 'qa-clf v1' })
    await userEvent.click(within(link.closest('tr')!).getAllByRole('cell')[1]!)
    await waitFor(() =>
      expect(screen.getByTestId('location')).toHaveTextContent(`/app/exports?export=${LISTED}`),
    )
    const section = await screen.findByTestId('export-detail')
    await userEvent.click(
      await within(section).findByRole('button', { name: t('exports.closeDetail') }),
    )
    await waitFor(() => expect(screen.queryByTestId('export-detail')).toBeNull())
    expect(screen.getByTestId('location')).toHaveTextContent(/^\/app\/exports$/)
  })

  it('the link is copied', async () => {
    const writeText = vi.fn(async () => undefined)
    Object.defineProperty(navigator, 'clipboard', { value: { writeText }, configurable: true })
    mount(`/app/exports?export=${LISTED}`)
    const section = await screen.findByTestId('export-detail')
    await userEvent.click(
      await within(section).findByRole('button', { name: t('exports.copyLink') }),
    )
    expect(writeText).toHaveBeenCalledWith(`${window.location.origin}/app/exports?export=${LISTED}`)
  })
})

describe('Export actions', () => {
  const RUNNING = 'bbbbbbbb-1111-2222-3333-444444444444'
  const MERGED = 'cccccccc-1111-2222-3333-444444444444'

  function mergedDetail() {
    return {
      ...detail(MERGED),
      target: 'merged-safetensors',
      model_name: 'soc-asistani',
      version_no: 3,
      tool_versions_json: { transformers: '5.17.0', peft: '0.18.1' },
      log_tail: null,
      artifacts: [
        {
          name: 'merged',
          path: `exports/mv1/merged-safetensors/${MERGED}/merged/model.safetensors`,
          size_bytes: 1_048_576,
          sha256: 'abcdef0123456789',
          created_at: null,
          artifact_id: null,
          artifact_type: 'merged-model',
          bucket: 'exports',
        },
      ],
    }
  }

  function routes(extra: Record<string, unknown> = {}) {
    return stubApi({
      '/v1/exports': page([
        { ...job(RUNNING), target: 'gguf', status: 'running', progress_percent: 40 },
        {
          ...job(MERGED),
          target: 'merged-safetensors',
          model_name: 'soc-asistani',
          version_no: 3,
          directory_artifacts: 1,
        },
      ]),
      [`/v1/exports/${MERGED}`]: mergedDetail(),
      [`POST /v1/exports/${RUNNING}/cancel`]: { message: 'ok' },
      '/v1/model-versions/mv1/download-url': {
        url: 'https://minio.local/exports/model.safetensors?sig=1',
        curl: "curl -o model.safetensors 'https://minio.local/exports/model.safetensors?sig=1'",
      },
      ...extra,
    })
  }

  function mountWithVersion(route: string) {
    renderWithProviders(
      <Routes>
        <Route
          path="/app/exports"
          element={
            <>
              <ExportsPage />
              <LocationProbe />
            </>
          }
        />
        <Route path="/app/models/versions/:id" element={<p>versiyon sayfasi</p>} />
      </Routes>,
      { route },
    )
  }

  beforeEach(() => {
    signInAsMaintainer()
    useToastStore.setState({ toasts: [] })
  })
  afterEach(() => {
    vi.unstubAllGlobals()
    Object.defineProperty(navigator, 'clipboard', { value: undefined, configurable: true })
  })

  it("a running job is cancelled from the row; the row's detail does not open", async () => {
    const { calls } = routes()
    mountWithVersion('/app/exports')
    const row = (await screen.findByRole('link', { name: 'qa-clf v1' })).closest('tr')!
    await userEvent.click(within(row).getByRole('button', { name: t('app.cancel') }))
    await waitFor(() =>
      expect(calls.some((call) => call.path === `/v1/exports/${RUNNING}/cancel`)).toBe(true),
    )
    expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
      tone: 'info',
      title: t('exports.cancelled'),
    })
    expect(screen.getByTestId('location')).toHaveTextContent(/^\/app\/exports$/)
    // After cancelling, the list is read again.
    await waitFor(() =>
      expect(calls.filter((call) => call.path === '/v1/exports').length).toBeGreaterThan(1),
    )
  })

  it('a folder output opens the detail; the file is downloaded, the usage command is copied', async () => {
    const writeText = vi.fn<(text: string) => Promise<void>>(async () => undefined)
    Object.defineProperty(navigator, 'clipboard', { value: { writeText }, configurable: true })
    const open = vi.spyOn(window, 'open').mockImplementation(() => null)
    const { calls } = routes()
    mountWithVersion('/app/exports')
    await userEvent.click(
      await screen.findByRole('button', { name: t('insights.exports.folderOutput') }),
    )
    await waitFor(() =>
      expect(screen.getByTestId('location')).toHaveTextContent(`?export=${MERGED}`),
    )
    const section = await screen.findByTestId('export-detail')
    // Tool versions as badges in the details.
    expect(within(section).getByText('transformers 5.17.0')).toBeInTheDocument()
    expect(within(section).getByText('peft 0.18.1')).toBeInTheDocument()

    await userEvent.click(within(section).getByRole('button', { name: t('app.download') }))
    await waitFor(() =>
      expect(open).toHaveBeenCalledWith(
        'https://minio.local/exports/model.safetensors?sig=1',
        '_blank',
        'noopener',
      ),
    )
    const download = calls.find((call) => call.path === '/v1/model-versions/mv1/download-url')
    expect(download?.query.get('path')).toBe(
      `exports/mv1/merged-safetensors/${MERGED}/merged/model.safetensors`,
    )
    expect(download?.query.get('bucket')).toBe('exports')
    expect(writeText).toHaveBeenCalledWith(
      "curl -o model.safetensors 'https://minio.local/exports/model.safetensors?sig=1'",
    )
    expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
      tone: 'ok',
      title: t('app.copied'),
      description: t('models.downloadCommand'),
    })

    // Usage commands come from the real folder name: the vLLM command is copied.
    await userEvent.click(
      within(section).getByRole('button', { name: `${t('insights.exports.copy')}: vLLM` }),
    )
    expect(writeText).toHaveBeenLastCalledWith('vllm serve ./merged')
    expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
      tone: 'ok',
      title: t('insights.exports.copied'),
    })
    open.mockRestore()
  })

  it('if copying fails there is a warning for the command and the link', async () => {
    Object.defineProperty(navigator, 'clipboard', { value: undefined, configurable: true })
    Object.defineProperty(document, 'execCommand', { value: () => false, configurable: true })
    routes()
    mountWithVersion(`/app/exports?export=${MERGED}`)
    const section = await screen.findByTestId('export-detail')
    await userEvent.click(
      await within(section).findByRole('button', {
        name: `${t('insights.exports.copy')}: Transformers`,
      }),
    )
    expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
      tone: 'warn',
      title: t('app.copyFailed'),
    })
    await userEvent.click(within(section).getByRole('button', { name: t('exports.copyLink') }))
    expect(useToastStore.getState().toasts).toHaveLength(2)
    expect(useToastStore.getState().toasts.at(-1)?.tone).toBe('warn')
  })

  it('the model link goes to the version page and does not select the row', async () => {
    routes()
    mountWithVersion('/app/exports')
    await userEvent.click(await screen.findByRole('link', { name: 'soc-asistani v3' }))
    expect(await screen.findByText('versiyon sayfasi')).toBeInTheDocument()
  })

  it('cancelling the delete confirmation sends no request; if rejected the reason is reported', async () => {
    const { calls } = routes({
      [`POST /v1/exports/${MERGED}/delete`]: apiError(
        409,
        'export_delete_refused',
        'Bu disa aktarim acik bir cikarim oturumunda kullaniliyor.',
      ),
    })
    mountWithVersion(`/app/exports?export=${MERGED}`)
    const section = await screen.findByTestId('export-detail')
    const remove = await within(section).findByRole('button', { name: t('dataOps.exportDelete') })
    await userEvent.click(remove)
    let dialog = await screen.findByRole('dialog', { name: t('dataOps.exportDelete') })
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.cancel') }))
    expect(screen.queryByRole('dialog')).toBeNull()

    await userEvent.click(remove)
    dialog = await screen.findByRole('dialog', { name: t('dataOps.exportDelete') })
    await userEvent.type(
      within(dialog).getAllByRole('textbox')[0]!,
      `merged-safetensors-${MERGED.slice(0, 8)}`,
    )
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.confirm') }))
    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        tone: 'danger',
        title: 'Bu disa aktarim acik bir cikarim oturumunda kullaniliyor.',
      }),
    )
    const deletion = calls.find((call) => call.path === `/v1/exports/${MERGED}/delete`)
    expect(deletion?.body).toEqual({
      confirm_name: `merged-safetensors-${MERGED.slice(0, 8)}`,
      reason: null,
    })
    // The details stay open: the record was not deleted.
    expect(screen.getByTestId('export-detail')).toBeInTheDocument()
  })

  it('retry is offered when the list and the detail fail to load', async () => {
    let failList = true
    let failDetail = true
    stubApi({
      '/v1/exports': () =>
        failList ? apiError(503, 'exports_unavailable', 'Liste okunamadi.') : page([job(LISTED)]),
      [`/v1/exports/${LISTED}`]: () =>
        failDetail ? apiError(503, 'export_unavailable', 'Ayrinti okunamadi.') : detail(LISTED),
    })
    renderWithProviders(
      <Routes>
        <Route path="/app/exports" element={<ExportsPage />} />
      </Routes>,
      { route: `/app/exports?export=${LISTED}` },
    )
    await screen.findByText('Liste okunamadi.')
    await screen.findByText('Ayrinti okunamadi.')
    const retries = screen.getAllByRole('button', { name: t('app.retry') })
    expect(retries).toHaveLength(2)
    failList = false
    failDetail = false
    for (const retry of retries) await userEvent.click(retry)
    expect(await screen.findByRole('link', { name: 'qa-clf v1' })).toBeInTheDocument()
    expect(
      await within(await screen.findByTestId('export-detail')).findByText('qa-clf-v1.zip'),
    ).toBeInTheDocument()
  })
})
