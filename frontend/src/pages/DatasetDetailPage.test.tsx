import { QueryClientProvider } from '@tanstack/react-query'
import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter, Route, Routes } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import DatasetDetailPage from './DatasetDetailPage'
import {
  apiError,
  signInAsMaintainer,
  signInAsResearcher,
  stubApi as stubRoutes,
  type RecordedCall,
} from '@/components/domain/lifecycle.testing'
import { useToastStore } from '@/components/ui/feedback'
import i18n from '@/i18n'
import { formatBytes } from '@/lib/format'
import { useAuthStore } from '@/store/auth'
import { findRawKeys } from '@/test/rawKeys'
import { createTestQueryClient } from '@/test/utils'

const DATASET_ID = '22222222-2222-2222-2222-222222222222'
const LONG_DESCRIPTION =
  'Web sunucu ve SSH loglarindan uretilmis, saldiri turune gore etiketlenmis ornek veri seti. '.repeat(
    4,
  )

function respond(url: string): unknown {
  if (url.endsWith(`/v1/datasets/${DATASET_ID}`)) {
    return {
      id: DATASET_ID,
      project_id: 'p1',
      name: 'Log siniflandirma',
      description: LONG_DESCRIPTION,
      modality: 'text',
      task_type: 'text-classification',
      dataset_format: 'text-classification',
      license: null,
      tags: [],
      classification: 'internal',
      retention_note: null,
      deidentified: null,
      created_at: '2026-01-01T00:00:00Z',
      updated_at: '2026-01-01T00:00:00Z',
      latest_version: null,
      version_count: 0,
    }
  }
  if (url.endsWith('/versions')) return []
  return {}
}

describe('Dataset detail', () => {
  beforeEach(() => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        const url = (typeof input === 'string' ? input : input.toString()).split('?')[0]!
        return new Response(JSON.stringify(respond(url)), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        })
      }),
    )
    useAuthStore.setState({
      user: {
        id: 'u1',
        email: 'a@b.c',
        display_name: 'A',
        is_active: true,
        last_login_at: null,
        roles: ['researcher'],
      } as never,
      isReady: true,
    })
  })
  afterEach(() => vi.unstubAllGlobals())

  it('"Train with this data" opens the new training form with this dataset; a long description is shortened', async () => {
    render(
      <QueryClientProvider client={createTestQueryClient()}>
        <MemoryRouter initialEntries={[`/app/datasets/${DATASET_ID}`]}>
          <Routes>
            <Route path="/app/datasets/:datasetId" element={<DatasetDetailPage />} />
          </Routes>
        </MemoryRouter>
      </QueryClientProvider>,
    )

    const link = await screen.findByRole('link', { name: /Train with this data/ })
    expect(link).toHaveAttribute('href', `/app/runs/new?dataset=${DATASET_ID}`)

    const toggle = screen.getByRole('button', { name: 'Show more' })
    expect(toggle).toHaveAttribute('aria-expanded', 'false')
    await userEvent.click(toggle)
    expect(screen.getByRole('button', { name: 'Show less' })).toHaveAttribute(
      'aria-expanded',
      'true',
    )
  })
})

/* ------------------------- Dataset actions (dataOps) ------------------------- */

const V1 = '33333333-3333-3333-3333-333333333331'
const V2 = '33333333-3333-3333-3333-333333333332'

type Call = { method: string; url: string; body: unknown }

function version(id: string, no: number, status: string) {
  return {
    id,
    dataset_id: DATASET_ID,
    version_no: no,
    status,
    content_hash: null,
    split_hash: null,
    row_count: 10,
    size_bytes: 2048,
    is_immutable: status === 'ready',
    notes: null,
    derived_from_version_id: null,
    created_at: '2026-01-01T00:00:00Z',
  }
}

function stubApi(options: { archived?: boolean } = {}): Call[] {
  const calls: Call[] = []
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = (typeof input === 'string' ? input : input.toString()).split('?')[0]!
      const method = init?.method ?? 'GET'
      const body = typeof init?.body === 'string' ? JSON.parse(init.body) : undefined
      calls.push({ method, url, body })
      let payload: unknown = {}
      if (method === 'GET' && url.endsWith(`/v1/datasets/${DATASET_ID}`)) {
        payload = {
          ...(respond(url) as object),
          description: null,
          archived_at: options.archived ? '2026-02-01T10:00:00Z' : null,
        }
      } else if (method === 'GET' && url.endsWith('/versions')) {
        payload = [version(V2, 2, 'ready'), version(V1, 1, 'ready')]
      } else if (method === 'GET' && url.includes('/v1/dataset-versions/')) {
        const id = url.split('/').pop()!
        payload = {
          ...version(id, id === V2 ? 2 : 3, id === V2 ? 'ready' : 'uploading'),
          stats_json: {},
          split_config_json: {},
          validation_errors_json: [],
          lineage_json: {},
          files: [],
        }
      } else if (method === 'GET' && url.endsWith('/card')) {
        payload = { generated_markdown: '# Otomatik kart', edited_markdown: null }
      } else if (method === 'POST' && url.endsWith(`/datasets/${DATASET_ID}/versions`)) {
        payload = version('33333333-3333-3333-3333-333333333333', 3, 'uploading')
      } else if (method === 'POST' && url.endsWith('/delete')) {
        payload = { message: 'ok', objects_removed: 2, freed_bytes: 4096, versions_removed: 1 }
      }
      return new Response(JSON.stringify(payload), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      })
    }),
  )
  return calls
}

function login(roles: string[]) {
  useAuthStore.setState({
    user: {
      id: 'u1',
      email: 'a@b.c',
      display_name: 'A',
      is_active: true,
      last_login_at: null,
      roles,
    } as never,
    isReady: true,
  })
}

function renderPage() {
  return render(
    <QueryClientProvider client={createTestQueryClient()}>
      <MemoryRouter initialEntries={[`/app/datasets/${DATASET_ID}`]}>
        <Routes>
          <Route path="/app/datasets/:datasetId" element={<DatasetDetailPage />} />
          <Route path="/app/datasets" element={<p>dataset listesi</p>} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

describe('Dataset actions', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('an admin permanently deletes the dataset with name confirmation and goes back to the list', async () => {
    const calls = stubApi()
    login(['admin'])
    renderPage()

    await userEvent.click(await screen.findByRole('button', { name: /Delete permanently/ }))
    const dialog = await screen.findByRole('dialog', { name: 'Delete dataset permanently' })
    const confirm = within(dialog).getByRole('button', { name: 'Confirm' })
    expect(confirm).toBeDisabled()
    await userEvent.type(within(dialog).getByRole('textbox'), 'Log siniflandirma')
    await userEvent.click(confirm)

    expect(await screen.findByText('dataset listesi')).toBeInTheDocument()
    const deletion = calls.find((call) => call.url.endsWith(`/v1/datasets/${DATASET_ID}/delete`))
    expect(deletion?.body).toMatchObject({ confirm_name: 'Log siniflandirma' })
  })

  it('a researcher cannot delete a ready version; an admin deletes it by typing "<name> vN"', async () => {
    stubApi()
    login(['researcher'])
    const { unmount } = renderPage()
    await userEvent.click(await screen.findByRole('tab', { name: 'Versions' }))
    const locked = await screen.findByRole('button', { name: 'Delete version v1' })
    expect(locked).toBeDisabled()
    expect(locked).toHaveAttribute(
      'title',
      'Only a role with data delete permission (Maintainer, Owner, Administrator) can delete a validated version.',
    )
    // The management panel (archive/delete) is not shown to a researcher.
    expect(screen.queryByRole('button', { name: /Delete permanently/ })).not.toBeInTheDocument()
    unmount()
    vi.unstubAllGlobals()

    const calls = stubApi()
    login(['admin'])
    renderPage()
    await userEvent.click(await screen.findByRole('tab', { name: 'Versions' }))
    await userEvent.click(await screen.findByRole('button', { name: 'Delete version v1' }))
    const dialog = await screen.findByRole('dialog', { name: 'Delete v1' })
    expect(within(dialog).getByText('Log siniflandirma v1')).toBeInTheDocument()
    await userEvent.type(within(dialog).getByRole('textbox'), 'Log siniflandirma v1')
    await userEvent.click(within(dialog).getByRole('button', { name: 'Confirm' }))
    await vi.waitFor(() =>
      expect(calls.some((call) => call.url.endsWith(`/v1/dataset-versions/${V1}/delete`))).toBe(
        true,
      ),
    )
  })

  it('a new version is opened and the file upload panel is shown', async () => {
    const calls = stubApi()
    login(['researcher'])
    renderPage()

    await userEvent.click(await screen.findByRole('button', { name: 'New version' }))
    const dialog = await screen.findByRole('dialog', { name: 'New dataset version' })
    await userEvent.type(within(dialog).getByRole('textbox'), 'etiketler duzeltildi')
    await userEvent.click(within(dialog).getByRole('button', { name: 'New version' }))

    expect(await screen.findByText('Upload files to v3')).toBeInTheDocument()
    const created = calls.find(
      (call) => call.method === 'POST' && call.url.endsWith(`/datasets/${DATASET_ID}/versions`),
    )
    expect(created?.body).toMatchObject({ notes: 'etiketler duzeltildi' })
  })

  it('the card is edited by hand and saved', async () => {
    const calls = stubApi()
    login(['researcher'])
    renderPage()

    await userEvent.click(await screen.findByRole('tab', { name: 'Dataset card' }))
    await userEvent.click(await screen.findByRole('button', { name: 'Edit card' }))
    const editor = screen.getByRole('textbox')
    expect(editor).toHaveValue('# Otomatik kart')
    await userEvent.type(editor, '\nEk not')
    await userEvent.click(screen.getByRole('button', { name: 'Save card' }))
    await vi.waitFor(() => {
      const saved = calls.find((call) => call.method === 'PUT' && call.url.endsWith('/card'))
      expect(saved?.body).toMatchObject({ edited_markdown: '# Otomatik kart\nEk not' })
    })
  })

  it('an archived dataset is shown read-only', async () => {
    stubApi({ archived: true })
    login(['admin'])
    renderPage()

    expect(await screen.findByText(/was archived on/)).toBeInTheDocument()
    // Permanent deletion is also possible after archiving (the way to free the name).
    // The management panel is drawn AFTER the title text: under CI load, a synchronous
    // `getByRole` could not find the panel yet (2026-10-03).
    expect(await screen.findByRole('button', { name: /Delete permanently/ })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'New version' })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Archive' })).not.toBeInTheDocument()
  })
})

/* ------------- Files, validation, statistics and management actions (stubApi) ------------- */

const tr = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)
const lastToast = () => useToastStore.getState().toasts.at(-1)
const posts = (calls: RecordedCall[], path: string) =>
  calls.filter((call) => call.method === 'POST' && call.path === path)
const gets = (calls: RecordedCall[], path: string) =>
  calls.filter((call) => call.method === 'GET' && call.path === path)

const DATASET_RECORD = {
  ...(respond(`/v1/datasets/${DATASET_ID}`) as object),
  description: null,
  archived_at: null,
}
const TRAIN_FILE = {
  id: 'file-train',
  filename: 'train.jsonl',
  role: 'train',
  size_bytes: 2048,
  sha256: 'abcdef0123456789abcdef',
  row_count: 8,
  content_type: 'application/jsonl',
  created_at: '2026-01-01T00:00:00Z',
}
const MANIFEST_FILE = {
  ...TRAIN_FILE,
  id: 'file-manifest',
  filename: 'manifest.jsonl',
  role: 'manifest',
  sha256: '9999999999999999',
}

function detail(id: string, no: number, status: string, extra: Record<string, unknown> = {}) {
  return {
    ...version(id, no, status),
    stats_json: {},
    split_config_json: {},
    validation_errors_json: [],
    lineage_json: {},
    files: [],
    ...extra,
  }
}

/** v2 is not ready (files can be uploaded), v1 is ready; `extra` overrides routes. */
function datasetRoutes(extra: Record<string, unknown> = {}) {
  // An earlier test's `unstubAllGlobals` call also removes the ResizeObserver
  // mock from setup; the charts (ResponsiveContainer) need it.
  vi.stubGlobal(
    'ResizeObserver',
    class {
      observe(): void {}
      unobserve(): void {}
      disconnect(): void {}
    },
  )
  return stubRoutes({
    [`GET /v1/datasets/${DATASET_ID}`]: DATASET_RECORD,
    [`GET /v1/datasets/${DATASET_ID}/versions`]: [
      version(V2, 2, 'uploading'),
      version(V1, 1, 'ready'),
    ],
    [`GET /v1/dataset-versions/${V2}`]: detail(V2, 2, 'uploading', {
      files: [TRAIN_FILE, MANIFEST_FILE],
    }),
    [`GET /v1/dataset-versions/${V1}`]: detail(V1, 1, 'ready'),
    [`GET /v1/datasets/${DATASET_ID}/card`]: { generated_markdown: '', edited_markdown: null },
    ...extra,
  })
}

async function choose(label: string, option: string) {
  await userEvent.click(screen.getByRole('button', { name: label }))
  await userEvent.click(await screen.findByRole('option', { name: option }))
}

const refuse =
  (message: string, status = 409) =>
  () =>
    apiError(status, 'conflict', message)

describe('Dataset file and validation actions', () => {
  beforeEach(() => {
    useToastStore.setState({ toasts: [] })
    signInAsMaintainer()
  })
  afterEach(() => {
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
  })

  it('a file is uploaded with the chosen role, validation starts, the file is downloaded and deleted', async () => {
    const { calls } = datasetRoutes({
      [`POST /v1/dataset-versions/${V2}/files`]: { ...TRAIN_FILE, id: 'file-val' },
      [`POST /v1/dataset-versions/${V2}/validate`]: {},
      [`GET /v1/dataset-versions/${V2}/files/file-train/download-url`]: {
        url: 'https://minio.lab/train.jsonl?sig=1',
        expires_in: 300,
      },
      [`POST /v1/dataset-versions/${V2}/files/file-train/delete`]: { message: 'ok' },
    })
    const open = vi.spyOn(window, 'open').mockImplementation(() => null)
    renderPage()

    await userEvent.click(await screen.findByRole('tab', { name: tr('datasets.files') }))
    expect(await screen.findByText(tr('dataOps.uploadTitle', { no: 2 }))).toBeInTheDocument()
    expect(screen.getByText('train.jsonl')).toBeInTheDocument()
    expect(screen.getByText('abcdef012345')).toBeInTheDocument()
    // The manifest belongs to the platform: it has no delete button.
    expect(
      screen.queryByRole('button', { name: `${tr('dataOps.deleteFile')} manifest.jsonl` }),
    ).not.toBeInTheDocument()

    // "Dosya yukle" opens the hidden file picker.
    const input = screen.getByLabelText(tr('dataOps.chooseFile')) as HTMLInputElement
    const pickerClick = vi.spyOn(input, 'click')
    await userEvent.click(screen.getByRole('button', { name: tr('datasets.upload') }))
    expect(pickerClick).toHaveBeenCalled()

    await choose(tr('dataOps.role'), tr('dataOps.roles.validation'))
    const versionReads = gets(calls, `/v1/dataset-versions/${V2}`).length
    await userEvent.upload(input, new File(['{"text":"a","label":"b"}\n'], 'val.jsonl'))
    await waitFor(() => expect(posts(calls, `/v1/dataset-versions/${V2}/files`)).toHaveLength(1))
    const form = posts(calls, `/v1/dataset-versions/${V2}/files`)[0]!.body as FormData
    expect(form.get('role')).toBe('validation')
    expect((form.get('file') as File).name).toBe('val.jsonl')
    await waitFor(() =>
      expect(lastToast()?.title).toBe(tr('dataOps.uploadedFile', { name: 'val.jsonl' })),
    )
    await waitFor(() =>
      expect(gets(calls, `/v1/dataset-versions/${V2}`).length).toBeGreaterThan(versionReads),
    )
    expect(input.value).toBe('')

    await userEvent.click(screen.getByRole('button', { name: tr('datasets.validate') }))
    await waitFor(() => expect(lastToast()?.title).toBe(tr('datasets.validationStarted')))
    expect(posts(calls, `/v1/dataset-versions/${V2}/validate`)[0]?.body).toEqual({})

    await userEvent.click(screen.getByRole('button', { name: `${tr('app.download')} train.jsonl` }))
    await waitFor(() =>
      expect(open).toHaveBeenCalledWith(
        'https://minio.lab/train.jsonl?sig=1',
        '_blank',
        'noopener',
      ),
    )
    expect(lastToast()).toMatchObject({
      tone: 'info',
      title: tr('datasets.downloadUrl'),
      description: tr('datasets.urlExpires', { seconds: 300 }),
    })

    // The delete dialog is cancelled, then the dataset is deleted by typing the name.
    const deleteButton = screen.getByRole('button', {
      name: `${tr('dataOps.deleteFile')} train.jsonl`,
    })
    await userEvent.click(deleteButton)
    let dialog = await screen.findByRole('dialog', {
      name: tr('dataOps.deleteFileTitle', { name: 'train.jsonl' }),
    })
    await userEvent.click(within(dialog).getByRole('button', { name: tr('app.cancel') }))
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
    await userEvent.click(deleteButton)
    dialog = await screen.findByRole('dialog')
    await userEvent.type(within(dialog).getByRole('textbox'), 'train.jsonl')
    await userEvent.click(within(dialog).getByRole('button', { name: tr('app.confirm') }))
    await waitFor(() => expect(lastToast()?.title).toBe(tr('dataOps.fileDeleted')))
    expect(posts(calls, `/v1/dataset-versions/${V2}/files/file-train/delete`)[0]?.body).toEqual({
      confirm_name: 'train.jsonl',
      reason: null,
    })
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
  })

  it("upload, validation, download and file delete rejections are reported with the server's reason", async () => {
    const { calls } = datasetRoutes({
      [`POST /v1/dataset-versions/${V2}/files`]: refuse('Versiyon kilitli'),
      [`POST /v1/dataset-versions/${V2}/validate`]: refuse('Dogrulama zaten suruyor'),
      [`GET /v1/dataset-versions/${V2}/files/file-train/download-url`]: refuse('Nesne bulunamadi'),
      [`POST /v1/dataset-versions/${V2}/files/file-train/delete`]: refuse('Dosya kullaniliyor'),
    })
    const open = vi.spyOn(window, 'open').mockImplementation(() => null)
    renderPage()

    await userEvent.click(await screen.findByRole('tab', { name: tr('datasets.files') }))
    const input = (await screen.findByLabelText(tr('dataOps.chooseFile'))) as HTMLInputElement
    await userEvent.upload(input, new File(['{}\n'], 'bozuk.jsonl'))
    await waitFor(() =>
      expect(lastToast()).toMatchObject({ tone: 'danger', title: 'Versiyon kilitli' }),
    )
    // The picker is cleared so the same file can be selected again.
    expect(input.value).toBe('')

    await userEvent.click(screen.getByRole('button', { name: tr('datasets.validate') }))
    await waitFor(() =>
      expect(lastToast()).toMatchObject({ tone: 'danger', title: 'Dogrulama zaten suruyor' }),
    )

    // If the signed URL cannot be fetched, the reason is shown (rejection used to be swallowed).
    await userEvent.click(screen.getByRole('button', { name: `${tr('app.download')} train.jsonl` }))
    await waitFor(() =>
      expect(lastToast()).toMatchObject({ tone: 'danger', title: 'Nesne bulunamadi' }),
    )
    expect(open).not.toHaveBeenCalled()

    await userEvent.click(
      screen.getByRole('button', { name: `${tr('dataOps.deleteFile')} train.jsonl` }),
    )
    const dialog = await screen.findByRole('dialog')
    await userEvent.type(within(dialog).getByRole('textbox'), 'train.jsonl')
    await userEvent.click(within(dialog).getByRole('button', { name: tr('app.confirm') }))
    await waitFor(() =>
      expect(lastToast()).toMatchObject({ tone: 'danger', title: 'Dosya kullaniliyor' }),
    )
    // On a rejected deletion the dialog and the typed name are kept.
    expect(screen.getByRole('dialog')).toBeInTheDocument()
    expect(within(dialog).getByRole('textbox')).toHaveValue('train.jsonl')
    expect(posts(calls, `/v1/dataset-versions/${V2}/files/file-train/delete`)).toHaveLength(1)
  })

  it("an invalid version's errors are listed; revalidation rejection and success are reported", async () => {
    let revalidations = 0
    const { calls } = datasetRoutes({
      [`GET /v1/dataset-versions/${V2}`]: detail(V2, 2, 'invalid', {
        files: [TRAIN_FILE],
        validation_errors_json: [
          { file: 'train.jsonl', line: 3, code: 'missing_field', message: 'text alani yok' },
          { line: 5, code: 'bad_json', message: 'JSON cozulemedi' },
        ],
      }),
      [`POST /v1/dataset-versions/${V2}/revalidate`]: () =>
        ++revalidations === 1 ? apiError(409, 'conflict', 'Dogrulama kuyrukta') : {},
    })
    renderPage()

    expect(await screen.findByText(tr('datasets.validationErrors'))).toBeInTheDocument()
    expect(screen.getByText('text alani yok')).toBeInTheDocument()
    expect(screen.getByText('missing_field')).toBeInTheDocument()
    expect(screen.getByText('JSON cozulemedi')).toBeInTheDocument()
    // An error row with an unknown file is not left empty.
    const row = screen.getByText('JSON cozulemedi').closest('tr')!
    expect(within(row).getByText('—')).toBeInTheDocument()
    expect(within(row).getByText('5')).toBeInTheDocument()

    const revalidate = screen.getByRole('button', { name: tr('datasets.revalidate') })
    await userEvent.click(revalidate)
    await waitFor(() =>
      expect(lastToast()).toMatchObject({ tone: 'danger', title: 'Dogrulama kuyrukta' }),
    )
    const reads = gets(calls, `/v1/dataset-versions/${V2}`).length
    await userEvent.click(revalidate)
    await waitFor(() =>
      expect(lastToast()).toMatchObject({ tone: 'info', title: tr('datasets.validationStarted') }),
    )
    await waitFor(() =>
      expect(gets(calls, `/v1/dataset-versions/${V2}`).length).toBeGreaterThan(reads),
    )
    expect(posts(calls, `/v1/dataset-versions/${V2}/revalidate`)).toHaveLength(2)
  })

  it('the statistics tab shows leakage pairs, label distribution and warnings', async () => {
    datasetRoutes({
      [`GET /v1/datasets/${DATASET_ID}/versions`]: [version(V1, 1, 'ready')],
      [`GET /v1/dataset-versions/${V1}`]: detail(V1, 1, 'ready', {
        stats_json: {
          aggregate: {
            label_distribution: { saldiri: 6, normal: 4 },
            char_length: { p50: 40, p95: 120, histogram: [{ bucket: '0-50', count: 6 }] },
          },
          leakage: {
            pair_count: 1,
            threshold: 0.9,
            method: 'minhash',
            leaked_eval_ratio: 0.1,
            pairs: [
              {
                train_index: 1,
                eval_index: 2,
                eval_split: 'test',
                similarity: 0.97,
                preview: 'ssh deneme',
              },
            ],
          },
          warnings: [{ code: 'class_imbalance', message: 'Siniflar dengesiz' }],
        },
      }),
    })
    renderPage()

    expect(await screen.findByText(tr('datasets.leakageFound', { count: 1 }))).toBeInTheDocument()
    expect(screen.getByText(/\[test\].*ssh deneme/)).toBeInTheDocument()

    await userEvent.click(screen.getByRole('tab', { name: tr('datasets.stats') }))
    expect(await screen.findByText(tr('datasets.labelDistribution'))).toBeInTheDocument()
    expect(screen.getByText('p50 40 · p95 120')).toBeInTheDocument()
    expect(screen.getByText('class_imbalance')).toBeInTheDocument()
    expect(screen.getByText('Siniflar dengesiz')).toBeInTheDocument()
    expect(findRawKeys()).toEqual([])
  })

  it('a version is chosen; a delete rejection stays in the dialog, it can be cancelled, the active version is deleted', async () => {
    let deletions = 0
    const { calls } = datasetRoutes({
      [`GET /v1/datasets/${DATASET_ID}/versions`]: [
        version(V2, 2, 'ready'),
        version(V1, 1, 'ready'),
      ],
      [`GET /v1/dataset-versions/${V2}`]: detail(V2, 2, 'ready'),
      [`POST /v1/dataset-versions/${V1}/delete`]: () =>
        ++deletions === 1
          ? apiError(409, 'conflict', 'Versiyon bir egitimde kullaniliyor')
          : { message: 'ok', freed_bytes: 4096 },
    })
    renderPage()

    await userEvent.click(await screen.findByRole('tab', { name: tr('datasets.versions') }))
    await userEvent.click(await screen.findByRole('button', { name: 'v1' }))
    await waitFor(() => expect(gets(calls, `/v1/dataset-versions/${V1}`)).not.toHaveLength(0))
    expect(screen.getByRole('button', { name: 'v1' })).toHaveClass('text-signal')

    const remove = screen.getByRole('button', { name: `${tr('dataOps.deleteVersion')} v1` })
    await userEvent.click(remove)
    let dialog = await screen.findByRole('dialog', {
      name: tr('dataOps.deleteVersionTitle', { no: 1 }),
    })
    await userEvent.click(within(dialog).getByRole('button', { name: tr('app.cancel') }))
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()

    await userEvent.click(remove)
    dialog = await screen.findByRole('dialog')
    await userEvent.type(within(dialog).getByRole('textbox'), 'Log siniflandirma v1')
    const confirm = within(dialog).getByRole('button', { name: tr('app.confirm') })
    await userEvent.click(confirm)
    await waitFor(() =>
      expect(lastToast()).toMatchObject({
        tone: 'danger',
        title: 'Versiyon bir egitimde kullaniliyor',
      }),
    )
    expect(screen.getByRole('dialog')).toBeInTheDocument()

    await userEvent.click(confirm)
    await waitFor(() =>
      expect(lastToast()?.title).toBe(tr('dataOps.versionDeleted', { size: formatBytes(4096) })),
    )
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
    expect(posts(calls, `/v1/dataset-versions/${V1}/delete`).at(-1)?.body).toEqual({
      confirm_name: 'Log siniflandirma v1',
      reason: null,
    })
    // The deleted version was active: the selection returns to the newest version.
    expect(screen.getByRole('button', { name: 'v2' })).toHaveClass('text-signal')
  })

  it('the privacy class is saved; a rejection is reported; archiving is cancelled and then archived', async () => {
    let patches = 0
    let archives = 0
    const { calls } = datasetRoutes({
      [`PATCH /v1/datasets/${DATASET_ID}`]: () =>
        ++patches === 1
          ? apiError(403, 'forbidden', 'Sinif degistirme yetkisi yok')
          : DATASET_RECORD,
      [`POST /v1/datasets/${DATASET_ID}/archive`]: () =>
        ++archives === 1 ? apiError(409, 'conflict', 'Calisan egitim var') : { message: 'ok' },
    })
    renderPage()

    const save = await screen.findByRole('button', { name: tr('dataOps.classificationSave') })
    // Save is disabled while there are no changes.
    expect(save).toBeDisabled()
    await choose(tr('datasets.classification'), tr('datasets.classifications.confidential'))
    expect(save).toBeEnabled()
    await userEvent.click(save)
    await waitFor(() =>
      expect(lastToast()).toMatchObject({ tone: 'danger', title: 'Sinif degistirme yetkisi yok' }),
    )
    await userEvent.click(save)
    await waitFor(() => expect(lastToast()?.title).toBe(tr('dataOps.classificationSaved')))
    expect(calls.filter((call) => call.method === 'PATCH').map((call) => call.body)).toEqual([
      { classification: 'confidential' },
      { classification: 'confidential' },
    ])

    await userEvent.click(screen.getByRole('button', { name: tr('dataOps.archive') }))
    let dialog = await screen.findByRole('dialog', { name: tr('dataOps.archiveTitle') })
    await userEvent.click(within(dialog).getByRole('button', { name: tr('app.cancel') }))
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()

    await userEvent.click(screen.getByRole('button', { name: tr('dataOps.archive') }))
    dialog = await screen.findByRole('dialog', { name: tr('dataOps.archiveTitle') })
    await userEvent.type(within(dialog).getByRole('textbox'), 'Log siniflandirma')
    const confirm = within(dialog).getByRole('button', { name: tr('app.confirm') })
    await userEvent.click(confirm)
    await waitFor(() =>
      expect(lastToast()).toMatchObject({ tone: 'danger', title: 'Calisan egitim var' }),
    )
    expect(screen.getByRole('dialog')).toBeInTheDocument()
    await userEvent.click(confirm)
    await waitFor(() => expect(lastToast()?.title).toBe(tr('dataOps.archived')))
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
    expect(posts(calls, `/v1/datasets/${DATASET_ID}/archive`).at(-1)?.body).toEqual({
      confirm_name: 'Log siniflandirma',
      reason: null,
    })
  })

  it('the new version dialog is cancelled; a rejection is reported and the typed note is kept', async () => {
    const { calls } = datasetRoutes({
      [`POST /v1/datasets/${DATASET_ID}/versions`]: refuse('Bekleyen versiyon var'),
    })
    signInAsResearcher()
    renderPage()

    const opener = await screen.findByRole('button', { name: tr('datasets.newVersion') })
    await userEvent.click(opener)
    let dialog = await screen.findByRole('dialog', { name: tr('dataOps.newVersionTitle') })
    await userEvent.click(within(dialog).getByRole('button', { name: tr('app.cancel') }))
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()

    await userEvent.click(opener)
    dialog = await screen.findByRole('dialog', { name: tr('dataOps.newVersionTitle') })
    await userEvent.type(within(dialog).getByRole('textbox'), 'etiket duzeltmesi')
    await userEvent.click(within(dialog).getByRole('button', { name: tr('datasets.newVersion') }))
    await waitFor(() =>
      expect(lastToast()).toMatchObject({ tone: 'danger', title: 'Bekleyen versiyon var' }),
    )
    expect(within(dialog).getByRole('textbox')).toHaveValue('etiket duzeltmesi')
    expect(posts(calls, `/v1/datasets/${DATASET_ID}/versions`)[0]?.body).toEqual({
      notes: 'etiket duzeltmesi',
    })
  })

  it('if version details cannot be fetched the tabs do not silently stay empty; retry loads them', async () => {
    let reads = 0
    datasetRoutes({
      [`GET /v1/dataset-versions/${V2}`]: () =>
        ++reads === 1
          ? apiError(503, 'storage_unavailable', 'Veritabani yanit vermiyor')
          : detail(V2, 2, 'uploading', { files: [TRAIN_FILE] }),
    })
    renderPage()
    await userEvent.click(await screen.findByRole('button', { name: tr('app.retry') }))
    // The version number in the details panel.
    expect(await screen.findByText('v2')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: tr('app.retry') })).toBeNull()
    expect(reads).toBe(2)
  })

  it('if the dataset fails to load an error is shown and "retry" requests it again', async () => {
    let reads = 0
    datasetRoutes({
      [`GET /v1/datasets/${DATASET_ID}`]: () =>
        ++reads === 1 ? apiError(500, 'internal_error', 'patladi') : DATASET_RECORD,
    })
    renderPage()

    await userEvent.click(await screen.findByRole('button', { name: tr('app.retry') }))
    expect(await screen.findByRole('heading', { name: 'Log siniflandirma' })).toBeInTheDocument()
    expect(reads).toBe(2)
  })
})
