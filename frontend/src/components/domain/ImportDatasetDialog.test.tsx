import { fireEvent, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { Route, Routes, useLocation } from 'react-router-dom'
import { afterEach, describe, expect, it, vi } from 'vitest'
import i18n from '@/i18n'
import { apiError, stubApi, type RecordedCall } from '@/components/domain/lifecycle.testing'
import { renderWithProviders } from '@/test/utils'
import { ImportDatasetDialog } from './ImportDatasetDialog'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

function inspected(total: number | null) {
  return {
    source_type: 'kaggle',
    ref: 'batuhankalem/turkish-law-dataset-for-llm-finetuning',
    columns: ['soru', 'cevap', 'context'],
    rows: [{ soru: 'a', cevap: 'b', context: 'c' }],
    available: [],
    available_files: ['turkish_law_dataset.csv'],
    config: null,
    split: null,
    file: 'turkish_law_dataset.csv',
    suggested_mapping: { instruction: 'soru', output: 'cevap' } as Record<string, string>,
    required_fields: ['instruction', 'output'],
    optional_fields: ['input'],
    total_rows: total,
    max_rows: 200000,
  }
}

/** The "Tumunu al" switch: the dialog has other switches too (extra columns, duplicates). */
const allRowsSwitch = () => {
  const prefix = t('datasets.import.allRows', { rows: '#' }).split('#')[0]
  const unknown = t('datasets.import.allRowsUnknown', { max: '#' }).split('#')[0]
  const escape = (text: string) => text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
  return new RegExp(`^(${escape(prefix)}|${escape(unknown)})`)
}

async function inspect() {
  await userEvent.click(screen.getByRole('radio', { name: 'Kaggle' }))
  await userEvent.type(
    screen.getByPlaceholderText('heptapod/titanic'),
    'batuhankalem/turkish-law-dataset-for-llm-finetuning',
  )
  await userEvent.click(
    screen.getByRole('button', { name: new RegExp(t('datasets.import.inspect')) }),
  )
}

describe('Remote dataset import', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('by default ALL of the source is taken and the total row count is shown', async () => {
    // Real bug: the default silently cut at 5,000 rows; only 5,000 rows of a
    // 13,954-row dataset were trained.
    const { calls } = stubApi({
      'POST /v1/datasets/import/inspect': inspected(13954),
      'POST /v1/datasets/import': { id: 'ds-1' },
    })
    renderWithProviders(<ImportDatasetDialog open onClose={() => {}} projectId="p-1" />)
    await inspect()
    const allRows = await screen.findByRole('switch', {
      name: new RegExp(t('datasets.import.allRows', { rows: '13,954' }).replace(/[()]/g, '.')),
    })
    expect(allRows).toHaveAttribute('aria-checked', 'true')
    expect(screen.queryByRole('spinbutton', { name: t('datasets.import.limit') })).toBeNull()

    await userEvent.click(
      screen.getByRole('button', { name: new RegExp(t('datasets.import.start')) }),
    )
    await waitFor(() => expect(calls.some((c) => c.path === '/v1/datasets/import')).toBe(true))
    const body = calls.find((c) => c.path === '/v1/datasets/import')?.body as Record<
      string,
      unknown
    >
    expect(body.limit).toBe(13954)
    expect(body.mapping).toEqual({ instruction: 'soru', output: 'cevap' })
  })

  it('when turned off the row limit is entered by hand; a source larger than the cap gets a warning', async () => {
    const { calls } = stubApi({
      'POST /v1/datasets/import/inspect': inspected(350000),
      'POST /v1/datasets/import': { id: 'ds-1' },
    })
    renderWithProviders(<ImportDatasetDialog open onClose={() => {}} projectId="p-1" />)
    await inspect()
    const warning = await screen.findByRole('alert')
    expect(warning).toHaveTextContent('350,000')
    expect(warning).toHaveTextContent('200,000')

    await userEvent.click(screen.getByRole('switch', { name: allRowsSwitch() }))
    const limit = screen.getByRole('spinbutton', { name: t('datasets.import.limit') })
    fireEvent.change(limit, { target: { value: '1500' } })
    await userEvent.click(
      screen.getByRole('button', { name: new RegExp(t('datasets.import.start')) }),
    )
    await waitFor(() => expect(calls.some((c) => c.path === '/v1/datasets/import')).toBe(true))
    expect(
      (calls.find((c) => c.path === '/v1/datasets/import')?.body as { limit: number }).limit,
    ).toBe(1500)
  })

  it('if the total is unknown, all means at most the cap', async () => {
    const { calls } = stubApi({
      'POST /v1/datasets/import/inspect': inspected(null),
      'POST /v1/datasets/import': { id: 'ds-1' },
    })
    renderWithProviders(<ImportDatasetDialog open onClose={() => {}} projectId="p-1" />)
    await inspect()
    await screen.findByRole('switch', { name: allRowsSwitch() })
    await userEvent.click(
      screen.getByRole('button', { name: new RegExp(t('datasets.import.start')) }),
    )
    await waitFor(() => expect(calls.some((c) => c.path === '/v1/datasets/import')).toBe(true))
    expect(
      (calls.find((c) => c.path === '/v1/datasets/import')?.body as { limit: number }).limit,
    ).toBe(200000)
  })

  it('unmapped columns are kept as extra fields; duplicates are removed on request', async () => {
    // RAG: the questions are imported with `context` (the law text) and `kaynak`;
    // they are not used in training, they stay in the row for splitting and the query set.
    const { calls } = stubApi({
      'POST /v1/datasets/import/inspect': {
        ...inspected(13954),
        columns: ['soru', 'cevap', 'context', 'kaynak'],
      },
      'POST /v1/datasets/import': { id: 'ds-1' },
    })
    renderWithProviders(<ImportDatasetDialog open onClose={() => {}} projectId="p-1" />)
    await userEvent.click(screen.getByRole('button', { name: new RegExp(t('datasets.format')) }))
    await userEvent.click(screen.getByRole('option', { name: 'instruction' }))
    await inspect()
    await screen.findByText(t('datasets.import.keepColumns'))
    // Mapped columns (question, answer) are not offered among the columns to keep.
    expect(screen.queryByRole('switch', { name: 'soru' })).toBeNull()
    await userEvent.click(screen.getByRole('switch', { name: 'context' }))
    await userEvent.click(screen.getByRole('switch', { name: 'kaynak' }))
    await userEvent.click(screen.getByRole('switch', { name: 'kaynak' }))
    await userEvent.click(
      screen.getByRole('switch', { name: new RegExp(t('datasets.import.dropDuplicates')) }),
    )
    await userEvent.click(
      screen.getByRole('button', { name: new RegExp(t('datasets.import.start')) }),
    )
    await waitFor(() => expect(calls.some((c) => c.path === '/v1/datasets/import')).toBe(true))
    const body = calls.find((c) => c.path === '/v1/datasets/import')?.body as Record<
      string,
      unknown
    >
    expect(body.keep_columns).toEqual(['context'])
    expect(body.drop_duplicates).toBe(true)
    expect(body.mapping).toEqual({ instruction: 'soru', output: 'cevap' })
  })

  it('warns when a long input column that lengthens the prompt is mapped', async () => {
    const long = { ...inspected(13954) }
    long.rows = [{ soru: 'a', cevap: 'b', context: 'K'.repeat(6000) }]
    long.suggested_mapping = { instruction: 'soru', output: 'cevap', input: 'context' }
    stubApi({ 'POST /v1/datasets/import/inspect': long })
    renderWithProviders(<ImportDatasetDialog open onClose={() => {}} projectId="p-1" />)
    await userEvent.click(screen.getByRole('button', { name: new RegExp(t('datasets.format')) }))
    await userEvent.click(screen.getByRole('option', { name: 'instruction' }))
    await inspect()
    expect(
      await screen.findByText(/Column “context” averages 6,000 characters/),
    ).toBeInTheDocument()
  })
})

/* ------------------------- Source selection, mapping and rejections ------------------------- */

function Where() {
  const location = useLocation()
  return <p data-testid="where">{location.pathname}</p>
}

function mountDialog(routes: Record<string, unknown>, onClose = vi.fn()) {
  const api = stubApi(routes)
  renderWithProviders(
    <Routes>
      <Route
        path="*"
        element={
          <>
            <ImportDatasetDialog open onClose={onClose} projectId="p-1" />
            <Where />
          </>
        }
      />
    </Routes>,
    { route: '/app/datasets' },
  )
  return { ...api, onClose }
}

const pick = async (label: string, option: string) => {
  await userEvent.click(screen.getByRole('button', { name: label }))
  await userEvent.click(await screen.findByRole('option', { name: option }))
}
const inspectButton = () =>
  screen.getByRole('button', { name: new RegExp(t('datasets.import.inspect')) })
const startButton = () =>
  screen.getByRole('button', { name: new RegExp(t('datasets.import.start')) })
const inspections = (calls: RecordedCall[]) =>
  calls.filter((call) => call.path === '/v1/datasets/import/inspect').map((call) => call.body)

describe('Remote dataset: source choice, mapping and rejections', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('HF config/split is chosen, mapping and name are edited; after import it goes to the dataset', async () => {
    const { calls, onClose } = mountDialog({
      'POST /v1/datasets/import/inspect': {
        ...inspected(1200),
        source_type: 'huggingface',
        ref: 'kurum/destek-sorulari',
        available: [
          { config: 'default', split: 'train' },
          { config: 'default', split: 'test' },
        ],
        available_files: [],
        config: 'default',
        split: 'train',
        file: null,
      },
      'POST /v1/datasets/import': { id: 'ds-9' },
    })
    await userEvent.type(screen.getByPlaceholderText('stanfordnlp/imdb'), 'kurum/destek-sorulari')
    await userEvent.click(inspectButton())
    // The name is suggested from the last part of the source.
    expect(await screen.findByDisplayValue('destek-sorulari')).toBeInTheDocument()
    await pick(t('datasets.import.split'), 'default / test')
    await pick('output', 'context')
    const name = screen.getByDisplayValue('destek-sorulari')
    await userEvent.clear(name)
    await userEvent.type(name, 'destek-v1')
    await userEvent.click(startButton())

    expect(await screen.findByTestId('where')).toHaveTextContent('/app/datasets/ds-9')
    expect(onClose).toHaveBeenCalled()
    expect(calls.find((call) => call.path === '/v1/datasets/import')?.body).toMatchObject({
      name: 'destek-v1',
      source_type: 'huggingface',
      source_ref: 'kurum/destek-sorulari',
      config: 'default',
      split: 'test',
      mapping: { instruction: 'soru', output: 'context' },
    })
  })

  it('inspection and import rejections show in the dialog; when the address changes the old inspection and file choice are forgotten', async () => {
    let inspected_ = 0
    const { calls } = mountDialog({
      'POST /v1/datasets/import/inspect': () =>
        ++inspected_ === 1
          ? apiError(404, 'not_found', 'Kaggle veri seti bulunamadi')
          : {
              ...inspected(500),
              available_files: ['a.csv', 'b.csv'],
              file: 'a.csv',
            },
      'POST /v1/datasets/import': apiError(409, 'conflict', 'Bu adla veri seti var'),
    })
    await inspect()
    expect(await screen.findByText('Kaggle veri seti bulunamadi')).toBeInTheDocument()

    await userEvent.click(inspectButton())
    await pick(t('datasets.import.file'), 'b.csv')
    await userEvent.click(startButton())
    expect(await screen.findByText('Bu adla veri seti var')).toBeInTheDocument()
    expect(calls.find((call) => call.path === '/v1/datasets/import')?.body).toMatchObject({
      file: 'b.csv',
    })

    // The address changed: "Ice aktar" must not import the old source; a new
    // inspection must not send the old file to the new source.
    await userEvent.type(screen.getByPlaceholderText('heptapod/titanic'), '-v2')
    expect(startButton()).toBeDisabled()
    expect(screen.queryByRole('button', { name: t('datasets.import.file') })).toBeNull()
    await userEvent.click(inspectButton())
    await waitFor(() => expect(inspections(calls)).toHaveLength(3))
    expect(inspections(calls)[2]).toMatchObject({
      source_ref: 'batuhankalem/turkish-law-dataset-for-llm-finetuning-v2',
    })
    expect((inspections(calls)[2] as Record<string, unknown>).file).toBeUndefined()
  })

  it('cancelling closes the dialog and resets the inspection', async () => {
    const { onClose } = mountDialog({
      'POST /v1/datasets/import/inspect': inspected(10),
    })
    await inspect()
    await screen.findByText(t('datasets.import.mapping'))
    await userEvent.click(screen.getByRole('button', { name: t('app.cancel') }))
    expect(onClose).toHaveBeenCalledTimes(1)
    expect(screen.queryByText(t('datasets.import.mapping'))).toBeNull()
  })
})
