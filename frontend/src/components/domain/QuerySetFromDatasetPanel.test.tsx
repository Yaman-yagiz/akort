import { fireEvent, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { useToastStore } from '@/components/ui/feedback'
import i18n from '@/i18n'
import { page, stubApi } from '@/components/domain/lifecycle.testing'
import { renderWithProviders } from '@/test/utils'
import { QuerySetFromDatasetPanel } from './QuerySetFromDatasetPanel'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

function escapeRe(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
}

const STATS = {
  rows: 1392,
  matched: 1392,
  unmatched: 0,
  empty: 0,
  oversized: 0,
  used: 1392,
  documents: 240,
  unmatched_examples: [],
}

function routes(build: unknown) {
  return {
    '/v1/datasets': page([{ id: 'ds-q', name: 'hukuk-sorular-rag' }]),
    '/v1/datasets/ds-q/versions': [{ id: 'v-q', version_no: 1, row_count: 13954, status: 'ready' }],
    'POST /v1/rag/corpora/c-1/query-sets/from-dataset': build,
  }
}

async function fill() {
  await userEvent.click(
    await screen.findByRole('button', { name: new RegExp(`^${t('datasets.title')}`) }),
  )
  await userEvent.click(await screen.findByRole('option', { name: 'hukuk-sorular-rag' }))
  await userEvent.click(
    await screen.findByRole('button', { name: new RegExp(`^${t('rag.sourceVersion')}`) }),
  )
  await userEvent.click(await screen.findByRole('option', { name: /^v1/ }))
  await userEvent.type(
    screen.getByRole('textbox', { name: new RegExp(t('rag.querySetName')) }),
    'hukuk-test',
  )
}

describe('Query set from a dataset', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('by default builds from the test split with the source text column and shows the breakdown', async () => {
    const { calls } = stubApi(
      routes({ query_set: { id: 'qs-1', query_count: 1392 }, stats: STATS }),
    )
    renderWithProviders(<QuerySetFromDatasetPanel corpusId="c-1" projectId="p-1" />)
    await fill()
    await userEvent.click(screen.getByRole('button', { name: new RegExp(t('rag.fromDataset')) }))
    await waitFor(() =>
      expect(calls.some((c) => c.path === '/v1/rag/corpora/c-1/query-sets/from-dataset')).toBe(
        true,
      ),
    )
    const body = calls.find((c) => c.path.endsWith('/from-dataset'))?.body as Record<
      string,
      unknown
    >
    expect(body).toMatchObject({
      name: 'hukuk-test',
      dataset_version_id: 'v-q',
      split: 'test',
      query_field: 'instruction',
      source_field: 'context',
      reference_field: 'output',
      limit: 2000,
    })
    expect(await screen.findByText(/1,392 rows read/)).toBeInTheDocument()
  })

  it('split, columns and limit are given by hand; an empty reference column is not sent', async () => {
    useToastStore.setState({ toasts: [] })
    const { calls } = stubApi(
      routes({ query_set: { id: 'qs-2', query_count: 500 }, stats: { ...STATS, used: 500 } }),
    )
    renderWithProviders(<QuerySetFromDatasetPanel corpusId="c-1" projectId="p-1" />)
    await fill()
    await userEvent.click(
      screen.getByRole('button', { name: new RegExp(`^${t('rag.fromDatasetSplit')}`) }),
    )
    await userEvent.click(
      await screen.findByRole('option', { name: t('rag.fromDatasetAllSplits') }),
    )
    const field = (label: string) =>
      screen.getByRole('textbox', { name: new RegExp(`^${escapeRe(label)}`) })
    await userEvent.clear(field(t('rag.queryField')))
    await userEvent.type(field(t('rag.queryField')), ' soru ')
    await userEvent.clear(field(t('rag.sourceField')))
    // It cannot be built while the source column is empty.
    expect(screen.getByRole('button', { name: new RegExp(t('rag.fromDataset')) })).toBeDisabled()
    await userEvent.type(field(t('rag.sourceField')), 'baglam')
    await userEvent.clear(field(t('rag.referenceField')))
    fireEvent.change(screen.getByRole('spinbutton', { name: t('rag.fromDatasetLimit') }), {
      target: { value: '500' },
    })
    await userEvent.click(screen.getByRole('button', { name: new RegExp(t('rag.fromDataset')) }))
    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        tone: 'ok',
        title: t('rag.fromDatasetCreated', { used: '500' }),
      }),
    )
    expect(calls.find((c) => c.path.endsWith('/from-dataset'))?.body).toEqual({
      name: 'hukuk-test',
      dataset_version_id: 'v-q',
      split: null,
      query_field: 'soru',
      source_field: 'baglam',
      reference_field: null,
      limit: 500,
    })
    // After a successful build the name is cleared: the same name is not sent twice.
    expect(field(t('rag.querySetName'))).toHaveValue('')
  })

  it("when nothing matches shows the server's reason and the breakdown", async () => {
    stubApi(
      routes(
        () =>
          new Response(
            JSON.stringify({
              code: 'no_matching_queries',
              message: 'Hicbir satirin kaynak metni korpustaki bir belgeyle eslesmedi.',
              detail: { ...STATS, matched: 0, unmatched: 1392, used: 0 },
            }),
            { status: 422, headers: { 'content-type': 'application/json' } },
          ),
      ),
    )
    renderWithProviders(<QuerySetFromDatasetPanel corpusId="c-1" projectId="p-1" />)
    await fill()
    await userEvent.click(screen.getByRole('button', { name: new RegExp(t('rag.fromDataset')) }))
    expect(await screen.findByText(/No row's source text matched/)).toBeInTheDocument()
    expect(screen.getByText(/1,392 unmatched/)).toBeInTheDocument()
  })
})
