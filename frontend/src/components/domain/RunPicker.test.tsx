import { screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { RunPicker } from './RunPicker'
import {
  PROJECT_ID,
  apiError,
  makeJob,
  page,
  stubApi,
  type RecordedCall,
} from '@/components/domain/lifecycle.testing'
import i18n from '@/i18n'
import { useUiStore } from '@/store/ui'
import { renderWithProviders } from '@/test/utils'

const t = (key: string, options?: Record<string, unknown>) => String(i18n.t(key, options))
const JOBS = Array.from({ length: 6 }, (_, index) =>
  makeJob({ id: `job-${index}`, name: `kosu-${index}` }),
)
const box = (index: number) =>
  screen.getByRole('checkbox', { name: t('insights.runs.selectRun', { name: `kosu-${index}` }) })

describe('Comparison picker', () => {
  beforeEach(() => useUiStore.setState({ activeProjectId: PROJECT_ID }))
  afterEach(() => {
    useUiStore.setState({ activeProjectId: null })
    vi.unstubAllGlobals()
  })

  it('only completed runs are requested; clicking a row selects it, at most 5, the checkbox deselects', async () => {
    const { calls } = stubApi({ 'GET /v1/training/jobs': page(JOBS) })
    const onCompare = vi.fn()
    renderWithProviders(<RunPicker initial={['job-0']} onCompare={onCompare} />)
    await screen.findByText('kosu-5')
    const query = calls.find((call: RecordedCall) => call.path === '/v1/training/jobs')!.query
    expect(query.getAll('status')).toEqual(['completed'])
    expect(query.get('project_id')).toBe(PROJECT_ID)

    // A preselected run (from the detail page's "Karsilastir") arrives checked.
    expect(box(0)).toHaveAttribute('aria-checked', 'true')
    for (const index of [1, 2, 3, 4]) {
      await userEvent.click(screen.getByText(`kosu-${index}`))
    }
    // After the fifth pick the sixth is locked; clicking the row does not select it either.
    expect(box(5)).toBeDisabled()
    expect(box(5)).toHaveAttribute('title', t('insights.runs.selectionFull'))
    await userEvent.click(screen.getByText('kosu-5'))
    expect(box(5)).toHaveAttribute('aria-checked', 'false')

    // Clicking a selected row deselects it; so does the checkbox.
    await userEvent.click(screen.getByText('kosu-4'))
    await userEvent.click(box(3))
    expect(box(5)).toBeEnabled()
    await userEvent.click(
      screen.getByRole('button', { name: t('insights.runs.compareSelected', { count: 3 }) }),
    )
    expect(onCompare).toHaveBeenCalledWith(['job-0', 'job-1', 'job-2'])
  })

  it('comparison disabled with a single selection; retry when the list fails to load', async () => {
    let reads = 0
    stubApi({
      'GET /v1/training/jobs': () =>
        ++reads === 1 ? apiError(500, 'internal_error', 'x') : page(JOBS.slice(0, 2)),
    })
    renderWithProviders(<RunPicker initial={[]} onCompare={vi.fn()} />)
    await userEvent.click(await screen.findByRole('button', { name: t('app.retry') }))
    await screen.findByText('kosu-1')
    await userEvent.click(box(0))
    expect(
      screen.getByRole('button', { name: t('insights.runs.compareSelected', { count: 1 }) }),
    ).toBeDisabled()
    await waitFor(() => expect(reads).toBe(2))
  })

  it('says so when there are no completed runs', async () => {
    stubApi({ 'GET /v1/training/jobs': page([]) })
    renderWithProviders(<RunPicker initial={[]} onCompare={vi.fn()} />)
    expect(await screen.findByText(t('insights.compare.pickEmpty'))).toBeInTheDocument()
  })
})
