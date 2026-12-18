import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { Route, Routes } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import ModelVersionPage from './ModelVersionPage'
import i18n from '@/i18n'
import { renderWithProviders } from '@/test/utils'
import { findRawKeys } from '@/test/rawKeys'
import {
  CHECKPOINTS,
  JOB_ID,
  PROJECT_ID,
  RUN_ID,
  VERSION_ID,
  makeGate,
  makeJob,
  makeSuite,
  makeVersion,
  page,
  signInAsResearcher,
  stubApi,
} from '@/components/domain/lifecycle.testing'
import type { ModelVersionDetail, PromoteGateResult } from '@/lib/types'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

/** The missing codes returned by the live promote gate (draft version, BUG-ui-7). */
const GAPS = [
  'declarations.intended_use',
  'declarations.acceptable_use_policy',
  'dataset.license',
  'datasheet.cleaning',
  'datasheet.consent',
  'run.energy',
  'evaluation.evidence_complete',
]

function mount(version: ModelVersionDetail, gate: PromoteGateResult) {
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
    [`POST /v1/model-versions/${VERSION_ID}/status`]: { ...version, status: 'promoted' },
    '/v1/exports': page([]),
    '/v1/exports/targets': [],
    '/v1/evaluation-runs': page([]),
    '/v1/evaluation-suites': [makeSuite()],
    [`/v1/projects/${PROJECT_ID}`]: { id: PROJECT_ID, name: 'Siber', require_two_person: false },
    [`/v1/runs/${RUN_ID}`]: { id: RUN_ID, job_id: JOB_ID, project_id: PROJECT_ID },
    [`/v1/training/jobs/${JOB_ID}`]: makeJob(),
    '/v1/dataset-versions/dsv-1': { id: 'dsv-1', dataset_id: 'ds-1', version_no: 1 },
    [`/v1/runs/${RUN_ID}/checkpoints`]: CHECKPOINTS,
    '/v1/approval-requests': [],
    '/v1/models': page([]),
  })
  renderWithProviders(
    <Routes>
      <Route path="/app/models/versions/:versionId" element={<ModelVersionPage />} />
    </Routes>,
    { route: `/app/models/versions/${VERSION_ID}?action=promote` },
  )
  return api
}

const gateWithGaps = (overrides: Partial<PromoteGateResult> = {}) =>
  makeGate({
    allowed: false,
    requires_override: true,
    dossier: { complete: false, missing_items: ['1a', '1b', '1f', '2c'], gaps: GAPS },
    ...overrides,
  })

describe('Promotion gate dialog', () => {
  beforeEach(() => signInAsResearcher())
  afterEach(() => vi.unstubAllGlobals())

  it('missing items in plain language, not raw codes, with a link to where they are completed', async () => {
    mount(makeVersion(), gateWithGaps())
    const dialog = await screen.findByRole('dialog', { name: t('models.promoteGate') })
    const gaps = await within(dialog).findByTestId('dossier-gaps')

    for (const code of GAPS) expect(dialog.textContent).not.toContain(code)
    expect(findRawKeys(dialog)).toEqual([])
    expect(gaps).toHaveTextContent(t('models.gateGaps.datasheetQuestions.cleaning'))
    expect(gaps).toHaveTextContent(t('models.gateGaps.declarationQuestions.intended_use'))
    expect(gaps).toHaveTextContent(t('models.gateGaps.items.run_energy'))

    await waitFor(() =>
      expect(
        within(gaps).getByRole('link', { name: t('models.gateGaps.open.datasheet') }),
      ).toHaveAttribute('href', '/app/datasets/ds-1?tab=datasheet'),
    )
    expect(
      within(gaps).getByRole('link', { name: t('models.gateGaps.open.dataset') }),
    ).toHaveAttribute('href', '/app/datasets/ds-1')
    expect(within(gaps).getByRole('link', { name: t('models.gateGaps.open.run') })).toHaveAttribute(
      'href',
      `/app/runs/${JOB_ID}?tab=report`,
    )

    // The declarations are in the Compliance file tab of the same page: the dialog closes,
    // the tab opens.
    await userEvent.click(
      within(gaps).getByRole('button', { name: t('models.gateGaps.open.declarations') }),
    )
    await waitFor(() =>
      expect(screen.queryByRole('dialog', { name: t('models.promoteGate') })).toBeNull(),
    )
    expect(screen.getByRole('tab', { name: t('dossier.tab') })).toHaveAttribute(
      'aria-selected',
      'true',
    )
  })

  it("the gate justification is built in the UI language from the server's coded sentences", async () => {
    // The server writes the justification in ASCII Turkish ("Uyum dosyasi eksik (1a, 2c); ...");
    // it showed in Turkish in the English UI too.
    mount(
      makeVersion(),
      gateWithGaps({
        reason: 'Mevcut promoted versiyon yok; ilk promote. Ayrica: Uyum dosyasi eksik (1a, 2c).',
        reason_parts: [
          { code: 'first_promote', params: {} },
          { code: 'dossier_incomplete', params: { missing_items: '1a, 2c', variant: 'also' } },
        ],
      }),
    )
    const dialog = await screen.findByRole('dialog', { name: t('models.promoteGate') })
    expect(
      await within(dialog).findByText(
        `${t('promoteGate.first_promote')} ${t('promoteGate.dossier_incomplete_also', { missing_items: '1a, 2c' })}`,
      ),
    ).toBeInTheDocument()
    expect(dialog.textContent).not.toContain('Uyum dosyasi eksik')
  })

  it('a gate that can be passed with a justification does not say "blocked"', async () => {
    mount(makeVersion(), gateWithGaps())
    const dialog = await screen.findByRole('dialog', { name: t('models.promoteGate') })
    expect(await within(dialog).findByText(t('models.promoteNeedsReason'))).toBeInTheDocument()
    expect(within(dialog).queryByText(t('models.promoteBlocked'))).toBeNull()
  })

  it('the justification error is hidden until touched; on a submit attempt it shows and no request is sent', async () => {
    const { calls } = mount(makeVersion({ status: 'validated' }), gateWithGaps())
    const dialog = await screen.findByRole('dialog', { name: t('models.promoteGate') })
    await within(dialog).findByTestId('dossier-gaps')
    expect(within(dialog).queryByText(t('models.overrideRequired'))).toBeNull()

    await userEvent.click(within(dialog).getByRole('button', { name: t('models.promote') }))
    expect(await within(dialog).findByText(t('models.overrideRequired'))).toBeInTheDocument()
    const reason = within(dialog).getByRole('textbox')
    expect(reason).toHaveFocus()
    expect(calls.some((call) => call.method === 'POST')).toBe(false)

    await userEvent.type(reason, 'Gold set disi musteri talebi')
    expect(within(dialog).queryByText(t('models.overrideRequired'))).toBeNull()
    await userEvent.click(within(dialog).getByRole('button', { name: t('models.promote') }))
    await waitFor(() =>
      expect(calls.find((call) => call.method === 'POST')?.body).toEqual({
        status: 'promoted',
        override_reason: 'Gold set disi musteri talebi',
      }),
    )
  })

  it('the error shows after touching the field and leaving it empty', async () => {
    mount(makeVersion({ status: 'validated' }), gateWithGaps())
    const dialog = await screen.findByRole('dialog', { name: t('models.promoteGate') })
    const reason = await within(dialog).findByRole('textbox')
    await userEvent.click(reason)
    expect(within(dialog).queryByText(t('models.overrideRequired'))).toBeNull()
    await userEvent.tab()
    expect(await within(dialog).findByText(t('models.overrideRequired'))).toBeInTheDocument()
  })
})
