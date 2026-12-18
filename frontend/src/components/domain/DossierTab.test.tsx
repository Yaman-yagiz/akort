import { cleanup, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { DossierTab } from './DossierTab'
import { apiError, stubApi } from './lifecycle.testing'
import { useToastStore } from '@/components/ui/feedback'
import i18n from '@/i18n'
import { mockApi, renderWithProviders } from '@/test/utils'

const VERSION = '22222222-2222-2222-2222-222222222222'

function escape(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
}

function item(id: string, status: string, extra: Record<string, unknown> = {}) {
  return {
    id,
    section: 'Bolum 1',
    title: `Madde ${id}`,
    requirement: `Gereklilik ${id}`,
    status,
    summary: `Ozet ${id}`,
    basis: [],
    gaps: [],
    details: {},
    ...extra,
  }
}

function dossier(overrides: Record<string, unknown> = {}) {
  return {
    schema: 'dossier/1',
    generated_at: '2026-09-23T10:00:00Z',
    disclaimer: 'Hukuki bir uygunluk degerlendirmesi degildir.',
    model_version: {
      id: VERSION,
      model: 'soc',
      version_no: 1,
      status: 'validated',
      is_mock: false,
    },
    items: [
      item('1a', 'missing', { gaps: ['declarations.intended_use'] }),
      item('1d', 'measured'),
      item('1f', 'declared'),
      item('2e', 'derived'),
      item('s2-2', 'out_of_scope'),
    ],
    nist_ai_rmf: [
      {
        function: 'MEASURE',
        subcategory: 'MEASURE 2.12',
        topic: 'Cevresel etki',
        items: ['2e'],
        status: 'measured',
        note: null,
      },
    ],
    declarations: [],
    promotion: { status: 'validated', promoted_at: null, events: [] },
    summary: {
      total: 5,
      counts: { missing: 1, measured: 1, declared: 1, derived: 1, out_of_scope: 1 },
      missing_items: ['1a'],
      gaps: ['declarations.intended_use'],
      complete: false,
    },
    ...overrides,
  }
}

const DECLARATIONS = {
  questions: [
    {
      key: 'intended_use',
      section: 'Kullanim',
      question: 'Model hangi gorevler icin uretildi?',
      required: true,
      annex_xi: '1a',
      answer: null,
      not_applicable: false,
      updated_at: null,
    },
  ],
  completeness: { required: 1, answered: 0, missing: ['intended_use'], complete: false },
}

describe('DossierTab', () => {
  beforeEach(() => vi.unstubAllGlobals())

  it('states the incomplete dossier with its missing items AT THE TOP', async () => {
    vi.stubGlobal(
      'fetch',
      mockApi({
        [`/v1/model-versions/${VERSION}/dossier`]: dossier(),
        [`/v1/model-versions/${VERSION}/declarations`]: DECLARATIONS,
      }),
    )
    renderWithProviders(<DossierTab versionId={VERSION} />)
    expect(await screen.findByText(i18n.t('dossier.incomplete'))).toBeInTheDocument()
    // Missing code (`declarations.intended_use`) in plain words, with the promote gate's text.
    expect(
      screen.getByText(
        new RegExp(i18n.t('models.gateGaps.declarationQuestions.intended_use') as string),
      ),
    ).toBeInTheDocument()
    expect(screen.queryByText(/declarations\.intended_use/)).not.toBeInTheDocument()
  })

  it('measurement, declaration and grounding appear with SEPARATE badges', async () => {
    // With the same badge, something declared would read as if it were measured.
    vi.stubGlobal(
      'fetch',
      mockApi({
        [`/v1/model-versions/${VERSION}/dossier`]: dossier(),
        [`/v1/model-versions/${VERSION}/declarations`]: DECLARATIONS,
      }),
    )
    renderWithProviders(<DossierTab versionId={VERSION} />)
    await screen.findByText(i18n.t('dossierText.title_1d'))
    const counts = screen.getByTestId('dossier-counts')
    for (const status of ['measured', 'declared', 'derived', 'missing', 'out_of_scope']) {
      expect(counts).toHaveTextContent(i18n.t(`dossier.status.${status}`))
    }
  })

  it('clicking an item shows its requirement', async () => {
    vi.stubGlobal(
      'fetch',
      mockApi({
        [`/v1/model-versions/${VERSION}/dossier`]: dossier(),
        [`/v1/model-versions/${VERSION}/declarations`]: DECLARATIONS,
      }),
    )
    renderWithProviders(<DossierTab versionId={VERSION} />)
    await userEvent.click(await screen.findByText(i18n.t('dossierText.title_2e')))
    expect(screen.getByText(i18n.t('dossierText.requirement_2e'))).toBeInTheDocument()
  })

  it('shows a promotion made with an override together with its justification', async () => {
    vi.stubGlobal(
      'fetch',
      mockApi({
        [`/v1/model-versions/${VERSION}/dossier`]: dossier({
          promotion: {
            status: 'promoted',
            promoted_at: '2026-09-23T11:00:00Z',
            events: [
              {
                ts: '2026-09-23T11:00:00Z',
                action: 'model_version.promote_override',
                actor: 'arastirmaci@example.com',
                override_reason: 'Pilot icin bilincli karar',
              },
            ],
          },
        }),
        [`/v1/model-versions/${VERSION}/declarations`]: DECLARATIONS,
      }),
    )
    renderWithProviders(<DossierTab versionId={VERSION} />)
    expect(await screen.findByText(/Pilot icin bilincli karar/)).toBeInTheDocument()
  })

  it('saving a declaration sends only the CHANGED field', async () => {
    const calls: Array<{ url: string; body: unknown }> = []
    const base = mockApi({
      [`/v1/model-versions/${VERSION}/dossier`]: dossier(),
      [`/v1/model-versions/${VERSION}/declarations`]: (body: unknown) => {
        if (body) calls.push({ url: 'put', body })
        return DECLARATIONS
      },
    })
    vi.stubGlobal('fetch', base)
    renderWithProviders(<DossierTab versionId={VERSION} />)
    const textarea = await screen.findByLabelText(
      new RegExp(escape(i18n.t('questionText.declarations.intended_use'))),
    )
    await userEvent.type(textarea, 'SOC log siniflandirma')
    await userEvent.click(screen.getByRole('button', { name: i18n.t('app.save') }))
    await waitFor(() => expect(calls).toHaveLength(1))
    expect(calls[0]!.body).toEqual({
      answers: { intended_use: { answer: 'SOC log siniflandirma', not_applicable: false } },
    })
  })

  it('"saved" when a declaration is saved successfully; on rejection the server\'s message and the input stay', async () => {
    useToastStore.setState({ toasts: [] })
    let refuse = false
    const { calls } = stubApi({
      [`/v1/model-versions/${VERSION}/dossier`]: dossier(),
      [`GET /v1/model-versions/${VERSION}/declarations`]: DECLARATIONS,
      [`PUT /v1/model-versions/${VERSION}/declarations`]: () =>
        refuse
          ? apiError(409, 'declarations_locked', 'Terfi edilmis versiyonun beyanlari kilitli.')
          : DECLARATIONS,
    })
    renderWithProviders(<DossierTab versionId={VERSION} />)
    const textarea = await screen.findByLabelText(
      new RegExp(escape(i18n.t('questionText.declarations.intended_use'))),
    )
    await userEvent.type(textarea, 'SOC log siniflandirma')
    await userEvent.click(screen.getByRole('button', { name: i18n.t('app.save') }))
    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        tone: 'ok',
        title: i18n.t('questionnaire.saved'),
      }),
    )

    refuse = true
    // After saving the draft is cleared; the field shows the server's (empty) answer.
    await waitFor(() => expect(textarea).toHaveValue(''))
    await userEvent.type(textarea, 'Alarm onceligi')
    await userEvent.click(screen.getByRole('button', { name: i18n.t('app.save') }))
    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        tone: 'danger',
        title: i18n.t('questionnaire.saveFailed'),
        description: 'Terfi edilmis versiyonun beyanlari kilitli.',
      }),
    )
    // A rejected declaration stays in the form; the user does not have to type it again.
    expect(textarea).toHaveValue('Alarm onceligi')
    expect(screen.getByRole('button', { name: i18n.t('app.save') })).toBeEnabled()
    const puts = calls.filter((call) => call.method === 'PUT')
    expect(puts).toHaveLength(2)
    expect(puts[1]!.body).toEqual({
      answers: {
        intended_use: { answer: 'Alarm onceligi', not_applicable: false },
      },
    })
  })

  it("builds server texts in the UI language; does not translate the human's declaration", async () => {
    // The item summary, title, NIST topic and question text are ASCII Turkish on the server;
    // the English UI showed Turkish (language leak).
    await i18n.changeLanguage('en')
    vi.stubGlobal(
      'fetch',
      mockApi({
        [`/v1/model-versions/${VERSION}/dossier`]: dossier({
          items: [
            item('1b', 'declared', {
              title: 'Kabul edilebilir kullanim',
              summary: 'Insan onayi olmadan otomatik engelleme icin kullanilamaz.',
              summary_parts: [],
            }),
            item('1f', 'declared', {
              title: 'Lisans',
              summary: 'Taban model: MIT; veri seti: CC-BY-4.0.',
              summary_parts: [
                { code: 'licenses', params: { base_license: 'MIT', data_license: 'CC-BY-4.0' } },
              ],
            }),
            item('s2-2', 'out_of_scope', {
              title: 'Cekismeli test',
              summary: 'Cekismeli test (red teaming) platformun kapsaminda degil.',
              summary_parts: [{ code: 'red_teaming_out_of_scope', params: {} }],
            }),
            item('2d', 'measured', {
              summary: '3.289e+13 FLOP; 51 sn; hizlandirici Apple Metal.',
              summary_parts: [
                { code: 'flops', params: { total_flops: 32890000000000 } },
                { code: 'duration', params: { duration_seconds: 51 } },
                { code: 'accelerator', params: { accelerator: 'Apple Metal' } },
              ],
            }),
          ],
        }),
        [`/v1/model-versions/${VERSION}/declarations`]: {
          ...DECLARATIONS,
          questions: [{ ...DECLARATIONS.questions[0], section_key: 'use' }],
        },
      }),
    )
    renderWithProviders(<DossierTab versionId={VERSION} />)
    expect(await screen.findByText('License')).toBeInTheDocument()
    expect(screen.queryByText('Lisans')).not.toBeInTheDocument()
    expect(screen.getByText('Base model: MIT; dataset: CC-BY-4.0.')).toBeInTheDocument()
    expect(screen.getByText(/outside the platform’s scope/)).toBeInTheDocument()
    expect(
      screen.getByText('3.289e+13 FLOPs. Duration 51 sec. Accelerator: Apple Metal.'),
    ).toBeInTheDocument()
    // Declaration: the human's own sentence, as it is.
    expect(
      screen.getByText('Insan onayi olmadan otomatik engelleme icin kullanilamaz.'),
    ).toBeInTheDocument()
    expect(screen.getByText(i18n.t('dossierText.topic_measure_2_12'))).toBeInTheDocument()
    expect(screen.getByText(i18n.t('dossierText.disclaimer'))).toBeInTheDocument()
    expect(screen.getByText(i18n.t('questionText.sections.use'))).toBeInTheDocument()
    expect(screen.getByText('Annex XI 1a')).toBeInTheDocument()
  })

  it("if a coded sentence cannot be built it falls back to the server's whole summary", async () => {
    vi.stubGlobal(
      'fetch',
      mockApi({
        [`/v1/model-versions/${VERSION}/dossier`]: dossier({
          items: [
            item('9z', 'measured', {
              title: 'Gelecekteki madde',
              summary: 'Sunucunun tam ozeti.',
              summary_parts: [
                { code: 'licenses', params: { base_license: 'MIT', data_license: 'X' } },
                { code: 'gelecekte_eklenen_kod', params: {} },
              ],
            }),
          ],
        }),
        [`/v1/model-versions/${VERSION}/declarations`]: DECLARATIONS,
      }),
    )
    renderWithProviders(<DossierTab versionId={VERSION} />)
    // Unknown item id: the server's title; the full summary instead of a partial one.
    expect(await screen.findByText('Gelecekteki madde')).toBeInTheDocument()
    expect(screen.getByText('Sunucunun tam ozeti.')).toBeInTheDocument()
  })

  it('writes the action code of a promotion record in plain language', async () => {
    vi.stubGlobal(
      'fetch',
      mockApi({
        [`/v1/model-versions/${VERSION}/dossier`]: dossier({
          promotion: {
            status: 'promoted',
            promoted_at: '2026-09-23T11:00:00Z',
            events: [
              {
                ts: '2026-09-23T11:00:00Z',
                action: 'model_version.promote',
                actor: 'admin@example.com',
                override_reason: null,
              },
            ],
          },
        }),
        [`/v1/model-versions/${VERSION}/declarations`]: DECLARATIONS,
      }),
    )
    renderWithProviders(<DossierTab versionId={VERSION} />)
    expect(
      await screen.findByText(i18n.t('audit.actions.model_version.promote')),
    ).toBeInTheDocument()
  })

  it('the downloaded Markdown is in the UI language, from the recorded export response', async () => {
    // The server's dossier.md is ASCII Turkish; it downloaded in Turkish in the English UI too.
    await i18n.changeLanguage('en')
    const exported = dossier({
      items: [
        item('1a', 'missing', { gaps: ['declarations.intended_use'], summary_parts: [] }),
        item('1f', 'declared', {
          title: 'Lisans',
          summary: 'Taban model: MIT; veri seti: CC-BY-4.0.',
          summary_parts: [
            { code: 'licenses', params: { base_license: 'MIT', data_license: 'CC-BY-4.0' } },
          ],
        }),
      ],
      promotion: {
        status: 'promoted',
        promoted_at: '2026-09-23T11:00:00Z',
        events: [
          {
            ts: '2026-09-23T11:00:00Z',
            action: 'model_version.promote',
            actor: 'admin@example.com',
            override_reason: 'Acil | yama',
          },
        ],
      },
    })
    const requested: string[] = []
    const api = mockApi({
      [`/v1/model-versions/${VERSION}/dossier`]: dossier(),
      [`/v1/model-versions/${VERSION}/dossier/export`]: exported,
      [`/v1/model-versions/${VERSION}/declarations`]: DECLARATIONS,
    })
    vi.stubGlobal('fetch', async (input: RequestInfo | URL, init?: RequestInit) => {
      requested.push(String(input))
      return api(input, init)
    })
    let blob: Blob | null = null
    vi.stubGlobal('URL', {
      ...URL,
      createObjectURL: (value: Blob) => {
        blob = value
        return 'blob:dossier'
      },
      revokeObjectURL: () => {},
    })
    const click = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {})

    renderWithProviders(<DossierTab versionId={VERSION} />)
    const button = await screen.findByRole('button', { name: /Download Markdown/ })
    await userEvent.click(button)
    await waitFor(() => expect(click).toHaveBeenCalled())
    await waitFor(() => expect(button).toBeEnabled())
    click.mockRestore()

    // The audited JSON export is requested, not the server's Markdown.
    expect(requested.some((url) => url.includes('/dossier/export'))).toBe(true)
    expect(requested.some((url) => url.includes('dossier.md'))).toBe(false)
    // jsdom's Blob has no `text()`.
    const markdown = await new Promise<string>((resolve) => {
      const reader = new FileReader()
      reader.onload = () => resolve(String(reader.result))
      reader.readAsText(blob as unknown as Blob)
    })
    expect(markdown).toContain('# Technical file - soc v1')
    expect(markdown).toContain('## Annex XI items')
    expect(markdown).toContain(
      `### 1f - License · ${i18n.t('dossier.status.declared').toUpperCase()}`,
    )
    expect(markdown).toContain('Base model: MIT; dataset: CC-BY-4.0.')
    expect(markdown).toContain(
      `Missing: ${i18n.t('models.gateGaps.declarationQuestions.intended_use')}`,
    )
    expect(markdown).toContain(`**${i18n.t('dossier.incomplete')}:** 1a`)
    expect(markdown).toContain(`| MEASURE 2.12 | ${i18n.t('dossierText.topic_measure_2_12')} |`)
    expect(markdown).toContain(
      `- 2026-09-23T11:00:00Z · ${i18n.t('audit.actions.model_version.promote')} · admin@example.com · reason: Acil | yama`,
    )
    expect(markdown).not.toMatch(/Ek XI|Lisans|Eksik:/)
    cleanup()
    await i18n.changeLanguage('tr')
  })
})
