import { screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { DatasheetTab } from './DatasheetTab'
import { apiError, stubApi } from './lifecycle.testing'
import { useToastStore } from '@/components/ui/feedback'
import i18n from '@/i18n'
import { en } from '@/i18n/en'
import { tr } from '@/i18n/tr'
import { mockApi, renderWithProviders } from '@/test/utils'

const DATASET = '33333333-3333-3333-3333-333333333333'

function escapeRe(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
}

function question(key: string, section: string, sectionKey: string, text: string) {
  return {
    key,
    section,
    section_key: sectionKey,
    question: text,
    required: false,
    annex_xi: null,
    answer: null,
    not_applicable: false,
    updated_at: null,
  }
}

// Live datasheet response: question and section texts are ASCII Turkish.
const DATASHEET = {
  dataset_id: DATASET,
  version_id: null,
  questions: [
    question('purpose', 'Motivasyon', 'motivation', 'Veri seti hangi amacla olusturuldu?'),
    question('intended_uses', 'Kullanim', 'uses', 'Hangi kullanimlar icin uygun?'),
    question('unsuitable_uses', 'Kullanim', 'uses', 'Hangi kullanimlar icin UYGUN DEGIL?'),
  ],
  completeness: { required: 0, answered: 0, missing: [], complete: true },
  measured: {},
  labeling: { measured: false },
}

describe('Datasheet tab', () => {
  afterEach(async () => {
    vi.unstubAllGlobals()
    await i18n.changeLanguage('en')
  })

  it('builds question and section headings from the question key in the UI language', async () => {
    // The English UI showed "Hangi kullanimlar icin uygun?".
    vi.stubGlobal('fetch', mockApi({ [`/v1/datasets/${DATASET}/datasheet`]: DATASHEET }))
    renderWithProviders(<DatasheetTab datasetId={DATASET} />)
    expect(await screen.findByText(en.questionText.datasheet.intended_uses)).toBeInTheDocument()
    expect(screen.getByText(en.questionText.datasheet.unsuitable_uses)).toBeInTheDocument()
    expect(screen.getByText(en.questionText.sections.uses)).toBeInTheDocument()
    expect(screen.queryByText(/kullanimlar icin/)).toBeNull()
  })

  it('a rejection reason is reported and the input stays in the form; not applicable is saved with a reason', async () => {
    useToastStore.setState({ toasts: [] })
    let refuse = true
    const { calls } = stubApi({
      [`GET /v1/datasets/${DATASET}/datasheet`]: DATASHEET,
      [`PUT /v1/datasets/${DATASET}/datasheet`]: () =>
        refuse
          ? apiError(423, 'datasheet_locked', 'Veri seti arsivlendi; datasheet duzenlenemez.')
          : DATASHEET,
    })
    renderWithProviders(<DatasheetTab datasetId={DATASET} />)
    const purpose = await screen.findByRole('textbox', {
      name: new RegExp(escapeRe(en.questionText.datasheet.purpose)),
    })
    await userEvent.type(purpose, 'SOC alarm siniflandirma')
    await userEvent.click(screen.getByRole('button', { name: en.app.save }))
    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        tone: 'danger',
        title: en.questionnaire.saveFailed,
        description: 'Veri seti arsivlendi; datasheet duzenlenemez.',
      }),
    )
    expect(purpose).toHaveValue('SOC alarm siniflandirma')
    expect(calls.find((call) => call.method === 'PUT')?.body).toEqual({
      answers: { purpose: { answer: 'SOC alarm siniflandirma', not_applicable: false } },
    })

    // The second question is marked "uygulanmaz"; the justification goes in the answer field.
    refuse = false
    const switches = screen.getAllByRole('switch', { name: en.questionnaire.notApplicable })
    await userEvent.click(switches[1]!)
    const uses = screen.getByRole('textbox', {
      name: new RegExp(escapeRe(en.questionText.datasheet.intended_uses)),
    })
    expect(uses).toHaveAttribute('placeholder', en.questionnaire.notApplicableReason)
    await userEvent.type(uses, 'Uretim kullanimi yok')
    await userEvent.click(screen.getByRole('button', { name: en.app.save }))
    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        tone: 'ok',
        title: en.questionnaire.saved,
      }),
    )
    expect(calls.filter((call) => call.method === 'PUT').at(-1)?.body).toEqual({
      answers: {
        purpose: { answer: 'SOC alarm siniflandirma', not_applicable: false },
        intended_uses: { answer: 'Uretim kullanimi yok', not_applicable: true },
      },
    })
    // After a successful save the draft is cleared; the field shows the server's answer.
    await waitFor(() => expect(purpose).toHaveValue(''))
  })

  it('in the Turkish UI with correct Turkish spelling; an unknown question with the server text', async () => {
    await i18n.changeLanguage('tr')
    vi.stubGlobal(
      'fetch',
      mockApi({
        [`/v1/datasets/${DATASET}/datasheet`]: {
          ...DATASHEET,
          questions: [
            ...DATASHEET.questions,
            question('yeni_soru', 'Yeni bolum', 'yeni_bolum', 'Sunucunun yeni sorusu?'),
          ],
        },
      }),
    )
    renderWithProviders(<DatasheetTab datasetId={DATASET} />)
    expect(await screen.findByText(tr.questionText.datasheet.intended_uses)).toBeInTheDocument()
    expect(screen.getByText(tr.questionText.sections.motivation)).toBeInTheDocument()
    expect(screen.getByText('Sunucunun yeni sorusu?')).toBeInTheDocument()
    expect(screen.getByText('Yeni bolum')).toBeInTheDocument()
  })
})
