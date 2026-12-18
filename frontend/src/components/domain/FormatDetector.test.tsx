import { fireEvent, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { useState } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { FormatDetector } from './FormatDetector'
import { apiError, stubApi, type RecordedCall } from '@/components/domain/lifecycle.testing'
import i18n from '@/i18n'
import type { FormatDetection } from '@/lib/datasetFormats'
import { renderWithProviders } from '@/test/utils'

const t = (key: string, options?: Record<string, unknown>) => String(i18n.t(key, options))

function detection(overrides: Partial<FormatDetection> = {}): FormatDetection {
  return {
    detected: 'text-classification',
    candidates: [
      {
        format: 'text-classification',
        matched_rows: 3,
        match_ratio: 1,
        specificity: 1,
        valid_rows: 2,
        checked_rows: 3,
        errors: [{ line: 3, code: 'empty_label', message: 'label bos' }],
        templates: [{ key: 'text-classification', name: 'Metin Siniflandirma' }],
      },
      {
        format: 'instruction',
        matched_rows: 0,
        match_ratio: 0,
        specificity: 0,
        valid_rows: 0,
        checked_rows: 3,
        errors: [],
        templates: [],
      },
    ],
    sampled_rows: 3,
    parse_errors: [{ line: 4, code: 'invalid_json', message: 'JSON cozulemedi' }],
    columns: ['text', 'label', 'a', 'b', 'c', 'd', 'e'],
    preview: [{ text: 'saldiri', label: 'xss', a: null, b: { ic: 1 } }],
    ...overrides,
  } as FormatDetection
}

function Harness() {
  const [file, setFile] = useState<File | null>(null)
  const [result, setResult] = useState<FormatDetection | null>(null)
  return (
    <>
      <FormatDetector
        file={file}
        onFile={setFile}
        detection={result}
        onDetection={setResult}
        uploadProgress={null}
      />
      <output data-testid="detected">{result?.detected ?? ''}</output>
    </>
  )
}

const jsonl = (text: string, name: string) =>
  new File([text], name, { type: 'application/x-ndjson' })
const dropZone = () => screen.getByText(t('trainingForm.dataset.drop')).closest('label')!

describe('FormatDetector', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('drag and drop: the area is highlighted, the dropped file is detected and details appear', async () => {
    const { calls } = stubApi({ 'POST /v1/dataset-formats/detect': detection() })
    renderWithProviders(<Harness />)

    const zone = dropZone()
    fireEvent.dragOver(zone)
    expect(zone.className).toContain('bg-signal/10')
    fireEvent.dragLeave(zone)
    expect(zone.className).not.toContain('bg-signal/10')

    fireEvent.dragOver(zone)
    fireEvent.drop(zone, {
      dataTransfer: { files: [jsonl('{"text":"a","label":"b"}\n', 'loglar.jsonl')] },
    })
    await waitFor(() =>
      expect(screen.getByTestId('detected')).toHaveTextContent('text-classification'),
    )
    expect(zone.className).not.toContain('bg-signal/10')
    expect(screen.getByText(/loglar\.jsonl/)).toBeInTheDocument()
    expect(screen.getByText(t('trainingForm.dataset.change'))).toBeInTheDocument()
    expect((calls[0]!.body as { sample: string }).sample).toContain('"label":"b"')

    expect(
      screen.getByText(t('trainingForm.dataset.detected', { format: 'text-classification' })),
    ).toBeInTheDocument()
    expect(
      screen.getByText(t('trainingForm.dataset.rowError', { line: 3, message: 'label bos' })),
    ).toBeInTheDocument()
    expect(
      screen.getByText(t('trainingForm.dataset.rowError', { line: 4, message: 'JSON cozulemedi' })),
    ).toBeInTheDocument()
    expect(
      screen.getByText(t('trainingForm.dataset.otherCandidates', { formats: 'instruction' })),
    ).toBeInTheDocument()
    // The preview shows the first 6 columns; objects and empty values in readable form.
    expect(
      screen.getByText(t('trainingForm.dataset.moreColumns', { count: 1 })),
    ).toBeInTheDocument()
    expect(screen.getByText('{"ic":1}')).toBeInTheDocument()
    // The template name is in the UI language.
    expect(
      screen.getByText(t('trainingForm.templateNames.text-classification')),
    ).toBeInTheDocument()
  })

  it('an empty file is not sent to the server; a detection rejection is written with its reason', async () => {
    const { calls } = stubApi({
      'POST /v1/dataset-formats/detect': apiError(413, 'conflict', 'Ornek cok buyuk'),
    })
    renderWithProviders(<Harness />)
    const input = screen.getByLabelText(t('datasets.upload'))

    await userEvent.upload(input, jsonl('   \n', 'bos.jsonl'))
    expect(await screen.findByText(t('trainingForm.dataset.emptyFile'))).toBeInTheDocument()
    expect(calls).toHaveLength(0)

    await userEvent.upload(input, jsonl('{"text":"a"}\n', 'buyuk.jsonl'))
    expect(await screen.findByText('Ornek cok buyuk')).toBeInTheDocument()
    expect(screen.queryByText(t('trainingForm.dataset.emptyFile'))).toBeNull()
  })

  it('if another file is chosen while detection runs, the old result is not written', async () => {
    let releaseFirst!: () => void
    const firstArrives = new Promise<void>((resolve) => (releaseFirst = resolve))
    stubApi({
      'POST /v1/dataset-formats/detect': (call: RecordedCall) =>
        (call.body as { sample: string }).sample.includes('ilk')
          ? firstArrives.then(() => detection({ detected: 'instruction' }))
          : detection(),
    })
    renderWithProviders(<Harness />)
    const input = screen.getByLabelText(t('datasets.upload'))
    await userEvent.upload(input, jsonl('{"text":"ilk"}\n', 'ilk.jsonl'))
    await userEvent.upload(input, jsonl('{"text":"ikinci"}\n', 'ikinci.jsonl'))
    await waitFor(() =>
      expect(screen.getByTestId('detected')).toHaveTextContent('text-classification'),
    )
    releaseFirst()
    await new Promise((resolve) => setTimeout(resolve, 50))
    expect(screen.getByTestId('detected')).toHaveTextContent('text-classification')
    expect(screen.getByText(/ikinci\.jsonl/)).toBeInTheDocument()
  })
})
