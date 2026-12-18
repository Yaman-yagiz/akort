import { screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import i18n from '@/i18n'
import { renderWithProviders } from '@/test/utils'
import { RunFailureCard } from './RunFailureCard'
import type { LogLine } from '@/lib/types'

const t = (key: string) => i18n.t(key)

// Error lines of a real failed run (with tqdm leftovers).
const ERROR_LINES: LogLine[] = [
  {
    ts: '2026-09-26T00:40:15Z',
    level: 'ERROR',
    seq: 20,
    message:
      '\r                    \u001b[A[ERROR] ERROR [runtime] KeyError: "metric_for_best_model \'eval_f1_micro\' not found"',
  },
  { ts: '2026-09-26T00:40:15Z', level: 'ERROR', seq: 25, message: "KeyError: 'eval_f1_micro'" },
]

function mount(overrides: Partial<Parameters<typeof RunFailureCard>[0]> = {}) {
  const onShowLogs = vi.fn()
  renderWithProviders(
    <RunFailureCard
      jobId="job-9"
      status="failed"
      errorCode="runtime"
      errorMessage="Egitim calisma zamani hatasiyla sonlandi."
      errorLines={ERROR_LINES}
      tail={[]}
      canTrain
      onShowLogs={onShowLogs}
      {...overrides}
    />,
  )
  return { onShowLogs }
}

describe('Failed run card', () => {
  it('writes the error code in plain language as cause and fix', () => {
    mount({ errorCode: 'oom' })
    expect(screen.getByText(t('training.errorCodes.oom'))).toBeInTheDocument()
    expect(screen.getByText(t('flows.failure.guide.oom.cause'))).toBeInTheDocument()
    expect(screen.getByText(t('flows.failure.guide.oom.fix'))).toBeInTheDocument()
  })

  it('the log excerpt shows the cleaned error lines', () => {
    mount()
    const excerpt = screen.getByLabelText(t('flows.failure.excerpt'))
    expect(excerpt).toHaveTextContent('[ERROR] ERROR [runtime] KeyError')
    expect(excerpt).toHaveTextContent("KeyError: 'eval_f1_micro'")
    // tqdm leftovers and ANSI codes are not shown to the user.
    expect(excerpt.textContent).not.toContain('\u001b')
  })

  it('"Clone and fix" goes to the new training form with the source job; the logs tab opens', async () => {
    const { onShowLogs } = mount()
    const clone = screen.getByRole('link', { name: t('flows.failure.clone') })
    expect(clone).toHaveAttribute('href', '/app/runs/new?from=job-9')
    await userEvent.click(screen.getByRole('button', { name: t('flows.failure.allLogs') }))
    expect(onShowLogs).toHaveBeenCalled()
  })

  it('no clone is offered if training finished (the last step failed); an unknown code falls back to the general guide', () => {
    mount({ status: 'completed', errorCode: 'post_processing' })
    expect(screen.getByText(t('flows.failure.guide.post_processing.fix'))).toBeInTheDocument()
    expect(screen.queryByRole('link', { name: t('flows.failure.clone') })).toBeNull()
  })

  it('no clone link without write permission; an unknown code gets the general text', () => {
    mount({ canTrain: false, errorCode: 'yeni_kod' })
    expect(screen.queryByRole('link', { name: t('flows.failure.clone') })).toBeNull()
    expect(screen.getByText(t('flows.failure.guide.unknown.cause'))).toBeInTheDocument()
  })

  it('summary in the UI language; the error the script reported in a separate block, untranslated', async () => {
    // It used to be "Egitim calisma zamani hatasiyla sonlandi.", Turkish in the English
    // UI as well; the script's error was also buried in the same paragraph.
    mount({
      errorMessage: "KeyError: 'eval_f1_micro'",
      failure: {
        code: 'runtime',
        message: 'Egitim calisma zamani hatasiyla sonlandi.',
        detail: {},
        output: "KeyError: 'eval_f1_micro'",
      },
    })
    expect(screen.getByText(t('jobFailure.runtime'))).toBeInTheDocument()
    expect(screen.getByLabelText(t('jobFailure.outputLabel'))).toHaveTextContent(
      "KeyError: 'eval_f1_micro'",
    )
    await i18n.changeLanguage('tr')
    expect(
      await screen.findByText('Konteyner çalışma zamanı hatasıyla sonlandı.'),
    ).toBeInTheDocument()
    await i18n.changeLanguage('en')
  })

  it('on an old server without failure, error_message as is', () => {
    mount()
    expect(screen.getByText('Egitim calisma zamani hatasiyla sonlandi.')).toBeInTheDocument()
    expect(screen.queryByLabelText(t('jobFailure.outputLabel'))).toBeNull()
  })
})
