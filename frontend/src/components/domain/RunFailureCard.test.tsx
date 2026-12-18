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
      '\r                    \u001b[A[ERROR] HATA [runtime] KeyError: "metric_for_best_model \'eval_f1_micro\' not found"',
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

describe('Basarisiz kosu karti', () => {
  it('hata kodunu insan diliyle neden ve cozum olarak yazar', () => {
    mount({ errorCode: 'oom' })
    expect(screen.getByText(t('training.errorCodes.oom'))).toBeInTheDocument()
    expect(screen.getByText(t('flows.failure.guide.oom.cause'))).toBeInTheDocument()
    expect(screen.getByText(t('flows.failure.guide.oom.fix'))).toBeInTheDocument()
  })

  it('log alintisi temizlenmis hata satirlarini gosterir', () => {
    mount()
    const excerpt = screen.getByLabelText(t('flows.failure.excerpt'))
    expect(excerpt).toHaveTextContent('[ERROR] HATA [runtime] KeyError')
    expect(excerpt).toHaveTextContent("KeyError: 'eval_f1_micro'")
    // tqdm leftovers and ANSI codes are not shown to the user.
    expect(excerpt.textContent).not.toContain('\u001b')
  })

  it('"Klonla ve duzelt" yeni egitim formuna kaynak isle gider; loglar sekmesi acilir', async () => {
    const { onShowLogs } = mount()
    const clone = screen.getByRole('link', { name: t('flows.failure.clone') })
    expect(clone).toHaveAttribute('href', '/app/runs/new?from=job-9')
    await userEvent.click(screen.getByRole('button', { name: t('flows.failure.allLogs') }))
    expect(onShowLogs).toHaveBeenCalled()
  })

  it('egitim bittiyse (son islem dustuyse) klon onerilmez; bilinmeyen kod genel rehbere duser', () => {
    mount({ status: 'completed', errorCode: 'post_processing' })
    expect(screen.getByText(t('flows.failure.guide.post_processing.fix'))).toBeInTheDocument()
    expect(screen.queryByRole('link', { name: t('flows.failure.clone') })).toBeNull()
  })

  it('yazma yetkisi yoksa klon baglantisi yok; bilinmeyen kod genel metin', () => {
    mount({ canTrain: false, errorCode: 'yeni_kod' })
    expect(screen.queryByRole('link', { name: t('flows.failure.clone') })).toBeNull()
    expect(screen.getByText(t('flows.failure.guide.unknown.cause'))).toBeInTheDocument()
  })

  it('ozet arayuz dilinde; betigin bildirdigi hata ayri blokta, cevrilmeden', async () => {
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

  it('failure tasimayan eski sunucuda error_message oldugu gibi', () => {
    mount()
    expect(screen.getByText('Egitim calisma zamani hatasiyla sonlandi.')).toBeInTheDocument()
    expect(screen.queryByLabelText(t('jobFailure.outputLabel'))).toBeNull()
  })
})
