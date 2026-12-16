import { useTranslation } from 'react-i18next'
import { failureOutput, failureSummary } from '@/lib/serverText'
import type { JobFailure } from '@/lib/types'

/**
 * Basarisiz isin HAM ciktisi: konteynerin son satirlari, yigin izi ya da
 * betigin bildirdigi hata. Arayuz diliyle ilgisi yoktur ve CEVRILMEZ;
 * bu yuzden ozet cumlesinden ayri, kendi blogunda ve `translate="no"`
 * ile (tarayici cevirmeni yigin izini bozmasin) gosterilir.
 */
export function FailureOutput({ failure }: { failure: JobFailure | null | undefined }) {
  const { t } = useTranslation()
  const output = failureOutput(failure)
  if (!output) return null
  return (
    <figure data-testid="failure-output">
      <figcaption className="label-caps" title={t('jobFailure.outputHint')}>
        {t('jobFailure.outputLabel')}
      </figcaption>
      <pre
        translate="no"
        aria-label={t('jobFailure.outputLabel')}
        className="mt-1 max-h-64 overflow-auto whitespace-pre-wrap wrap-break-word rounded-panel border border-line bg-surface-sunken p-2 font-mono text-2xs leading-relaxed text-ink-muted"
      >
        {output}
      </pre>
    </figure>
  )
}

/**
 * Basarisiz isin ozeti (arayuz dilinde, sunucunun hata kodundan) ve
 * altinda ham ciktisi. Eskiden ikisi tek paragrafti: "Egitim calisma
 * zamani hatasiyla sonlandi. --- son cikti --- [INFO] ..." Ingilizce
 * arayuzde de Turkce gorunuyordu.
 *
 * `failure` yoksa (eski sunucu) `errorMessage` oldugu gibi gosterilir.
 */
export function FailureDetails({
  failure,
  errorMessage,
  summaryClassName = 'text-ink',
}: {
  failure: JobFailure | null | undefined
  errorMessage?: string | null
  summaryClassName?: string
}) {
  const summary = failureSummary(failure, errorMessage)
  if (!summary && !failureOutput(failure)) return null
  return (
    <div className="space-y-2" data-testid="failure-details">
      {summary && <p className={summaryClassName}>{summary}</p>}
      <FailureOutput failure={failure} />
    </div>
  )
}
