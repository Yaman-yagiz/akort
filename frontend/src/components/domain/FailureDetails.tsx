import { useTranslation } from 'react-i18next'
import { failureOutput, failureSummary } from '@/lib/serverText'
import type { JobFailure } from '@/lib/types'

/**
 * RAW output of a failed job: the container's last lines, a stack trace or
 * the error reported by the script. It has nothing to do with the UI language
 * and is NOT TRANSLATED; so it is shown separately from the summary sentence,
 * in its own block and with `translate="no"` (so the browser translator does
 * not mangle the stack trace).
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
 * Summary of a failed job (in the UI language, from the server's error code)
 * and its raw output below it. The two used to be one paragraph: "Egitim calisma
 * zamani hatasiyla sonlandi. --- son cikti --- [INFO] ..." It showed in
 * Turkish in the English UI too.
 *
 * Without `failure` (old server) `errorMessage` is shown as it is.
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
