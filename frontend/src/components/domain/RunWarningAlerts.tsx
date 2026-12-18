import { useTranslation } from 'react-i18next'
import { Link } from 'react-router-dom'
import { Alert } from '@/components/ui/feedback'
import { translateCode } from '@/lib/serverText'
import type { JobEventEntry } from '@/lib/types'

/** Codes shown in the info tone; the others are warnings. */
const INFO_CODES = new Set(['auto_resumed'])

/**
 * Warnings on the run timeline: time limit risk (ETA measured), automatic
 * continuation when time runs out, or why it was not continued.
 *
 * Only the newest of each code is shown. A code without a translation is not shown:
 * a raw server code tells the user nothing.
 */
export function RunWarningAlerts({ events }: { events: JobEventEntry[] | undefined }) {
  const { t } = useTranslation()
  const latest = new Map<string, JobEventEntry>()
  for (const event of events ?? []) {
    const code = event.payload_json.code
    if (typeof code === 'string' && !latest.has(code)) latest.set(code, event)
  }
  const shown = [...latest.entries()]
    .map(([code, event]) => ({
      code,
      event,
      text: translateCode(['runWarnings'], code, event.payload_json),
    }))
    .filter((item): item is { code: string; event: JobEventEntry; text: string } =>
      Boolean(item.text),
    )
  if (shown.length === 0) return null
  return (
    <>
      {shown.map(({ code, event, text }) => {
        const resumeJob = event.payload_json.resume_job_id
        return (
          <Alert
            key={code}
            tone={INFO_CODES.has(code) ? 'info' : 'warn'}
            title={t(`runWarnings.titles.${code}` as never)}
            actions={
              typeof resumeJob === 'string' ? (
                <Link
                  to={`/app/runs/${resumeJob}`}
                  className="text-xs font-medium text-signal hover:underline"
                >
                  {t('runWarnings.openResumeJob')}
                </Link>
              ) : undefined
            }
          >
            {text}
          </Alert>
        )
      })}
    </>
  )
}
