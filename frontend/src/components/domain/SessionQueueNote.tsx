import { useTranslation } from 'react-i18next'
import type { InferenceSession } from '@/lib/types'

/**
 * Kuyruktaki oturum NEYI bekliyor: kacinci sirada ve onunde calisan is.
 * Canli: egitimden sonra acilan oturum 20 dk "kuyrukta" kaldi; nedeni
 * (onundeki birikmis isler) hicbir yerde yazmiyordu.
 */
export function SessionQueueNote({ session }: { session: InferenceSession }) {
  const { t } = useTranslation()
  const queue = session.queue
  if (session.status !== 'queued' || !queue) return null
  const running = queue.running
    .map((item) => {
      const kind = t(`inference.queue.kinds.${item.kind}` as never, {
        defaultValue: t('inference.queue.kinds.other'),
      })
      return item.label ? `${kind} «${item.label}»` : kind
    })
    .join(', ')
  return (
    <p className="text-2xs text-ink-muted" data-testid="session-queue">
      {queue.position === 0
        ? t('inference.queue.starting')
        : t('inference.queue.position', { position: queue.position })}
      {running && queue.position > 0 && <> · {t('inference.queue.behind', { running })}</>}
    </p>
  )
}
