import { useCallback, useEffect, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Link, useNavigate } from 'react-router-dom'
import { Button } from '@/components/ui'
import { demoRecordingKeys } from './demoApi'
import { resolveRoute, TOUR_STEPS } from './tourSteps'

const STATE_KEY = 'akort-demo-tour'
const OUTLINE = ['ring-2', 'ring-signal', 'ring-offset-2', 'ring-offset-canvas', 'rounded-panel']
export const INSTALL_URL = 'https://github.com/Yaman-yagiz/akort#quick-start'

interface TourState {
  open: boolean
  step: number
}

function readState(): TourState {
  try {
    const saved = JSON.parse(sessionStorage.getItem(STATE_KEY) ?? 'null') as TourState | null
    if (saved && typeof saved.step === 'number') return saved
  } catch {
    // A broken value starts the tour again.
  }
  return { open: true, step: 0 }
}

/** Outlines the first element a step points at and scrolls it into view. */
function useOutline(targets: string[], active: boolean, route: string) {
  useEffect(() => {
    if (!active) return
    let element: Element | null = null
    // The page renders after navigation; look again until it is there.
    const timer = window.setInterval(() => {
      for (const selector of targets) {
        element = document.querySelector(selector)
        if (element) break
      }
      if (!element) return
      window.clearInterval(timer)
      element.classList.add(...OUTLINE)
      element.scrollIntoView?.({ block: 'nearest', behavior: 'smooth' })
    }, 150)
    return () => {
      window.clearInterval(timer)
      element?.classList.remove(...OUTLINE)
    }
  }, [targets, active, route])
}

/**
 * The browser demo's frame: a badge that says what the demo is (recorded results,
 * nothing runs) and a step-by-step tour through the platform.
 */
export function DemoTour() {
  const { t } = useTranslation()
  const navigate = useNavigate()
  const [state, setState] = useState<TourState>(readState)
  const step = TOUR_STEPS[state.step]
  const route = resolveRoute(step.route, demoRecordingKeys())

  const update = useCallback((next: TourState) => {
    setState(next)
    sessionStorage.setItem(STATE_KEY, JSON.stringify(next))
  }, [])

  const go = useCallback(
    (index: number) => {
      const target = TOUR_STEPS[index]
      update({ open: true, step: index })
      navigate(resolveRoute(target.route, demoRecordingKeys()))
    },
    [navigate, update],
  )

  useOutline(step.targets, state.open, route)

  const notice = (
    <span>
      <strong className="text-ink">{t('demo.badge.title')}</strong> {t('demo.badge.body')}
    </span>
  )

  // One corner: the tour card says what the demo is; closed, a small note keeps saying it.
  // Below dialogs (z-40) and toasts (z-50): a refused action's message stays readable.
  if (!state.open) {
    return (
      <div className="fixed bottom-4 right-4 z-30 flex max-w-sm items-center gap-3 rounded-panel border border-line-strong bg-surface-raised px-4 py-2.5 text-xs text-ink-muted shadow-pop">
        {notice}
        <Button size="sm" variant="primary" onClick={() => go(state.step)}>
          {t('demo.tour.start')}
        </Button>
      </div>
    )
  }

  return (
    <section
      role="dialog"
      aria-label={t('demo.tour.label')}
      className="fixed bottom-4 right-4 z-30 w-[min(26rem,calc(100vw-2rem))] space-y-3 rounded-panel border border-line-strong bg-surface-raised p-4 text-sm text-ink shadow-pop"
    >
      <p className="border-b border-line pb-2 text-xs text-ink-muted">{notice}</p>
      <p className="label-caps text-ink-faint">
        {t('demo.tour.progress', { step: state.step + 1, total: TOUR_STEPS.length })}
      </p>
      <h2 className="text-base font-semibold">{t(`demo.tour.${step.id}.title`)}</h2>
      <p className="text-ink-muted">{t(`demo.tour.${step.id}.body`)}</p>
      <p className="text-xs">
        <Link className="text-signal hover:underline" to={`/app/docs/${step.guide}`}>
          {t('demo.tour.readGuide')}
        </Link>
        {' · '}
        <a className="text-signal hover:underline" href={INSTALL_URL}>
          {t('demo.tour.install')}
        </a>
      </p>
      <div className="flex items-center justify-between gap-2">
        <Button size="sm" variant="ghost" onClick={() => update({ ...state, open: false })}>
          {t('demo.tour.close')}
        </Button>
        <div className="flex gap-2">
          <Button size="sm" disabled={state.step === 0} onClick={() => go(state.step - 1)}>
            {t('demo.tour.back')}
          </Button>
          {state.step + 1 < TOUR_STEPS.length ? (
            <Button size="sm" variant="primary" onClick={() => go(state.step + 1)}>
              {t('demo.tour.next')}
            </Button>
          ) : (
            <Button size="sm" variant="primary" onClick={() => update({ open: false, step: 0 })}>
              {t('demo.tour.done')}
            </Button>
          )}
        </div>
      </div>
    </section>
  )
}
