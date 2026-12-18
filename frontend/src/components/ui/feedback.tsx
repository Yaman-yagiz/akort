import { AlertTriangle, CheckCircle2, Info, Inbox, ShieldAlert, XCircle } from 'lucide-react'
import { useEffect, useId, useRef, type ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import { create } from 'zustand'
import { cn } from '@/lib/utils'
import { Button, Panel, Skeleton } from './primitives'

/* --------------------------------- Alert ---------------------------------- */

const alertTones = {
  info: { icon: Info, cls: 'border-info/35 bg-info/8 text-info' },
  ok: { icon: CheckCircle2, cls: 'border-ok/35 bg-ok/8 text-ok' },
  warn: { icon: AlertTriangle, cls: 'border-warn/35 bg-warn/8 text-warn' },
  danger: { icon: XCircle, cls: 'border-danger/35 bg-danger/8 text-danger' },
  security: { icon: ShieldAlert, cls: 'border-signal/35 bg-signal/8 text-signal' },
} as const

export function Alert({
  tone = 'info',
  title,
  children,
  actions,
  className,
}: {
  tone?: keyof typeof alertTones
  title?: ReactNode
  children?: ReactNode
  actions?: ReactNode
  className?: string
}) {
  const { icon: Icon, cls } = alertTones[tone]
  return (
    <div className={cn('flex gap-3 rounded-panel border p-3', cls, className)} role="alert">
      <Icon className="mt-0.5 h-4 w-4 shrink-0" aria-hidden />
      <div className="min-w-0 flex-1 space-y-1">
        {title && <p className="text-xs font-semibold">{title}</p>}
        {children && <div className="text-xs leading-relaxed text-ink-muted">{children}</div>}
        {actions && <div className="flex flex-wrap gap-2 pt-1">{actions}</div>}
      </div>
    </div>
  )
}

/* ------------------------------ Empty / Error ----------------------------- */

export function EmptyState({
  title,
  description,
  action,
  icon: Icon = Inbox,
  className,
  titleAs: Title = 'p',
}: {
  title: ReactNode
  description?: ReactNode
  action?: ReactNode
  icon?: typeof Inbox
  className?: string
  /** `h1` if the state is shown INSTEAD OF the page (it becomes the page title). */
  titleAs?: 'p' | 'h1' | 'h2'
}) {
  return (
    <div
      className={cn(
        'flex flex-col items-center justify-center gap-3 px-6 py-14 text-center',
        className,
      )}
    >
      <div className="rounded-full border border-line bg-surface-raised p-3">
        <Icon className="h-5 w-5 text-ink-faint" aria-hidden />
      </div>
      <div className="space-y-1">
        <Title className="text-sm font-medium text-ink">{title}</Title>
        {description && <p className="max-w-md text-xs text-ink-muted">{description}</p>}
      </div>
      {action}
    </div>
  )
}

export function ErrorState({
  title,
  description,
  onRetry,
  retryLabel,
  className,
  titleAs: Title = 'p',
}: {
  title: ReactNode
  description?: ReactNode
  onRetry?: () => void
  retryLabel: string
  className?: string
  titleAs?: 'p' | 'h1' | 'h2'
}) {
  return (
    <div className={cn('flex flex-col items-center gap-3 px-6 py-12 text-center', className)}>
      <div className="rounded-full border border-danger/30 bg-danger/10 p-3">
        <XCircle className="h-5 w-5 text-danger" aria-hidden />
      </div>
      <div className="space-y-1">
        <Title className="text-sm font-medium text-ink">{title}</Title>
        {description && <p className="max-w-md text-xs text-ink-muted">{description}</p>}
      </div>
      {onRetry && (
        <Button size="sm" variant="secondary" onClick={onRetry}>
          {retryLabel}
        </Button>
      )}
    </div>
  )
}

export function LoadingPanel({ rows = 4, className }: { rows?: number; className?: string }) {
  return (
    <Panel className={cn('p-4', className)} aria-busy="true">
      <div className="space-y-3">
        <Skeleton className="h-5 w-40" />
        {Array.from({ length: rows }).map((_, index) => (
          <Skeleton key={index} className={index % 3 === 0 ? 'h-4 w-full' : 'h-4 w-3/4'} />
        ))}
      </div>
    </Panel>
  )
}

/* --------------------------------- Toasts --------------------------------- */

export type ToastTone = 'info' | 'ok' | 'warn' | 'danger'

interface ToastItem {
  id: string
  tone: ToastTone
  title: string
  description?: string
}

interface ToastState {
  toasts: ToastItem[]
  push: (toast: Omit<ToastItem, 'id'>) => void
  dismiss: (id: string) => void
}

export const useToastStore = create<ToastState>((set) => ({
  toasts: [],
  push(toast) {
    const id = Math.random().toString(36).slice(2)
    set((state) => ({ toasts: [...state.toasts, { ...toast, id }] }))
    setTimeout(() => set((state) => ({ toasts: state.toasts.filter((t) => t.id !== id) })), 6000)
  },
  dismiss(id) {
    set((state) => ({ toasts: state.toasts.filter((t) => t.id !== id) }))
  },
}))

export function toast(tone: ToastTone, title: string, description?: string): void {
  useToastStore.getState().push({ tone, title, description })
}

export function ToastViewport() {
  const { t } = useTranslation()
  const toasts = useToastStore((state) => state.toasts)
  const dismiss = useToastStore((state) => state.dismiss)
  return (
    <div
      className="pointer-events-none fixed bottom-4 right-4 z-50 flex w-full max-w-sm flex-col gap-2"
      aria-live="polite"
    >
      {toasts.map((item) => (
        <div
          key={item.id}
          className={cn(
            'pointer-events-auto animate-fade-in rounded-panel border p-3 shadow-pop backdrop-blur-sm',
            alertTones[item.tone].cls,
            'bg-surface/95',
          )}
        >
          <div className="flex items-start gap-2">
            <p className="flex-1 text-xs font-semibold text-ink">{item.title}</p>
            <button
              onClick={() => dismiss(item.id)}
              className="text-ink-faint transition-colors hover:text-ink"
              aria-label={t('app.close')}
            >
              <XCircle className="h-3.5 w-3.5" />
            </button>
          </div>
          {item.description && <p className="mt-1 text-xs text-ink-muted">{item.description}</p>}
        </div>
      ))}
    </div>
  )
}

/* --------------------------------- Dialog --------------------------------- */

const FOCUSABLE =
  'a[href], button:not([disabled]), input:not([disabled]):not([type="hidden"]), ' +
  'select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])'

/**
 * Stack of open dialogs: ONLY the topmost one handles the keyboard (Tab, Escape).
 * In a nested dialog (e.g. a delete confirmation) Escape used to close both
 * at once and the outer dialog pulled focus to itself.
 */
const dialogStack: string[] = []

function focusables(root: HTMLElement): HTMLElement[] {
  // `offsetParent` is always null for fixed-position elements and in jsdom; visibility
  // is asked via the browser's own check (if any).
  return Array.from(root.querySelectorAll<HTMLElement>(FOCUSABLE)).filter(
    (element) =>
      !element.closest('[hidden], [inert], [aria-hidden="true"]') &&
      (typeof element.checkVisibility !== 'function' || element.checkVisibility()),
  )
}

export function Dialog({
  open,
  onClose,
  title,
  description,
  children,
  footer,
  size = 'md',
}: {
  open: boolean
  onClose: () => void
  title: ReactNode
  description?: ReactNode
  children?: ReactNode
  footer?: ReactNode
  size?: 'sm' | 'md' | 'lg' | 'xl'
}) {
  const { t } = useTranslation()
  const id = useId()
  const titleId = `${id}-title`
  const descriptionId = `${id}-description`
  const panelRef = useRef<HTMLDivElement>(null)
  const onCloseRef = useRef(onClose)
  onCloseRef.current = onClose

  // Accessibility: on open, focus moves inside, Tab cycles within the dialog,
  // on close focus returns to the element that opened it (WAI-ARIA modal pattern).
  useEffect(() => {
    if (!open) return
    const opener = document.activeElement instanceof HTMLElement ? document.activeElement : null
    dialogStack.push(id)
    const panel = panelRef.current
    if (panel) {
      const preferred =
        panel.querySelector<HTMLElement>('[autofocus]') ??
        focusables(panel).find((element) =>
          ['INPUT', 'TEXTAREA', 'SELECT'].includes(element.tagName),
        ) ??
        panel
      preferred.focus({ preventScroll: true })
    }
    const handler = (event: KeyboardEvent) => {
      if (dialogStack[dialogStack.length - 1] !== id) return
      if (event.key === 'Escape') {
        event.stopPropagation()
        onCloseRef.current()
        return
      }
      if (event.key !== 'Tab' || !panelRef.current) return
      const items = focusables(panelRef.current)
      if (items.length === 0) {
        event.preventDefault()
        panelRef.current.focus()
        return
      }
      const first = items[0]
      const last = items[items.length - 1]
      const active = document.activeElement
      if (event.shiftKey && (active === first || active === panelRef.current)) {
        event.preventDefault()
        last.focus()
      } else if (!event.shiftKey && active === last) {
        event.preventDefault()
        first.focus()
      } else if (!panelRef.current.contains(active)) {
        event.preventDefault()
        first.focus()
      }
    }
    document.addEventListener('keydown', handler)
    document.body.style.overflow = 'hidden'
    return () => {
      document.removeEventListener('keydown', handler)
      const index = dialogStack.lastIndexOf(id)
      if (index >= 0) dialogStack.splice(index, 1)
      if (dialogStack.length === 0) document.body.style.overflow = ''
      if (opener && document.contains(opener)) opener.focus({ preventScroll: true })
    }
  }, [open, id])

  if (!open) return null
  const width = { sm: 'max-w-sm', md: 'max-w-lg', lg: 'max-w-3xl', xl: 'max-w-5xl' }[size]

  return (
    <div className="fixed inset-0 z-40 flex items-start justify-center overflow-y-auto p-4 sm:p-8">
      <div className="fixed inset-0 bg-black/60 backdrop-blur-xs" onClick={onClose} aria-hidden />
      <div
        ref={panelRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        aria-describedby={description ? descriptionId : undefined}
        tabIndex={-1}
        className={cn(
          'relative z-10 w-full animate-fade-in rounded-card border border-line bg-surface shadow-pop focus:outline-hidden',
          width,
        )}
      >
        <header className="flex items-start justify-between gap-4 border-b border-line px-5 py-4">
          <div className="min-w-0">
            <h2 id={titleId} className="text-sm font-semibold text-ink">
              {title}
            </h2>
            {description && (
              <p id={descriptionId} className="mt-1 text-xs text-ink-muted">
                {description}
              </p>
            )}
          </div>
          <button
            onClick={onClose}
            className="rounded-sm p-1 text-ink-faint transition-colors hover:bg-surface-raised hover:text-ink"
            aria-label={t('app.close')}
          >
            <XCircle className="h-4 w-4" />
          </button>
        </header>
        {/* The inner scroll box would CLIP an open Select list. The list is now
            drawn into `document.body` with a portal, but the body still gets
            breathing room: the outer wrapper is already scrollable, so with
            long content the dialog grows and the page scrolls. */}
        {children && <div className="max-h-[78vh] overflow-y-auto px-5 py-4">{children}</div>}
        {footer && (
          <footer className="flex justify-end gap-2 border-t border-line px-5 py-3">
            {footer}
          </footer>
        )}
      </div>
    </div>
  )
}
