import { ArrowLeft, SearchX } from 'lucide-react'
import { useTranslation } from 'react-i18next'
import { Link, useInRouterContext, useLocation } from 'react-router-dom'
import { activeNavTarget, flattenNav } from '@/components/layout/navigation'
import { EmptyState, ErrorState } from '@/components/ui'
import { ApiError } from '@/lib/api'

/**
 * Does the request mean "no such record"?
 *
 * Besides 404, when a path parameter is invalid (e.g.
 * `/app/runs/not-a-uuid`) the server returns 422 and the error location is
 * `["path", "job_id"]`. For the user both are the same: there is no record at
 * this address. 422 used to show "Beklenmeyen bir hata" + "Tekrar dene";
 * retrying never helps.
 */
function isNotFoundError(error: unknown): boolean {
  if (!(error instanceof ApiError)) return false
  if (error.status === 404) return true
  if (error.status !== 422) return false
  const errors = error.detail?.errors
  if (!Array.isArray(errors)) return false
  return errors.some((item: unknown) => {
    const loc = (item as { loc?: unknown } | null)?.loc
    return Array.isArray(loc) && loc[0] === 'path'
  })
}

/**
 * Link back to the list the missing record belongs to. The target is the
 * longest matching route in the menu (`/app/runs/x` -> Trainings); if we are
 * already on the list itself it goes back to the dashboard.
 */
function BackToList() {
  const { t } = useTranslation()
  const { pathname } = useLocation()
  const current = pathname.replace(/\/+$/, '')
  const target = activeNavTarget(current)
  const item = flattenNav().find((entry) => entry.to === target)
  let to: string
  let label: string
  if (item && item.to !== current) {
    to = item.to
    label = t('errors.backTo', { page: t(item.labelKey as never) })
  } else if (current !== '/app') {
    to = '/app'
    label = t('notFound.toDashboard')
  } else {
    return null
  }
  return (
    <Link
      to={to}
      className="inline-flex h-8 items-center gap-2 rounded-panel border border-line bg-surface-raised px-3 text-xs font-medium text-ink transition-colors hover:border-line-strong focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-signal/40"
    >
      <ArrowLeft className="h-3.5 w-3.5" aria-hidden />
      {label}
    </Link>
  )
}

/**
 * Shown when a page's MAIN record cannot be loaded.
 *
 * Detail pages used the `if (isLoading || !record) return <Loading/>` pattern:
 * when the request failed with a 404 or a network error the record never
 * arrived and the user saw a skeleton spinning FOREVER. The error is checked
 * before loading and named.
 */
export function PageError({
  error,
  onRetry,
  className,
  asPage = false,
}: {
  error: unknown
  onRetry?: () => void
  className?: string
  /**
   * If the error is shown INSTEAD of the page (detail page, record could not be
   * loaded) the title becomes an `h1`; otherwise the page had no heading at all
   * (accessibility). Off by default since list pages have their own headings.
   */
  asPage?: boolean
}) {
  const { t } = useTranslation()
  const inRouter = useInRouterContext()

  // A missing record is a state, not an error: instead of retry, going back to
  // the list is offered.
  if (isNotFoundError(error)) {
    return (
      <EmptyState
        className={className}
        icon={SearchX}
        titleAs={asPage ? 'h1' : 'p'}
        title={t('errors.not_found')}
        description={t('errors.notFoundHint')}
        action={inRouter ? <BackToList /> : undefined}
      />
    )
  }

  const status = error instanceof ApiError ? error.status : 0
  const title =
    status === 403
      ? t('errors.forbidden')
      : status === 0
        ? t('errors.network')
        : status === 422
          ? t('errors.validation_error')
          : t('errors.unknown')
  // Retrying does not help for a record without permission.
  const retryable = status !== 403
  // On 422 the server text repeats the title; the title alone is enough. On 5xx
  // the message may be the localized generic text (internal_error): if it is the
  // same as the title it is not written twice.
  const description =
    error instanceof ApiError && status !== 422 && error.message !== title
      ? error.message
      : undefined
  return (
    <ErrorState
      className={className}
      titleAs={asPage ? 'h1' : 'p'}
      title={title}
      description={description}
      onRetry={retryable ? onRetry : undefined}
      retryLabel={t('app.retry')}
    />
  )
}
