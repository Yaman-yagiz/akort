import { ArrowLeft, SearchX } from 'lucide-react'
import { useTranslation } from 'react-i18next'
import { Link, useInRouterContext, useLocation } from 'react-router-dom'
import { activeNavTarget, flattenNav } from '@/components/layout/navigation'
import { EmptyState, ErrorState } from '@/components/ui'
import { ApiError } from '@/lib/api'

/**
 * Istek "kayit yok" anlamina mi geliyor?
 *
 * 404'un yani sira, yol parametresi gecersiz oldugunda (ornegin
 * `/app/runs/not-a-uuid`) sunucu 422 doner ve hata konumu `["path",
 * "job_id"]` olur. Kullanici icin ikisi aynidir: bu adreste bir kayit yok.
 * Eskiden 422 "Beklenmeyen bir hata" + "Tekrar dene" gosteriyordu; tekrar
 * denemek ise hicbir zaman yaramaz.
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
 * Bulunamayan kaydin ait oldugu listeye donus baglantisi. Hedef menudeki
 * en uzun eslesen rotadir (`/app/runs/x` -> Egitimler); zaten listenin
 * kendisindeysek panele doner.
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
 * Bir sayfanin ANA kaydi yuklenemediginde gosterilir.
 *
 * Ayrinti sayfalari `if (isLoading || !kayit) return <Yukleniyor/>` kalibini
 * kullaniyordu: istek 404 ya da ag hatasiyla dusunce kayit hic gelmez ve
 * kullanici SONSUZA KADAR donen bir iskelet gorurdu. Hata, yuklenmekten
 * once denetlenir ve adiyla soylenir.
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
   * Hata sayfanin YERINE gosteriliyorsa (detay sayfasi, kayit yuklenemedi)
   * baslik `h1` olur; aksi halde sayfada hic baslik kalmiyordu (erisilebilirlik).
   * Liste sayfalarinda kendi basliklari oldugu icin varsayilan kapali.
   */
  asPage?: boolean
}) {
  const { t } = useTranslation()
  const inRouter = useInRouterContext()

  // Olmayan kayit bir hata degil, bir durumdur: tekrar dene yerine listeye
  // donus sunulur.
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
  // Yetkisiz bir kayit icin tekrar denemek ise yaramaz.
  const retryable = status !== 403
  // 422'de sunucu metni basligi tekrarlar; yalnizca baslik yeter. 5xx'te
  // mesaj yerellestirilmis genel metin olabilir (internal_error): baslikla
  // ayniysa ikinci kez yazilmaz.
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
