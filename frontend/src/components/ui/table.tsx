import { ChevronLeft, ChevronRight, ChevronsLeft, ChevronsRight } from 'lucide-react'
import { useEffect, useState, type ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import { useIsNarrow } from '@/hooks/useMediaQuery'
import { cn } from '@/lib/utils'
import { Button } from './primitives'
import { useUiStore } from '@/store/ui'

export interface Column<T> {
  key: string
  header: ReactNode
  cell: (row: T) => ReactNode
  align?: 'left' | 'right' | 'center'
  width?: string
  className?: string
  /**
   * Dar ekranda kart gorunumunde birincil satir olarak gosterilir
   * (etiketsiz, daha belirgin). Genellikle ad/baslik kolonu.
   */
  primary?: boolean
  /** Dar ekranda kart gorunumunde gizlenir. */
  hideOnMobile?: boolean
}

export function DataTable<T>({
  columns,
  rows,
  rowKey,
  onRowClick,
  empty,
  className,
  dense,
  selectedKeys,
}: {
  columns: Column<T>[]
  rows: T[]
  rowKey: (row: T) => string
  onRowClick?: (row: T) => void
  empty?: ReactNode
  className?: string
  dense?: boolean
  selectedKeys?: Set<string>
}) {
  const narrow = useIsNarrow()
  // Acik `dense` tabloya aittir; verilmemisse kullanicinin tercihi gecerli.
  const preferCompact = useUiStore((state) => state.density === 'compact')
  const compact = dense ?? preferCompact

  if (rows.length === 0 && empty) return <>{empty}</>

  const mobileColumns = columns.filter((column) => !column.hideOnMobile)
  const primary = columns.find((column) => column.primary) ?? columns[0]

  // Dar ekran: her satir bir karta doner. Yatay kaydirmali bir tablo
  // telefonda okunmaz; kolon basliklari gorus alanindan cikar.
  if (narrow) {
    return (
      <ul className={cn('divide-y divide-line/60', className)}>
        {rows.map((row) => {
          const key = rowKey(row)
          return (
            <li
              key={key}
              onClick={onRowClick ? () => onRowClick(row) : undefined}
              className={cn(
                'space-y-1.5 px-4 py-3',
                onRowClick && 'cursor-pointer active:bg-surface-raised',
                selectedKeys?.has(key) && 'bg-signal/5',
              )}
            >
              {primary && <div className="text-sm text-ink">{primary.cell(row)}</div>}
              <dl className="grid grid-cols-2 gap-x-3 gap-y-1">
                {mobileColumns
                  .filter((column) => column.key !== primary?.key)
                  .map((column) => (
                    <div key={column.key} className="min-w-0">
                      <dt className="label-caps">{column.header}</dt>
                      <dd className="truncate text-xs text-ink-muted">{column.cell(row)}</dd>
                    </div>
                  ))}
              </dl>
            </li>
          )
        })}
      </ul>
    )
  }

  return (
    <div className={cn('overflow-x-auto', className)}>
      <table className="w-full min-w-full text-sm">
        <thead>
          <tr className="border-b border-line">
            {columns.map((column) => (
              <th
                key={column.key}
                scope="col"
                style={column.width ? { width: column.width } : undefined}
                className={cn(
                  'label-caps sticky top-0 z-10 bg-surface px-3 py-2 text-left font-medium',
                  column.align === 'right' && 'text-right',
                  column.align === 'center' && 'text-center',
                )}
              >
                {column.header}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => {
            const key = rowKey(row)
            const selected = selectedKeys?.has(key)
            return (
              <tr
                key={key}
                onClick={onRowClick ? () => onRowClick(row) : undefined}
                className={cn(
                  'border-b border-line/60 transition-colors last:border-0',
                  onRowClick && 'cursor-pointer hover:bg-surface-raised',
                  selected && 'bg-signal/5',
                )}
              >
                {columns.map((column) => (
                  <td
                    key={column.key}
                    className={cn(
                      'px-3 text-ink-muted',
                      compact ? 'py-1.5' : 'py-2.5',
                      column.align === 'right' && 'text-right',
                      column.align === 'center' && 'text-center',
                      column.className,
                    )}
                  >
                    {column.cell(row)}
                  </td>
                ))}
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}

export const PAGE_SIZES = [10, 25, 50, 100] as const

/**
 * Sayfalama.
 *
 * Toplam kayit sayisi sayfa boyutundan kucukse hicbir sey gosterilmez:
 * tek sayfalik bir listenin altinda "1 / 1" yazmak gurultudur.
 *
 * Sayfa boyutu degistiginde konum sifirlanir; aksi halde kullanici 4.
 * sayfadayken boyutu buyutunce bos bir sayfada kalirdi.
 */
export function Pagination({
  total,
  limit,
  offset,
  onChange,
  onLimitChange,
  className,
}: {
  total: number
  limit: number
  offset: number
  onChange: (offset: number) => void
  onLimitChange?: (limit: number) => void
  className?: string
}) {
  const { t } = useTranslation()
  const page = Math.floor(offset / limit) + 1
  const pages = Math.max(1, Math.ceil(total / limit))
  const from = total === 0 ? 0 : offset + 1
  const to = Math.min(offset + limit, total)

  if (total <= Math.min(...PAGE_SIZES) && !onLimitChange) return null
  if (total <= limit && pages <= 1 && !onLimitChange) return null

  return (
    <nav
      aria-label={t('app.page')}
      className={cn(
        'flex flex-wrap items-center justify-between gap-2 border-t border-line px-3 py-2',
        className,
      )}
    >
      <p className="text-xs text-ink-faint">
        <span className="font-mono text-ink-muted">
          {from}–{to}
        </span>{' '}
        / <span className="font-mono text-ink-muted">{total}</span>
      </p>

      <div className="flex items-center gap-1">
        {onLimitChange && total > Math.min(...PAGE_SIZES) && (
          <select
            aria-label={t('app.page')}
            value={limit}
            onChange={(event) => {
              onLimitChange(Number(event.target.value))
              onChange(0)
            }}
            className="mr-1 rounded-panel border border-line bg-surface-sunken px-2 py-1 text-xs text-ink-muted transition-colors hover:border-line-strong focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-signal/30"
          >
            {PAGE_SIZES.map((size) => (
              <option key={size} value={size}>
                {size}
              </option>
            ))}
          </select>
        )}
        <Button
          size="sm"
          variant="ghost"
          disabled={page <= 1}
          onClick={() => onChange(0)}
          // Ilk/son sayfa dugmeleri eskiden "Onceki"/"Ileri" adini tasiyordu:
          // ekran okuyucu ikisini ayirt edemiyor, "Ileri" son sayfaya atlatiyordu.
          aria-label={t('app.firstPage')}
          className="hidden sm:inline-flex"
        >
          <ChevronsLeft className="h-3.5 w-3.5" />
        </Button>
        <Button
          size="sm"
          variant="ghost"
          disabled={page <= 1}
          onClick={() => onChange(Math.max(0, offset - limit))}
          aria-label={t('app.previous')}
        >
          <ChevronLeft className="h-3.5 w-3.5" />
        </Button>
        <span className="min-w-18 text-center font-mono text-xs text-ink-muted">
          {page} {t('app.of')} {pages}
        </span>
        <Button
          size="sm"
          variant="ghost"
          disabled={page >= pages}
          onClick={() => onChange(offset + limit)}
          aria-label={t('app.next')}
        >
          <ChevronRight className="h-3.5 w-3.5" />
        </Button>
        <Button
          size="sm"
          variant="ghost"
          disabled={page >= pages}
          onClick={() => onChange((pages - 1) * limit)}
          aria-label={t('app.lastPage')}
          className="hidden sm:inline-flex"
        >
          <ChevronsRight className="h-3.5 w-3.5" />
        </Button>
      </div>
    </nav>
  )
}

/**
 * Sunucu sayfalamasi olmayan listeler icin istemci tarafi dilimleme.
 * Uzun bir diziyi DOM'a bir kerede basmak hem yavas hem okunaksizdir.
 */
export function usePagedRows<T>(rows: T[], initialLimit = 25) {
  const [limit, setLimit] = useState(initialLimit)
  const [offset, setOffset] = useState(0)

  // Liste kisalinca (filtre uygulaninca) bos sayfada kalinmaz.
  useEffect(() => {
    if (offset >= rows.length) setOffset(0)
  }, [offset, rows.length])

  return {
    paged: rows.slice(offset, offset + limit),
    pagination: {
      total: rows.length,
      limit,
      offset,
      onChange: setOffset,
      onLimitChange: setLimit,
    },
  }
}

export function Tabs({
  tabs,
  active,
  onChange,
  className,
  secondary,
  moreLabel,
}: {
  tabs: Array<{ key: string; label: ReactNode; badge?: ReactNode }>
  active: string
  onChange: (key: string) => void
  className?: string
  /**
   * Ikincil sekmeler bir tik derinde durur (asamali acim). Etkin sekme
   * ikincil gruptaysa grup kendiliginden acik gelir: derin baglantiyla
   * gelen kullanici aradigi sekmeyi gizli bulmamali.
   */
  secondary?: Array<{ key: string; label: ReactNode; badge?: ReactNode }>
  moreLabel?: ReactNode
}) {
  const activeIsSecondary = Boolean(secondary?.some((tab) => tab.key === active))
  const [expanded, setExpanded] = useState(activeIsSecondary)
  const showSecondary = expanded || activeIsSecondary

  function button(tab: { key: string; label: ReactNode; badge?: ReactNode }, muted = false) {
    return (
      <button
        key={tab.key}
        role="tab"
        aria-selected={active === tab.key}
        onClick={() => onChange(tab.key)}
        className={cn(
          '-mb-px flex items-center gap-1.5 border-b-2 px-3 py-2 text-xs font-medium transition-colors',
          active === tab.key
            ? 'border-signal text-ink'
            : cn('border-transparent hover:text-ink', muted ? 'text-ink-faint' : 'text-ink-muted'),
        )}
      >
        {tab.label}
        {tab.badge}
      </button>
    )
  }

  return (
    <div className={cn('flex flex-wrap gap-1 border-b border-line', className)} role="tablist">
      {tabs.map((tab) => button(tab))}
      {secondary && secondary.length > 0 && (
        <>
          <button
            type="button"
            aria-expanded={showSecondary}
            onClick={() => setExpanded((value) => !value)}
            className="-mb-px border-b-2 border-transparent px-3 py-2 text-xs font-medium text-ink-faint hover:text-ink"
          >
            {moreLabel ?? '…'} {showSecondary ? '‹' : '›'}
          </button>
          {showSecondary && secondary.map((tab) => button(tab, true))}
        </>
      )}
    </div>
  )
}

export function KeyValue({
  items,
  className,
  columns = 2,
}: {
  items: Array<{ label: ReactNode; value: ReactNode }>
  className?: string
  columns?: 1 | 2 | 3
}) {
  const grid = { 1: 'grid-cols-1', 2: 'sm:grid-cols-2', 3: 'sm:grid-cols-2 lg:grid-cols-3' }[
    columns
  ]
  return (
    <dl className={cn('grid gap-x-6 gap-y-3', grid, className)}>
      {items.map((item, index) => (
        <div key={index} className="min-w-0">
          <dt className="label-caps">{item.label}</dt>
          <dd className="mt-0.5 truncate text-sm text-ink">{item.value}</dd>
        </div>
      ))}
    </dl>
  )
}
