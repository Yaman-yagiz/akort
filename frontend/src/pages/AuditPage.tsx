import { Download, ScrollText } from 'lucide-react'
import { useMemo, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { PageBody, PageHeader } from '@/components/layout/AppShell'
import {
  Alert,
  Badge,
  Button,
  Code,
  EmptyState,
  Input,
  LoadingPanel,
  Panel,
  Select,
  toast,
} from '@/components/ui'
import { Column, DataTable, Pagination } from '@/components/ui/table'
import { useAuditFacets, useAuditLogs } from '@/hooks/queries'
import { ApiError, api } from '@/lib/api'
import { formatDateTime, shortId } from '@/lib/format'
import { useAuthStore } from '@/store/auth'
import type { AuditLogEntry } from '@/lib/types'

/**
 * Denetim kaydi goruntuleyici.
 *
 * Sayfalama SUNUCU tarafindadir: `limit`/`offset` sorgu anahtarinin
 * parcasidir, dolayisiyla her sayfa degisimi yeni bir istek atar. Tum
 * kayitlari cekip istemcide dilimlemek, kaydin buyudugu her kurulumda
 * tarayiciyi kilitlerdi.
 *
 * Filtre secenekleri de sunucudan gelir (`/audit-logs/facets`); burada
 * elle tutulan bir kopya `AuditAction` ile kacinilmaz olarak ayrisiyordu.
 */
export default function AuditPage() {
  const { t } = useTranslation()
  // Denetim kaydi `audit:read` (yonetici, guvenlik denetcisi).
  const isAdmin = useAuthStore((state) => state.can('audit:read', null))
  const [action, setAction] = useState('')
  const [objectType, setObjectType] = useState('')
  const [result, setResult] = useState('')
  const [search, setSearch] = useState('')
  const [since, setSince] = useState('')
  const [until, setUntil] = useState('')
  const [offset, setOffset] = useState(0)
  const [limit, setLimit] = useState(50)

  const { data: facets } = useAuditFacets(isAdmin)
  const { data, isLoading, isFetching, error } = useAuditLogs(
    {
      action: action || undefined,
      object_type: objectType || undefined,
      result: result || undefined,
      search: search || undefined,
      // <input type="datetime-local"> yerel saat verir; sunucu UTC bekler.
      since: since ? new Date(since).toISOString() : undefined,
      until: until ? new Date(until).toISOString() : undefined,
      limit,
      offset,
    },
    isAdmin,
  )

  const [exporting, setExporting] = useState<'jsonl' | 'csv' | null>(null)

  /**
   * Denetim kaydini disari alir (arsiv, SIEM). Islem, tarih araligi
   * filtreleri uygulanir; disa aktarimin kendisi de kayda gecer.
   */
  async function exportLogs(format: 'jsonl' | 'csv') {
    setExporting(format)
    try {
      const body = await api.get<string>('/v1/audit-logs/export', {
        format,
        action: action || undefined,
        since: since ? new Date(since).toISOString() : undefined,
        until: until ? new Date(until).toISOString() : undefined,
      })
      const blob = new Blob([body], {
        type: format === 'csv' ? 'text/csv;charset=utf-8' : 'application/x-ndjson',
      })
      const url = URL.createObjectURL(blob)
      const link = document.createElement('a')
      link.href = url
      link.download = `audit-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, '')}.${format}`
      link.click()
      URL.revokeObjectURL(url)
      toast('ok', t('enterprise.audit.exported'))
    } catch (exception) {
      toast('danger', exception instanceof ApiError ? exception.message : t('errors.unknown'))
    } finally {
      setExporting(null)
    }
  }

  /** `auth.login` -> "Giris". Ceviri yoksa ham deger gosterilir. */
  const actionLabel = (value: string) => {
    const key = `audit.actions.${value}`
    const label = t(key as never)
    return label === key ? value : label
  }
  const objectLabel = (value: string) => {
    const key = `audit.objectTypes.${value}`
    const label = t(key as never)
    return label === key ? value : label
  }

  /** Islemler alan adina gore gruplanir; 38 secenegi duz liste okunmaz. */
  const grouped = useMemo(() => {
    const groups = new Map<string, Array<{ value: string; count: number }>>()
    for (const item of facets?.actions ?? []) {
      const bucket = groups.get(item.group) ?? []
      bucket.push({ value: item.value, count: item.count })
      groups.set(item.group, bucket)
    }
    return [...groups.entries()]
  }, [facets])

  const reset = (apply: () => void) => {
    apply()
    setOffset(0)
  }

  if (!isAdmin) {
    return (
      <PageBody>
        <Panel>
          {/* Sayfanin yerine gosterilir: basligi h1'dir (eskiden sayfada h1 yoktu). */}
          <EmptyState
            titleAs="h1"
            title={t('app.unauthorizedTitle')}
            description={t('app.unauthorizedBody')}
          />
        </Panel>
      </PageBody>
    )
  }

  const columns: Column<AuditLogEntry>[] = [
    {
      key: 'ts',
      header: t('audit.timestamp'),
      cell: (row) => <span className="font-mono text-2xs">{formatDateTime(row.ts)}</span>,
    },
    {
      key: 'action',
      header: t('audit.action'),
      primary: true,
      cell: (row) => (
        <span className="flex flex-col">
          <span className="text-ink">{actionLabel(row.action)}</span>
          <Code className="text-2xs text-ink-faint">{row.action}</Code>
        </span>
      ),
    },
    { key: 'actor', header: t('audit.actor'), cell: (row) => row.actor_email ?? '—' },
    {
      key: 'object',
      header: t('audit.object'),
      cell: (row) =>
        row.object_type ? (
          <span className="flex flex-col">
            <span>{objectLabel(row.object_type)}</span>
            <span className="font-mono text-2xs text-ink-faint">{shortId(row.object_id, 8)}</span>
          </span>
        ) : (
          '—'
        ),
    },
    {
      key: 'result',
      header: t('audit.result'),
      cell: (row) => (
        <Badge tone={row.result === 'success' ? 'ok' : row.result === 'denied' ? 'warn' : 'danger'}>
          {t(`audit.results.${row.result}`)}
        </Badge>
      ),
    },
    {
      key: 'ip',
      header: t('audit.ip'),
      hideOnMobile: true,
      cell: (row) => <span className="font-mono text-2xs">{row.ip ?? '—'}</span>,
    },
    {
      key: 'detail',
      header: t('audit.detail'),
      hideOnMobile: true,
      cell: (row) => (
        <span className="line-clamp-1 max-w-xs font-mono text-2xs text-ink-faint">
          {Object.keys(row.detail).length > 0 ? JSON.stringify(row.detail) : '—'}
        </span>
      ),
    },
  ]

  return (
    <>
      <PageHeader
        title={t('audit.title')}
        description={t('audit.subtitle')}
        actions={
          <>
            {(['jsonl', 'csv'] as const).map((format) => (
              <Button
                key={format}
                size="sm"
                variant="secondary"
                loading={exporting === format}
                disabled={exporting !== null}
                title={t('enterprise.audit.exportHint')}
                onClick={() => void exportLogs(format)}
              >
                <Download className="h-3.5 w-3.5" />
                {format.toUpperCase()}
              </Button>
            ))}
          </>
        }
      />
      <PageBody className="space-y-4">
        <div className="flex flex-wrap items-end gap-2">
          <label className="flex flex-col gap-1">
            <span className="label-caps">{t('audit.action')}</span>
            <Select
              value={action}
              onChange={(event) => reset(() => setAction(event.target.value))}
              className="h-9 w-64"
              aria-label={t('audit.action')}
            >
              <option value="">{t('audit.allActions')}</option>
              {grouped.map(([group, items]) => (
                <optgroup
                  key={group}
                  label={t(`audit.actionGroups.${group}` as never, { defaultValue: group })}
                >
                  {items.map((item) => (
                    <option key={item.value} value={item.value}>
                      {actionLabel(item.value)}
                      {item.count > 0 ? ` (${item.count})` : ''}
                    </option>
                  ))}
                </optgroup>
              ))}
            </Select>
          </label>

          <label className="flex flex-col gap-1">
            <span className="label-caps">{t('audit.objectType')}</span>
            <Select
              value={objectType}
              onChange={(event) => reset(() => setObjectType(event.target.value))}
              className="h-9 w-52"
              aria-label={t('audit.objectType')}
            >
              <option value="">{t('audit.allObjects')}</option>
              {(facets?.object_types ?? []).map((item) => (
                <option key={item.value} value={item.value}>
                  {objectLabel(item.value)} ({item.count})
                </option>
              ))}
            </Select>
          </label>

          <label className="flex flex-col gap-1">
            <span className="label-caps">{t('audit.result')}</span>
            <Select
              value={result}
              onChange={(event) => reset(() => setResult(event.target.value))}
              className="h-9 w-40"
              aria-label={t('audit.result')}
            >
              <option value="">{t('app.all')}</option>
              {(['success', 'denied', 'error'] as const).map((value) => (
                <option key={value} value={value}>
                  {t(`audit.results.${value}`)}
                </option>
              ))}
            </Select>
          </label>

          <label className="flex flex-col gap-1">
            <span className="label-caps">{t('audit.actor')}</span>
            <Input
              value={search}
              onChange={(event) => reset(() => setSearch(event.target.value))}
              placeholder="admin@..."
              className="h-9 w-52"
            />
          </label>

          <label className="flex flex-col gap-1">
            <span className="label-caps">{t('audit.since')}</span>
            <Input
              type="datetime-local"
              value={since}
              onChange={(event) => reset(() => setSince(event.target.value))}
              className="h-9 w-52"
            />
          </label>

          <label className="flex flex-col gap-1">
            <span className="label-caps">{t('audit.until')}</span>
            <Input
              type="datetime-local"
              value={until}
              onChange={(event) => reset(() => setUntil(event.target.value))}
              className="h-9 w-52"
            />
          </label>

          <Button
            size="sm"
            variant="ghost"
            className="h-9"
            onClick={() =>
              reset(() => {
                setAction('')
                setObjectType('')
                setResult('')
                setSearch('')
                setSince('')
                setUntil('')
              })
            }
          >
            {t('app.clear')}
          </Button>
        </div>

        {isLoading && <LoadingPanel rows={8} />}
        {/* Eskiden HER hata (gecersiz tarih 422, sunucu 500, ag) "yetkiniz yok"
            diye yaziliyordu; yetki reddi yalnizca 403'tur. */}
        {error && (
          <Alert tone="danger">
            {error instanceof ApiError && error.status === 403
              ? t('errors.forbidden')
              : error instanceof ApiError
                ? error.message
                : t('errors.network')}
          </Alert>
        )}

        {data && (
          <Panel>
            {/* Sayfa degisirken eski satirlar yerinde kalir, yalnizca
                soluklasir: tablo her tiklamada iskelet gorunume dusmez. */}
            <div className={isFetching ? 'opacity-60 transition-opacity' : undefined}>
              <DataTable
                dense
                columns={columns}
                rows={data.items}
                rowKey={(row) => row.id}
                empty={
                  <EmptyState
                    icon={ScrollText}
                    title={t('audit.emptyTitle')}
                    description={t('audit.emptyBody')}
                  />
                }
              />
            </div>
            <Pagination
              total={data.total}
              limit={limit}
              offset={offset}
              onChange={setOffset}
              onLimitChange={setLimit}
            />
          </Panel>
        )}
      </PageBody>
    </>
  )
}
