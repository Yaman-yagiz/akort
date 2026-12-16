import { useVirtualizer } from '@tanstack/react-virtual'
import { ArrowDownToLine, Search } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Button, Input, Select } from '@/components/ui'
import { matchesSearch, searchPattern, splitMatches } from '@/lib/highlight'
import { terminalLine } from '@/lib/logText'
import type { LogLine } from '@/lib/types'
import { cn } from '@/lib/utils'

const LOG_LEVELS = ['INFO', 'WARNING', 'ERROR'] as const

const LEVEL_COLORS: Record<string, string> = {
  ERROR: 'text-danger',
  WARNING: 'text-warn',
  INFO: 'text-ink-muted',
  DEBUG: 'text-ink-faint',
}

/**
 * Sanallastirilmis log listesi (Bolum 3.1 / 14.4).
 * Binlerce satirda bile akici kalir; otomatik kaydirma kilitlenebilir.
 */
export function LogViewer({
  lines,
  autoScroll,
  onAutoScrollChange,
  height = 420,
  className,
}: {
  lines: LogLine[]
  autoScroll: boolean
  onAutoScrollChange: (value: boolean) => void
  height?: number
  className?: string
}) {
  const { t } = useTranslation()
  const [level, setLevel] = useState('')
  const [search, setSearch] = useState('')
  const parentRef = useRef<HTMLDivElement>(null)

  // Arama ile vurgu ayni kural: listede kalan her satirda eslesme isaretlidir.
  const pattern = useMemo(() => searchPattern(search), [search])
  const filtered = useMemo(
    () =>
      lines
        .map((line) => ({ line, text: terminalLine(line.message) }))
        .filter(({ line, text }) => {
          if (level && line.level !== level) return false
          return matchesSearch(text, pattern)
        }),
    [lines, level, pattern],
  )

  // Uzun satir (traceback, metrik sozlugu) kaydirilarak birden fazla satira
  // kirilir: satir yuksekligi sabit 20px varsayilirsa alttaki satirlarin
  // ustune biniyordu. Her satir cizildikten sonra olculur.
  const virtualizer = useVirtualizer({
    count: filtered.length,
    getScrollElement: () => parentRef.current,
    estimateSize: () => 20,
    overscan: 24,
  })

  useEffect(() => {
    if (autoScroll && filtered.length > 0) {
      virtualizer.scrollToIndex(filtered.length - 1, { align: 'end' })
    }
  }, [filtered.length, autoScroll, virtualizer])

  return (
    <div className={cn('flex flex-col', className)}>
      <div className="flex flex-wrap items-center gap-2 border-b border-line px-3 py-2">
        <div className="relative min-w-[180px] flex-1">
          <Search
            className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-ink-faint"
            aria-hidden
          />
          <Input
            value={search}
            onChange={(event) => setSearch(event.target.value)}
            placeholder={t('training.logSearch')}
            className="h-8 pl-8 text-xs"
          />
        </div>
        <Select
          value={level}
          onChange={(event) => setLevel(event.target.value)}
          className="h-8 w-32 text-xs"
          aria-label={t('training.logLevel')}
        >
          <option value="">{t('app.all')}</option>
          {LOG_LEVELS.map((value) => (
            <option key={value} value={value}>
              {value}
            </option>
          ))}
        </Select>
        <Button
          size="sm"
          variant={autoScroll ? 'primary' : 'ghost'}
          onClick={() => onAutoScrollChange(!autoScroll)}
          title={t('training.autoScroll')}
        >
          <ArrowDownToLine className="h-3.5 w-3.5" />
          {t('training.autoScroll')}
        </Button>
        <span className="font-mono text-2xs text-ink-faint">{filtered.length}</span>
      </div>

      <div
        ref={parentRef}
        style={{ height }}
        className="overflow-auto bg-surface-sunken font-mono text-2xs leading-5"
        onWheel={() => autoScroll && onAutoScrollChange(false)}
      >
        <div style={{ height: virtualizer.getTotalSize(), position: 'relative', width: '100%' }}>
          {virtualizer.getVirtualItems().map((item) => {
            const entry = filtered[item.index]
            if (!entry) return null
            const { line, text } = entry
            return (
              <div
                key={item.key}
                ref={virtualizer.measureElement}
                data-index={item.index}
                className="absolute left-0 top-0 flex w-full gap-3 px-3 hover:bg-surface-raised/60"
                style={{ transform: `translateY(${item.start}px)` }}
              >
                <span className="w-14 shrink-0 select-none text-right text-ink-faint">
                  {line.seq}
                </span>
                <span className={cn('w-16 shrink-0', LEVEL_COLORS[line.level] ?? 'text-ink-muted')}>
                  {line.level}
                </span>
                <span className="min-w-0 whitespace-pre-wrap break-all text-ink-muted">
                  {pattern
                    ? splitMatches(text, pattern).map((part, index) =>
                        part.match ? (
                          <mark
                            key={index}
                            data-log-match
                            className="rounded-[3px] bg-warn/40 px-0.5 font-semibold text-ink ring-1 ring-warn/60"
                          >
                            {part.text}
                          </mark>
                        ) : (
                          <span key={index}>{part.text}</span>
                        ),
                      )
                    : text}
                </span>
              </div>
            )
          })}
        </div>
      </div>
    </div>
  )
}
