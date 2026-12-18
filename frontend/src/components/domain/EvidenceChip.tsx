import { AlertTriangle } from 'lucide-react'
import { useTranslation } from 'react-i18next'
import { Badge } from '@/components/ui'
import { intervalMethodText } from '@/lib/evaluationMetrics'
import { formatDecimal, shortId } from '@/lib/format'
import { evidenceDenominator } from '@/lib/serverText'
import type { EvidenceLine } from '@/lib/types'

/**
 * Evidence summary that sits next to a metric.
 *
 * Why it exists: the platform produced correct numbers, but the number's
 * CONTEXT did not reach the screen. `rouge_l: 0.4312` was visible; how many
 * samples it was measured on and which split produced it were not. Someone
 * putting two results side by side COULD NOT PROVE that they were measured
 * on the same data.
 *
 * The chip carries three things: `n · 95% CI · source`. The details
 * (denominator, split hash, suite version, CI method) are in the title text -
 * it stays accessible without adding density.
 *
 * If evidence is missing the chip DOES NOT STAY SILENT. Hiding the gap is the
 * same as presenting an unmeasured number as if it were measured.
 */
export function EvidenceChip({ line, className }: { line: EvidenceLine; className?: string }) {
  const { t } = useTranslation()

  // The server's denominator is ASCII Turkish; it is rebuilt in the UI language from the code.
  const denominator = evidenceDenominator(line)
  const detail = [
    denominator && `${t('evidence.denominator')}: ${denominator}`,
    line.ci_method && `${t('evidence.method')}: ${intervalMethodText(line.ci_method)}`,
    line.suite_version && `${t('evidence.suiteVersion')}: ${line.suite_version}`,
    line.split_hash && `${t('evidence.splitHash')}: ${shortId(line.split_hash, 12)}`,
  ]
    .filter(Boolean)
    .join('\n')

  if (!line.complete) {
    return (
      <Badge
        tone="warn"
        className={className}
        title={`${t('evidence.missingFields')}: ${line.missing
          .map((field) => t(`evidence.field.${field}`, field))
          .join(', ')}`}
      >
        <AlertTriangle className="h-3 w-3" />
        {t('evidence.incomplete')}
      </Badge>
    )
  }

  const level = line.level ? Math.round(line.level * 100) : null
  const [low, high] = line.ci ?? []

  return (
    <span className={className} title={detail || undefined} data-testid={`evidence-${line.key}`}>
      <span className="tabular-nums text-2xs text-ink-faint">
        n={line.sample_count}
        {/* The server sends the unit in Turkish ASCII ("ornek"); known ones are translated. */}
        {line.unit ? ` ${t(`evidence.unit.${line.unit.replace(/ /g, '_')}`, line.unit)}` : ''}
        {level !== null && low !== undefined && high !== undefined ? (
          <>
            {' · '}
            {t('evidence.level', { level })} {t('evidence.ci')} [{formatDecimal(low, 3)},{' '}
            {formatDecimal(high, 3)}]
          </>
        ) : null}
        {line.source ? ` · ${t(`evidence.source.${line.source}`, line.source)}` : ''}
      </span>
    </span>
  )
}

/**
 * Evidence summary for the whole report: which split, which suite version.
 *
 * This is the line to check before comparing two evaluations; if the suite
 * version differs, the numbers cannot be compared directly.
 */
export function EvidenceContextBar({
  context,
  incompleteKeys,
  className,
}: {
  context: {
    suite_version: string | null
    split_hash: string | null
    row_count: number | null
    split?: string | null
    split_row_count?: number | null
    evaluated_count?: number | null
  }
  incompleteKeys: string[]
  className?: string
}) {
  const { t } = useTranslation()
  return (
    <div className={className}>
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-2xs text-ink-faint">
        {context.suite_version && (
          <span title={t('evidence.suiteVersionHint')}>
            {t('evidence.suiteVersion')}:{' '}
            <code className="tabular-nums">{context.suite_version}</code>
          </span>
        )}
        {context.split_hash && (
          <span title={context.split_hash}>
            {t('evidence.splitHash')}:{' '}
            <code className="tabular-nums">{shortId(context.split_hash, 12)}</code>
          </span>
        )}
        {context.row_count !== null && (
          <span className="tabular-nums">
            {t('evidence.rowCount')}: {context.row_count}
          </span>
        )}
        {/* Next to "Satir: 500" the cards said n=75; since they did not say which
            split and how many samples were measured, it read like a contradiction. */}
        {context.split && context.split_row_count != null && (
          <span className="tabular-nums" data-testid="evidence-measured">
            {context.evaluated_count != null && context.evaluated_count < context.split_row_count
              ? t('evidence.measuredSubset', {
                  split: context.split,
                  count: context.evaluated_count,
                  total: context.split_row_count,
                })
              : t('evidence.measuredSplit', {
                  split: context.split,
                  count: context.split_row_count,
                })}
          </span>
        )}
        {incompleteKeys.length > 0 && (
          <Badge tone="warn" title={incompleteKeys.join(', ')}>
            <AlertTriangle className="h-3 w-3" />
            {t('evidence.incompleteCount', { count: incompleteKeys.length })}
          </Badge>
        )}
      </div>
    </div>
  )
}
