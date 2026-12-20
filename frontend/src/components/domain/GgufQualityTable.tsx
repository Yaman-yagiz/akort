import { useTranslation } from 'react-i18next'
import { Panel, PanelBody, PanelHeader } from '@/components/ui'
import { DataTable } from '@/components/ui/table'
import { formatBytes, formatDecimal, formatNumber, shortId } from '@/lib/format'
import type { GgufComparison, GgufQuality, GgufQualityRow } from '@/lib/types'

type Row = GgufQualityRow & { type: string }

const dash = (value: number | undefined | null, digits: number) =>
  value === undefined || value === null ? '—' : formatDecimal(value, digits)

/**
 * GGUF quality table: each type is measured against the BF16/F16 reference on
 * the same evaluation text. KLD is more sensitive than perplexity (two models
 * can hit the same perplexity while giving probability to different tokens);
 * "same token" is the rate at which both models pick the same most likely token.
 */
export function GgufQualityTable({ quality }: { quality: GgufQuality }) {
  const { t } = useTranslation()
  const rows: Row[] = Object.entries(quality.quantizations ?? {})
    .map(([type, row]) => ({ type, ...row }))
    .sort((a, b) => b.size_bytes - a.size_bytes)
  const evaluation = quality.evaluation
  const imatrix = quality.imatrix
  const measured = rows.some((row) => row.kld_mean !== undefined)
  const check = quality.reference_check
  const compared: GgufComparison[] = Object.values(quality.comparisons ?? {})

  return (
    // data-tour: the browser demo's tour points at this report (src/demo/tourSteps.ts).
    <Panel data-tour="gguf-quality">
      <PanelHeader title={t('exports.quality.title')} />
      <PanelBody className="space-y-2 text-2xs text-ink-muted">
        {evaluation && (
          <p>
            {t('exports.quality.evaluation', {
              reference: quality.reference?.type ?? '—',
              ppl: dash(quality.reference?.ppl, 3),
              chunks: evaluation.chunks,
              tokens: evaluation.context,
              rows: formatNumber(evaluation.rows),
              hash: shortId(evaluation.sha256, 12),
            })}
          </p>
        )}
        {imatrix && (
          <p>
            {t('exports.quality.imatrix', {
              chunks: imatrix.chunks,
              tokens: imatrix.context,
              rows: formatNumber(imatrix.rows),
              on: imatrix.computed_on,
              hash: shortId(imatrix.sha256, 12),
            })}
          </p>
        )}
        {!measured && <p>{t('exports.quality.notMeasured')}</p>}
        {check && !check.consistent && (
          <p role="note" className="text-warn">
            {t('exports.quality.referenceGap', {
              stored: dash(check.stored_ppl, 3),
              ppl: dash(check.ppl, 3),
              gap: formatDecimal(check.gap * 100, 0),
            })}
          </p>
        )}
      </PanelBody>
      <DataTable
        columns={[
          {
            key: 'type',
            header: t('exports.quality.type'),
            primary: true,
            cell: (row) => <span className="font-mono text-2xs">{row.type}</span>,
          },
          {
            key: 'size',
            header: t('models.fileSize'),
            align: 'right',
            cell: (row) => formatBytes(row.size_bytes),
          },
          {
            key: 'kld',
            header: t('exports.quality.kldMean'),
            align: 'right',
            cell: (row) => dash(row.kld_mean, 4),
          },
          {
            key: 'kld99',
            header: t('exports.quality.kldP99'),
            align: 'right',
            hideOnMobile: true,
            cell: (row) => dash(row.kld_p99, 3),
          },
          {
            key: 'top',
            header: t('exports.quality.sameTop'),
            align: 'right',
            cell: (row) => (row.same_top_p === undefined ? '—' : `${dash(row.same_top_p, 1)} %`),
          },
          {
            key: 'ppl',
            header: t('exports.quality.ppl'),
            align: 'right',
            hideOnMobile: true,
            cell: (row) => dash(row.ppl, 3),
          },
          {
            key: 'ratio',
            header: t('exports.quality.pplRatio'),
            align: 'right',
            hideOnMobile: true,
            // Against the reference pass: the stored reference can be floored (reference_check).
            cell: (row) => dash(row.ppl_ratio_reference ?? row.ppl_ratio, 4),
          },
        ]}
        rows={rows}
        rowKey={(row) => row.type}
      />
      {compared.length > 0 && (
        <>
          <PanelBody className="space-y-1 border-t border-line text-2xs text-ink-muted">
            <p className="label-caps">{t('exports.quality.compared')}</p>
            <p>{t('exports.quality.comparedHint')}</p>
          </PanelBody>
          <DataTable
            columns={[
              {
                key: 'file',
                header: t('exports.quality.file'),
                primary: true,
                cell: (row) => (
                  <span className="break-all font-mono text-2xs">
                    {row.repo_id}/{row.file}
                    {row.revision ? ` @${row.revision.slice(0, 7)}` : ''}
                  </span>
                ),
              },
              {
                key: 'size',
                header: t('models.fileSize'),
                align: 'right',
                cell: (row) => (row.size_bytes ? formatBytes(row.size_bytes) : '—'),
              },
              {
                key: 'kld',
                header: t('exports.quality.kldMean'),
                align: 'right',
                cell: (row) => (row.error ? row.error : dash(row.kld_mean, 4)),
              },
              {
                key: 'top',
                header: t('exports.quality.sameTop'),
                align: 'right',
                cell: (row) =>
                  row.same_top_p === undefined ? '—' : `${dash(row.same_top_p, 1)} %`,
              },
              {
                key: 'ratio',
                header: t('exports.quality.pplRatio'),
                align: 'right',
                hideOnMobile: true,
                cell: (row) => dash(row.ppl_ratio_reference ?? row.ppl_ratio, 4),
              },
            ]}
            rows={compared}
            rowKey={(row) => `${row.repo_id}/${row.file}`}
          />
        </>
      )}
    </Panel>
  )
}
