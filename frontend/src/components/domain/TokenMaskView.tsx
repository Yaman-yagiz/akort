import { useTranslation } from 'react-i18next'
import { Alert, Badge, Panel, PanelBody, PanelHeader } from '@/components/ui'
import { HistogramChart } from '@/components/charts/SimpleCharts'
import { formatNumber, formatPercent } from '@/lib/format'
import { translateCode } from '@/lib/serverText'
import { MAX_UNLEARNABLE_RATIO } from '@/lib/types'
import type { TokenizationPreview, TokenizationSample } from '@/lib/types'
import { cn } from '@/lib/utils'

/**
 * The preview warning in the UI language. The server text is ASCII Turkish and
 * showed in Turkish in the English UI as well; the numbers in the sentence are
 * filled from the preview's own fields (`values`). A warning that cannot be built
 * (unknown code or missing number) is shown with the server's text.
 */
function warningText(
  warning: { code: string; message: string; detail?: Record<string, unknown> },
  values: Record<string, string>,
): string {
  return (
    translateCode(['training.tokenization.warnings'], warning.code, warning.detail, values) ??
    warning.message
  )
}

/**
 * Label mask visualization (Section 7.3b).
 * Colour shows which tokens are included in the loss; this one screen prevents
 * most of the most common SFT mistakes.
 */
function SampleView({
  sample,
  index,
  maxSeqLength,
}: {
  sample: TokenizationSample
  index: number
  maxSeqLength: number
}) {
  const { t } = useTranslation()
  const values = { tokens: formatNumber(sample.token_count), max: formatNumber(maxSeqLength) }
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-2">
        <p className="text-xs font-semibold text-ink">
          {t('training.tokenization.sample', { index: index + 1 })}
        </p>
        <Badge tone="neutral">
          {t('training.tokenization.tokenCount')}: {formatNumber(sample.token_count)}
        </Badge>
        <Badge tone="signal">
          {t('training.tokenization.lossTokens')}: {formatNumber(sample.loss_token_count)}
        </Badge>
        <Badge tone="data">
          {t('training.tokenization.lossRatio')}: {formatPercent(sample.loss_ratio)}
        </Badge>
        {sample.truncated && <Badge tone="warn">{t('training.tokenization.truncated')}</Badge>}
      </div>

      {sample.warnings.map((warning) => (
        <Alert key={warning.code} tone="warn">
          {warningText(warning, values)}
        </Alert>
      ))}

      <div>
        <p className="label-caps mb-1">{t('training.tokenization.renderedText')}</p>
        <pre className="max-h-40 overflow-auto whitespace-pre-wrap rounded-panel border border-line bg-surface-sunken p-3 font-mono text-2xs leading-relaxed text-ink-muted">
          {sample.rendered_text}
        </pre>
      </div>

      <div>
        <div className="mb-1.5 flex flex-wrap items-center gap-3">
          <p className="label-caps">{t('training.tokenization.tokens')}</p>
          <span className="flex items-center gap-1 text-2xs text-ink-faint">
            <span
              className="h-2.5 w-2.5 rounded-xs bg-signal/30 ring-1 ring-signal/60"
              aria-hidden
            />
            {t('training.tokenization.inLoss')}
          </span>
          <span className="flex items-center gap-1 text-2xs text-ink-faint">
            <span
              className="h-2.5 w-2.5 rounded-xs bg-surface-raised ring-1 ring-line"
              aria-hidden
            />
            {t('training.tokenization.notInLoss')}
          </span>
          <span className="flex items-center gap-1 text-2xs text-ink-faint">
            <span className="h-2.5 w-2.5 rounded-xs bg-data/25 ring-1 ring-data/60" aria-hidden />
            {t('training.tokenization.special')}
          </span>
        </div>
        <div className="max-h-56 overflow-auto rounded-panel border border-line bg-surface-sunken p-2 leading-7">
          {sample.tokens.map((token) => (
            <span
              key={token.index}
              title={`#${token.index} · id=${token.id}`}
              className={cn(
                'mr-0.5 inline-block rounded-sm px-1 font-mono text-2xs ring-1',
                token.in_loss
                  ? 'bg-signal/25 text-ink ring-signal/50'
                  : 'bg-surface-raised text-ink-faint ring-line',
                token.is_special && 'bg-data/20 text-data ring-data/50',
              )}
            >
              {token.text === '\n' ? '\\n' : token.text === '' ? '␀' : token.text}
            </span>
          ))}
        </div>
      </div>
    </div>
  )
}

export function TokenMaskView({ preview }: { preview: TokenizationPreview }) {
  const { t } = useTranslation()
  const stats = preview.length_stats
  // Numbers for the warning sentences (same sources as in the server text).
  const warningValues = {
    eos: preview.eos_token ?? '—',
    max: formatNumber(preview.max_seq_length),
    tokens: formatNumber(stats.min ?? 0),
    percent: formatPercent(stats.over_max_seq_length_ratio ?? 0),
    shown: formatNumber(preview.samples.length),
    empty: formatNumber(
      preview.samples.filter((sample) =>
        sample.warnings.some((warning) => warning.code === 'empty_content'),
      ).length,
    ),
  }

  return (
    <div className="space-y-4">
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {[
          ['training.tokenization.padToken', preview.pad_token],
          ['training.tokenization.eosToken', preview.eos_token],
          ['training.tokenization.bosToken', preview.bos_token],
          ['training.tokenization.paddingSide', preview.padding_side],
        ].map(([key, value]) => (
          <div key={key} className="rounded-panel border border-line bg-surface-sunken px-3 py-2">
            <p className="label-caps">{t(key as never)}</p>
            <p className="mt-0.5 truncate font-mono text-xs text-ink">{value ?? '—'}</p>
          </div>
        ))}
      </div>

      {(stats.no_loss_count ?? 0) > 0 && (
        <Alert
          tone={(stats.no_loss_ratio ?? 0) > MAX_UNLEARNABLE_RATIO ? 'danger' : 'warn'}
          title={
            (stats.no_loss_ratio ?? 0) > MAX_UNLEARNABLE_RATIO
              ? t('training.tokenization.noLossBlocked')
              : undefined
          }
        >
          {t('training.tokenization.noLossRows', {
            rows: formatNumber(stats.no_loss_count ?? 0),
            sampled: formatNumber(stats.sampled_rows ?? 0),
            percent: formatNumber(Math.round((stats.no_loss_ratio ?? 0) * 1000) / 10),
            max: formatNumber(preview.max_seq_length),
          })}
        </Alert>
      )}

      {/* The unlearnable-rows warning is shown above, in the UI language. */}
      {preview.warnings
        .filter((warning) => warning.code !== 'completions_truncated')
        .map((warning) => (
          <Alert key={warning.code} tone="warn">
            {warningText(warning, warningValues)}
          </Alert>
        ))}

      <Panel>
        <PanelHeader
          title={t('training.tokenization.lengthDistribution')}
          description={`${formatNumber(stats.sampled_rows ?? 0)} ${t('datasets.rowCount').toLowerCase()} · ${t(
            'training.tokenization.overLimit',
          )}: ${formatPercent(stats.over_max_seq_length_ratio ?? 0)}`}
        />
        <PanelBody>
          {stats.histogram && <HistogramChart data={stats.histogram} height={150} />}
          <dl className="mt-3 grid grid-cols-2 gap-3 sm:grid-cols-5">
            {(['min', 'p50', 'p90', 'p95', 'max'] as const).map((key) => (
              <div key={key}>
                <dt className="label-caps">{key}</dt>
                <dd className="font-mono text-sm text-ink">{formatNumber(stats[key])}</dd>
              </div>
            ))}
          </dl>
        </PanelBody>
      </Panel>

      <div className="space-y-4">
        {preview.samples.map((sample, index) => (
          <Panel key={sample.source_index}>
            <PanelBody>
              <SampleView sample={sample} index={index} maxSeqLength={preview.max_seq_length} />
            </PanelBody>
          </Panel>
        ))}
      </div>
    </div>
  )
}
