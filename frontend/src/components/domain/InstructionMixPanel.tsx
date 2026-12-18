import { ShieldCheck } from 'lucide-react'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Link } from 'react-router-dom'
import { Field, NumberField, Select } from '@/components/ui'
import { useDatasetVersion, useDatasetVersions, useDatasets } from '@/hooks/queries'
import { formatNumber } from '@/lib/format'
import { MIX_FORMATS, MIX_RATIO_FIELD, MIX_VERSION_FIELD, mixCount } from '@/lib/instructionMix'
import type { DatasetVersionDetail, Uuid } from '@/lib/types'
import { guidePath } from '@/lib/guideSections'

/** Rows actually used in training: the train split (otherwise the total). */
function trainRows(version: DatasetVersionDetail): number {
  const counts = (version.stats_json?.split as { counts?: Record<string, number> } | undefined)
    ?.counts
  return counts?.train ?? version.row_count ?? 0
}

/**
 * Instruction guard mix: general instruction samples added to the domain data.
 *
 * Live (2026-10-04): a model trained for 3 epochs on 11k Turkish legal samples
 * did not follow the "Answer in English." instruction, neither in the system
 * prompt nor in the message; the base model did. General samples keep their own
 * system prompts.
 */
export function InstructionMixPanel({
  projectId,
  mainVersionId,
  values,
  onChange,
}: {
  projectId: Uuid | null | undefined
  mainVersionId: string
  values: Record<string, unknown>
  onChange: (key: string, value: unknown) => void
}) {
  const { t, i18n } = useTranslation()
  const { data: datasets } = useDatasets({ project_id: projectId ?? undefined, limit: 100 })
  const candidates = (datasets?.items ?? []).filter((item) => MIX_FORMATS.has(item.dataset_format))
  const [datasetId, setDatasetId] = useState('')
  const { data: versions } = useDatasetVersions(datasetId || undefined)
  const ready = (versions ?? []).filter(
    (version) => version.status === 'ready' && version.id !== mainVersionId,
  )
  const selected = (values[MIX_VERSION_FIELD] as string | null | undefined) ?? ''
  const ratio = Number(values[MIX_RATIO_FIELD] ?? 0.15)
  const chosen = ready.find((version) => version.id === selected)
  // The list does not carry split counts; the summary is computed from the detail (train split).
  const main = useDatasetVersion(mainVersionId || undefined)
  const mix = useDatasetVersion(selected || undefined)
  const domainRows = main.data ? trainRows(main.data) : 0
  const count = mix.data && domainRows ? mixCount(domainRows, ratio, trainRows(mix.data)) : null

  return (
    <div className="space-y-3 rounded-panel border border-line bg-surface-sunken p-3">
      <div className="flex items-start gap-2">
        <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-signal" aria-hidden />
        <div className="space-y-1">
          <p className="text-xs font-semibold text-ink">{t('trainingForm.instructionMix.title')}</p>
          <p className="text-2xs leading-relaxed text-ink-muted">
            {t('trainingForm.instructionMix.description')}{' '}
            <Link
              to={guidePath('instructionMix', i18n.language)}
              className="text-signal hover:underline"
            >
              {t('docs.readMore')}
            </Link>
          </p>
        </div>
      </div>
      <div className="grid gap-3 sm:grid-cols-3">
        <Field label={t('trainingForm.instructionMix.dataset')}>
          <Select
            value={datasetId}
            aria-label={t('trainingForm.instructionMix.dataset')}
            onChange={(event) => {
              setDatasetId(event.target.value)
              onChange(MIX_VERSION_FIELD, null)
            }}
          >
            <option value="">{t('trainingForm.instructionMix.off')}</option>
            {candidates.map((item) => (
              <option key={item.id} value={item.id}>
                {item.name} · {item.dataset_format}
              </option>
            ))}
          </Select>
        </Field>
        <Field label={t('trainingForm.instructionMix.version')}>
          <Select
            value={selected}
            disabled={!datasetId}
            aria-label={t('trainingForm.instructionMix.version')}
            onChange={(event) => onChange(MIX_VERSION_FIELD, event.target.value || null)}
          >
            <option value="">—</option>
            {ready.map((version) => (
              <option key={version.id} value={version.id}>
                v{version.version_no} · {formatNumber(version.row_count)}
              </option>
            ))}
          </Select>
        </Field>
        <Field
          label={t('trainingForm.instructionMix.ratio')}
          hint={t('trainingForm.instructionMix.ratioHint')}
        >
          <NumberField
            value={ratio}
            min={0.01}
            max={0.5}
            step={0.05}
            onValueChange={(value) => onChange(MIX_RATIO_FIELD, value)}
            aria-label={t('trainingForm.instructionMix.ratio')}
          />
        </Field>
      </div>
      {selected && !chosen && !datasetId && (
        <p className="text-2xs text-ink-muted">
          {t('trainingForm.instructionMix.keptVersion', { id: selected.slice(0, 8) })}
        </p>
      )}
      {count !== null && (
        <p className="text-2xs text-ink-muted" data-testid="instruction-mix-count">
          {t('trainingForm.instructionMix.summary', {
            mixed: formatNumber(count),
            domain: formatNumber(domainRows),
            share: Math.round(ratio * 100),
          })}
        </p>
      )}
    </div>
  )
}
