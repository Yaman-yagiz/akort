import { useTranslation } from 'react-i18next'
import { QuestionnaireForm } from '@/components/domain/QuestionnaireForm'
import {
  Alert,
  Badge,
  EmptyState,
  LoadingPanel,
  Panel,
  PanelBody,
  PanelHeader,
  toast,
} from '@/components/ui'
import { useDatasheet, useUpdateDatasheet } from '@/hooks/queries'
import { ApiError } from '@/lib/api'
import type { Uuid } from '@/lib/types'

/**
 * Datasheet: the MEASURED and DECLARED halves of the dataset, side by side
 * but separate.
 *
 * The measured half (row count, split, leakage scan, class balance) is the
 * platform's record and cannot be edited. The declared half (purpose, origin,
 * consent, personal data, known gaps) is the human's answer. Annex XI 2(c)
 * asks for both; putting one in place of the other would present something
 * declared as if it were measured.
 */
export function DatasheetTab({ datasetId }: { datasetId: Uuid }) {
  const { t } = useTranslation()
  const { data, isLoading } = useDatasheet(datasetId)
  const update = useUpdateDatasheet(datasetId)

  if (isLoading) return <LoadingPanel rows={6} />
  if (!data) return <EmptyState title={t('app.empty')} />

  const measured = data.measured as Record<string, unknown>
  const leakage = (measured.leakage ?? {}) as Record<string, unknown>
  const balance = (measured.class_balance ?? {}) as Record<string, unknown>
  const labeling = data.labeling as Record<string, unknown>
  const golden = (labeling.golden ?? {}) as Record<string, unknown>

  const facts: Array<[string, string]> = [
    [t('datasheet.fact.source'), `${measured.source_type ?? '—'} ${measured.source_ref ?? ''}`],
    [t('datasheet.fact.rows'), String(measured.row_count ?? '—')],
    [t('datasheet.fact.license'), String(measured.license ?? t('datasheet.notDeclared'))],
    [
      t('datasheet.fact.leakage'),
      leakage.measured ? `${leakage.pair_count} (${leakage.method})` : t('datasheet.notScanned'),
    ],
    [
      t('datasheet.fact.balance'),
      balance.measured ? String(balance.minority_ratio) : t('datasheet.notMeasured'),
    ],
    [
      t('datasheet.fact.labeling'),
      labeling.measured
        ? `${labeling.annotated}/${labeling.total}` +
          (golden.measured ? ` · ${t('datasheet.golden')} ${golden.accuracy}` : '')
        : t('datasheet.notLabeledHere'),
    ],
  ]

  return (
    <div className="space-y-4">
      {!data.completeness.complete && (
        <Alert tone="warn" title={t('datasheet.incomplete')}>
          {t('datasheet.incompleteHint', { count: data.completeness.missing.length })}
        </Alert>
      )}

      <Panel>
        <PanelHeader
          title={t('datasheet.measured')}
          description={t('datasheet.measuredHint')}
          actions={<Badge tone="ok">{t('dossier.status.measured')}</Badge>}
        />
        <PanelBody>
          <dl className="grid gap-x-6 gap-y-1 text-xs sm:grid-cols-2">
            {facts.map(([label, value]) => (
              <div
                key={label}
                className="flex items-baseline justify-between gap-3 border-b border-line/50 py-1"
              >
                <dt className="text-ink-faint">{label}</dt>
                <dd className="truncate text-right tabular-nums text-ink">{value}</dd>
              </div>
            ))}
          </dl>
        </PanelBody>
      </Panel>

      <QuestionnaireForm
        kind="datasheet"
        title={t('datasheet.declared')}
        questionnaire={data}
        saving={update.isPending}
        // The result returns to the form: if rejected, the typed answers stay in the form.
        onSave={(answers) =>
          update.mutateAsync(answers).then(
            () => toast('ok', t('questionnaire.saved')),
            (error: unknown) => {
              toast(
                'danger',
                t('questionnaire.saveFailed'),
                error instanceof ApiError ? error.message : '',
              )
              throw error
            },
          )
        }
      />
    </div>
  )
}
