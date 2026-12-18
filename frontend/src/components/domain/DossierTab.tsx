import { Download, FileCheck2 } from 'lucide-react'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { QuestionnaireForm } from '@/components/domain/QuestionnaireForm'
import {
  Alert,
  Badge,
  Button,
  EmptyState,
  LoadingPanel,
  Panel,
  PanelBody,
  PanelHeader,
  toast,
} from '@/components/ui'
import { useDeclarations, useDossier, useUpdateDeclarations } from '@/hooks/queries'
import { api, ApiError } from '@/lib/api'
import { dossierGapLabel, dossierMarkdown } from '@/lib/dossierMarkdown'
import { formatDateTime } from '@/lib/format'
import {
  dossierDisclaimer,
  dossierItemTitle,
  dossierRequirement,
  dossierSummaryText,
  nistNote,
  nistTopic,
} from '@/lib/serverText'
import type { Dossier, DossierStatus, Uuid } from '@/lib/types'

/**
 * Tone of the status badge. Five statuses, FIVE distinct looks: if measured and
 * declared had the same colour, something declared would read as if measured.
 */
const STATUS_TONE: Record<DossierStatus, 'ok' | 'info' | 'data' | 'danger' | 'neutral'> = {
  measured: 'ok',
  declared: 'info',
  derived: 'data',
  missing: 'danger',
  out_of_scope: 'neutral',
}

const STATUS_ORDER: DossierStatus[] = ['measured', 'declared', 'derived', 'missing', 'out_of_scope']

/**
 * Compliance dossier: one-piece evidence of how the model was produced.
 *
 * The evidence was spread over eight screens (run, evaluation, dataset,
 * sources...). This tab gathers it in the structure of Annex XI and says
 * what each item is based on.
 */
export function DossierTab({ versionId }: { versionId: Uuid }) {
  const { t } = useTranslation()
  const { data: dossier, isLoading } = useDossier(versionId)
  const { data: declarations } = useDeclarations(versionId)
  const updateDeclarations = useUpdateDeclarations(versionId)
  const [open, setOpen] = useState<string | null>(null)
  const [downloading, setDownloading] = useState(false)

  if (isLoading) return <LoadingPanel rows={8} />
  if (!dossier) return <EmptyState title={t('app.empty')} />

  async function download() {
    setDownloading(true)
    try {
      // Authorized request: a plain link does not send the Authorization header.
      // The export endpoint records the download in the audit log; the Markdown is
      // built from the SAME response in the UI language (the server's dossier.md is Turkish).
      const exported = await api.get<Dossier>(`/v1/model-versions/${versionId}/dossier/export`)
      const markdown = dossierMarkdown(exported)
      const url = URL.createObjectURL(new Blob([markdown], { type: 'text/markdown' }))
      const link = document.createElement('a')
      link.href = url
      link.download = `dossier-${dossier!.model_version.model}-v${dossier!.model_version.version_no}.md`
      link.click()
      URL.revokeObjectURL(url)
    } catch (error) {
      toast('danger', t('dossier.downloadFailed'), error instanceof ApiError ? error.message : '')
    } finally {
      setDownloading(false)
    }
  }

  const { summary } = dossier

  return (
    <div className="space-y-4">
      <Alert
        tone={summary.complete ? 'ok' : 'warn'}
        title={summary.complete ? t('dossier.complete') : t('dossier.incomplete')}
      >
        {summary.complete
          ? t('dossier.completeHint')
          : t('dossier.incompleteHint', { items: summary.missing_items.join(', ') })}
      </Alert>

      <Panel>
        <PanelHeader
          title={t('dossier.title')}
          description={dossierDisclaimer(dossier.disclaimer)}
          actions={
            <Button size="sm" variant="secondary" loading={downloading} onClick={download}>
              <Download className="h-3.5 w-3.5" />
              {t('dossier.download')}
            </Button>
          }
        />
        <PanelBody className="space-y-4">
          <div className="flex flex-wrap gap-2" data-testid="dossier-counts">
            {STATUS_ORDER.map((status) => (
              <Badge key={status} tone={STATUS_TONE[status]}>
                {t(`dossier.status.${status}`)}: {summary.counts[status] ?? 0}
              </Badge>
            ))}
          </div>

          <ul className="divide-y divide-line/60">
            {dossier.items.map((item) => (
              <li key={item.id} className="py-2">
                <button
                  type="button"
                  className="flex w-full items-start gap-3 text-left"
                  aria-expanded={open === item.id}
                  onClick={() => setOpen(open === item.id ? null : item.id)}
                >
                  <span className="w-14 shrink-0 font-mono text-2xs text-ink-faint">{item.id}</span>
                  <span className="flex-1">
                    <span className="block text-xs font-medium text-ink">
                      {dossierItemTitle(item)}
                    </span>
                    {/* Coded summary in the UI language; declared text (human's answer) as is. */}
                    <span className="block text-2xs text-ink-muted">
                      {dossierSummaryText(item)}
                    </span>
                    {item.gaps.length > 0 && (
                      <span className="mt-0.5 block text-2xs text-danger">
                        {t('dossier.gaps')}: {item.gaps.map(dossierGapLabel).join(', ')}
                      </span>
                    )}
                  </span>
                  <Badge tone={STATUS_TONE[item.status]} className="shrink-0">
                    {t(`dossier.status.${item.status}`)}
                  </Badge>
                </button>
                {open === item.id && (
                  <div className="ml-16 mt-2 space-y-2">
                    <p className="text-2xs italic text-ink-faint">{dossierRequirement(item)}</p>
                    {Object.keys(item.details).length > 0 && (
                      <pre className="max-h-64 overflow-auto rounded-panel border border-line bg-surface-sunken p-2 font-mono text-2xs text-ink-muted">
                        {JSON.stringify(item.details, null, 2)}
                      </pre>
                    )}
                  </div>
                )}
              </li>
            ))}
          </ul>
        </PanelBody>
      </Panel>

      <Panel>
        <PanelHeader title={t('dossier.nist')} description={t('dossier.nistHint')} />
        <PanelBody>
          <table className="w-full text-xs">
            <thead>
              <tr className="text-left text-ink-faint">
                <th className="py-1 font-normal">{t('dossier.subcategory')}</th>
                <th className="py-1 font-normal">{t('dossier.topic')}</th>
                <th className="py-1 font-normal">{t('dossier.items')}</th>
                <th className="py-1 text-right font-normal">{t('dossier.state')}</th>
              </tr>
            </thead>
            <tbody>
              {dossier.nist_ai_rmf.map((entry) => (
                <tr key={entry.subcategory} className="border-t border-line/50">
                  <td className="py-1.5 font-mono">{entry.subcategory}</td>
                  <td className="py-1.5 text-ink-muted" title={nistNote(entry) ?? undefined}>
                    {nistTopic(entry)}
                  </td>
                  <td className="py-1.5 font-mono text-2xs">{entry.items.join(', ') || '—'}</td>
                  <td className="py-1.5 text-right">
                    <Badge tone={STATUS_TONE[entry.status]}>
                      {t(`dossier.status.${entry.status}`)}
                    </Badge>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </PanelBody>
      </Panel>

      {declarations && (
        <QuestionnaireForm
          kind="declarations"
          title={t('dossier.declarations')}
          questionnaire={declarations}
          saving={updateDeclarations.isPending}
          // The result returns to the form: if rejected, the typed declaration stays in the form.
          onSave={(answers) =>
            updateDeclarations.mutateAsync(answers).then(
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
      )}

      <Panel>
        <PanelHeader title={t('dossier.promotion')} />
        <PanelBody>
          {dossier.promotion.events.length === 0 ? (
            <p className="text-xs text-ink-faint">{t('dossier.notPromoted')}</p>
          ) : (
            <ul className="space-y-1.5 text-xs">
              {dossier.promotion.events.map((event) => (
                <li key={event.ts} className="flex flex-wrap items-center gap-2">
                  <FileCheck2 className="h-3.5 w-3.5 text-ink-faint" />
                  <span className="tabular-nums text-ink-muted">{formatDateTime(event.ts)}</span>
                  <Badge tone={event.override_reason ? 'warn' : 'ok'}>
                    {t(`audit.actions.${event.action}` as never, { defaultValue: event.action })}
                  </Badge>
                  <span className="text-ink-muted">{event.actor}</span>
                  {event.override_reason && (
                    <span className="text-warn">— {event.override_reason}</span>
                  )}
                </li>
              ))}
            </ul>
          )}
        </PanelBody>
      </Panel>
    </div>
  )
}
