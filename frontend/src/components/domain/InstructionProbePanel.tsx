import { CheckCircle2, ClipboardCheck, XCircle } from 'lucide-react'
import { useTranslation } from 'react-i18next'
import { Link } from 'react-router-dom'
import { FailureDetails } from '@/components/domain/FailureDetails'
import {
  Alert,
  Badge,
  Button,
  EmptyState,
  Panel,
  PanelBody,
  PanelHeader,
  toast,
} from '@/components/ui'
import { Column, DataTable } from '@/components/ui/table'
import { useCreateInstructionProbe, useInstructionProbes } from '@/hooks/queries'
import { ApiError } from '@/lib/api'
import { formatDateTime } from '@/lib/format'
import type { InferenceSession, ProbeResult, ProbeRun, ProbeTally } from '@/lib/types'
import { useAuthStore } from '@/store/auth'
import { guidePath } from '@/lib/guideSections'

const percent = (tally: ProbeTally | undefined) =>
  tally && tally.total ? `${tally.passed}/${tally.total}` : '—'

/**
 * Instruction-following probe: sends the fixed probe set (language, format,
 * length) to the session and checks each answer with a rule. Live: the
 * fine-tuned legal model never followed "Answer in English."; the base model
 * did. The same set is run on both models and compared.
 */
export function InstructionProbePanel({ session }: { session: InferenceSession }) {
  const { t, i18n } = useTranslation()
  const canRun = useAuthStore((state) => state.can('inference:run', session.project_id))
  const { data: runs } = useInstructionProbes(session.project_id)
  const create = useCreateInstructionProbe(session.id)
  const mine = (runs ?? []).filter((run) => run.session_id === session.id)
  const latest = mine[0]
  const busy = Boolean(latest && ['queued', 'running'].includes(latest.status))

  async function start() {
    try {
      await create.mutateAsync()
      toast('ok', t('inference.probe.started'))
    } catch (exception) {
      toast('danger', exception instanceof ApiError ? exception.message : t('errors.unknown'))
    }
  }

  const resultColumns: Column<ProbeResult>[] = [
    {
      key: 'probe',
      header: t('inference.probe.columns.probe'),
      primary: true,
      cell: (row) => (
        <div className="space-y-0.5">
          <p className="text-xs font-medium text-ink">
            {t(`inference.probe.categories.${row.category}` as never)} ·{' '}
            {t(`inference.probe.placements.${row.placement}` as never)}
          </p>
          <p className="text-2xs text-ink-muted">{row.instruction}</p>
        </div>
      ),
    },
    {
      key: 'answer',
      header: t('inference.probe.columns.answer'),
      cell: (row) => (
        <p className="max-w-md whitespace-pre-wrap text-2xs text-ink-muted">
          {row.error ?? (row.answer ?? '').slice(0, 280)}
        </p>
      ),
    },
    {
      key: 'verdict',
      header: t('inference.probe.columns.verdict'),
      cell: (row) =>
        row.error ? (
          <Badge tone="neutral">{t('inference.probe.noAnswer')}</Badge>
        ) : (
          <div className="space-y-0.5">
            <span className="inline-flex items-center gap-1 text-xs">
              {row.passed ? (
                <CheckCircle2 className="h-3.5 w-3.5 text-ok" aria-hidden />
              ) : (
                <XCircle className="h-3.5 w-3.5 text-danger" aria-hidden />
              )}
              {row.passed ? t('inference.probe.passed') : t('inference.probe.failed')}
            </span>
            <p className="text-2xs text-ink-faint">{row.reason}</p>
          </div>
        ),
    },
  ]

  const runColumns: Column<ProbeRun>[] = [
    {
      key: 'model',
      header: t('inference.probe.columns.model'),
      primary: true,
      cell: (row) => (
        <span className="font-mono text-2xs">
          {row.session_snapshot_json.source?.label ?? row.session_snapshot_json.served_model_name}
        </span>
      ),
    },
    {
      key: 'score',
      header: t('inference.probe.columns.score'),
      cell: (row) => (
        <span className="font-mono text-xs">{percent(row.summary_json as never)}</span>
      ),
    },
    {
      key: 'language',
      header: t('inference.probe.categories.language'),
      cell: (row) => percent(row.summary_json.by_category?.language),
    },
    {
      key: 'format',
      header: t('inference.probe.categories.format'),
      cell: (row) => percent(row.summary_json.by_category?.format),
    },
    {
      key: 'length',
      header: t('inference.probe.categories.length'),
      cell: (row) => percent(row.summary_json.by_category?.length),
    },
    {
      key: 'when',
      header: t('inference.probe.columns.when'),
      align: 'right',
      cell: (row) => <span className="text-2xs">{formatDateTime(row.created_at)}</span>,
    },
  ]
  const finished = (runs ?? []).filter((run) => run.status === 'completed')

  return (
    <div className="space-y-4">
      <Panel>
        <PanelHeader
          title={t('inference.probe.title')}
          description={t('inference.probe.description')}
          actions={
            canRun && (
              <Button
                size="sm"
                variant="primary"
                disabled={session.status !== 'ready' || busy}
                loading={create.isPending}
                onClick={() => void start()}
              >
                <ClipboardCheck className="h-3.5 w-3.5" aria-hidden />
                {t('inference.probe.start')}
              </Button>
            )
          }
        />
        <PanelBody className="space-y-3">
          <p className="text-2xs text-ink-faint">
            {t('inference.probe.howItWorks')}{' '}
            <Link
              to={guidePath('instructionProbe', i18n.language)}
              className="text-signal hover:underline"
            >
              {t('docs.readMore')}
            </Link>
          </p>
          {!latest && <EmptyState icon={ClipboardCheck} title={t('inference.probe.empty')} />}
          {latest && busy && (
            <Alert tone="info">
              {t('inference.probe.running', {
                done: latest.results_json.length,
                total: latest.probe_count,
              })}
            </Alert>
          )}
          {latest?.status === 'failed' && (
            <Alert tone="danger">
              <FailureDetails failure={latest.failure} errorMessage={latest.error_message} />
            </Alert>
          )}
          {latest && latest.status === 'completed' && (
            <p className="text-sm text-ink" data-testid="probe-summary">
              {t('inference.probe.summary', {
                passed: latest.summary_json.passed ?? 0,
                total: latest.summary_json.total ?? 0,
                system: percent(latest.summary_json.by_placement?.system),
                user: percent(latest.summary_json.by_placement?.user),
              })}
            </p>
          )}
          {latest && latest.results_json.length > 0 && (
            <DataTable
              columns={resultColumns}
              rows={latest.results_json}
              rowKey={(row) => row.key}
            />
          )}
        </PanelBody>
      </Panel>
      {finished.length > 1 && (
        <Panel>
          <PanelHeader
            title={t('inference.probe.compareTitle')}
            description={t('inference.probe.compareHint')}
          />
          <DataTable columns={runColumns} rows={finished} rowKey={(row) => row.id} />
        </Panel>
      )}
    </div>
  )
}
