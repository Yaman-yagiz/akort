import { AlertTriangle, CheckCircle2, CircleSlash } from 'lucide-react'
import { useTranslation } from 'react-i18next'
import {
  Alert,
  Badge,
  EmptyState,
  LoadingPanel,
  Panel,
  PanelBody,
  PanelHeader,
  Stat,
} from '@/components/ui'
import { useRunEvidence } from '@/hooks/queries'
import { formatPercent, formatVram, shortId } from '@/lib/format'
import { calibrationNote, calibrationReason } from '@/lib/serverText'
import type { Uuid } from '@/lib/types'

/**
 * The run's evidence: "can I reproduce this" and "did the estimate hold".
 *
 * Both facts were already recorded. The repro bundle carried the git commit,
 * the dirty flag, the image tag and the library versions; the VRAM estimate
 * was stored with the job and the measured peak with the run. What was missing
 * was a CONCLUSION from them - the reader had to open the bundle and decide
 * for themselves.
 */
export function RunEvidenceTab({ runId }: { runId: Uuid }) {
  const { t } = useTranslation()
  const { data, isLoading } = useRunEvidence(runId)

  if (isLoading) return <LoadingPanel rows={6} />
  if (!data) return <EmptyState title={t('app.empty')} />

  const env = data.environment
  const vram = data.vram_calibration

  const verdict = env?.reproducibility.verdict
  const verdictTone =
    verdict === 'reproducible' ? 'ok' : verdict === 'best_effort' ? 'warn' : 'danger'
  const VerdictIcon =
    verdict === 'reproducible'
      ? CheckCircle2
      : verdict === 'best_effort'
        ? AlertTriangle
        : CircleSlash

  return (
    <div className="space-y-4">
      <Panel>
        <PanelHeader
          title={t('evidence.reproducibility')}
          actions={
            verdict ? (
              <Badge tone={verdictTone}>
                <VerdictIcon className="h-3 w-3" />
                {t(`evidence.verdict.${verdict}`, verdict)}
              </Badge>
            ) : undefined
          }
        />
        <PanelBody className="space-y-3">
          {!env && <Alert tone="info">{t('evidence.noEnvironment')}</Alert>}

          {/* The facts that LOWER the verdict are named. A verdict without a reason
              is not a verdict. */}
          {env?.reproducibility.blockers.map((reason) => (
            <Alert key={reason} tone="danger">
              {reason}
            </Alert>
          ))}
          {env?.reproducibility.caveats.map((reason) => (
            <Alert key={reason} tone="warn">
              {reason}
            </Alert>
          ))}

          {env && (
            <dl className="grid gap-x-6 gap-y-2 text-xs sm:grid-cols-2">
              <Row label={t('evidence.image')}>
                {env.image.repo_digest ? (
                  <code className="break-all">{env.image.repo_digest}</code>
                ) : env.image.image_id ? (
                  <code className="break-all">{env.image.image_id}</code>
                ) : (
                  <span className="text-warn">
                    {env.image.ref} — {t('evidence.tagOnly')}
                  </span>
                )}
              </Row>
              <Row label={t('evidence.accelerator')}>
                <span>{env.accelerator.effective ?? t('evidence.unknown')}</span>
                {env.accelerator.agreement === 'mismatch' && (
                  <Badge tone="warn" className="ml-1.5">
                    {t('evidence.mismatch')}
                  </Badge>
                )}
              </Row>
              <Row label={t('evidence.commit')}>
                <code>{shortId(data.git?.commit, 12) || '—'}</code>
                {data.git?.dirty && (
                  <Badge tone="danger" className="ml-1.5">
                    {t('evidence.dirty')}
                  </Badge>
                )}
              </Row>
              {env.image.resolved && (
                <Row label={t('evidence.imageCommit')}>
                  <code>{shortId(env.image.revision, 12) || '—'}</code>
                  {env.image.revision_dirty && (
                    <Badge tone="warn" className="ml-1.5">
                      {t('evidence.dirty')}
                    </Badge>
                  )}
                </Row>
              )}
              <Row label={t('evidence.modelRef')}>
                <code className="break-all">{env.model_ref ?? '—'}</code>
              </Row>
              <Row label="CUDA / cuDNN">
                <code>
                  {env.accelerator.cuda ?? '—'} / {env.accelerator.cudnn ?? '—'}
                </code>
              </Row>
              <Row label={t('evidence.splitHash')}>
                <code>{shortId(String(data.dataset.split_hash ?? ''), 12) || '—'}</code>
              </Row>
            </dl>
          )}
        </PanelBody>
      </Panel>

      <Panel>
        <PanelHeader title={t('evidence.preflightCalibration')} />
        <PanelBody className="space-y-3">
          {!vram.measured ? (
            // If either number is missing the deviation is NOT COMPUTED; writing zero
            // would mean "the estimate was exact".
            <Alert tone="info">{calibrationReason(vram)}</Alert>
          ) : (
            <>
              <div className="grid gap-3 sm:grid-cols-3">
                <Stat
                  label={t('evidence.estimated')}
                  value={formatVram(vram.estimated_mb)}
                  hint={vram.method ?? undefined}
                />
                <Stat
                  label={t('evidence.measuredPeak')}
                  value={formatVram(vram.measured_peak_mb)}
                  hint={
                    vram.measured_utilization !== undefined
                      ? formatPercent(vram.measured_utilization)
                      : undefined
                  }
                />
                <Stat
                  label={t('evidence.deviation')}
                  value={`${vram.error_mb! > 0 ? '+' : ''}${formatVram(vram.error_mb)}`}
                  tone={vram.within_tolerance ? 'ok' : 'warn'}
                  hint={formatPercent(vram.error_ratio)}
                />
              </div>
              {vram.note && (
                <Alert tone={vram.within_tolerance ? 'info' : 'warn'}>
                  {calibrationNote(vram)}
                </Alert>
              )}
              {vram.zone_shifted && (
                <Alert tone="warn">
                  {t('evidence.zoneShifted', {
                    predicted: vram.predicted_zone,
                    measured: vram.measured_zone,
                  })}
                </Alert>
              )}
            </>
          )}

          {/* The CONDITIONS the estimate was made for belong next to the numbers:
              a different deviation at a different seq length is normal. */}
          <dl className="grid gap-x-6 gap-y-1 text-xs sm:grid-cols-2">
            {vram.host_ram && (
              <Row label={t('evidence.hostRam')}>
                <span className="tabular-nums" data-testid="host-ram-calibration">
                  {t('evidence.hostRamValues', {
                    estimated: formatVram(vram.host_ram.estimated_mb),
                    measured: formatVram(vram.host_ram.measured_peak_mb),
                  })}
                  {vram.host_ram.error_ratio !== undefined &&
                    ` · ${t('evidence.hostRamDeviation', {
                      deviation: formatPercent(vram.host_ram.error_ratio),
                    })}`}
                </span>
              </Row>
            )}
            {Object.entries(vram.conditions).map(([key, value]) => (
              <Row key={key} label={t(`evidence.condition.${key}`, key)}>
                <code className="tabular-nums">{String(value ?? '—')}</code>
              </Row>
            ))}
          </dl>
        </PanelBody>
      </Panel>

      {Object.keys(data.library_versions).length > 0 && (
        <Panel>
          <PanelHeader title={t('evidence.libraryVersions')} />
          <PanelBody>
            <dl className="grid gap-x-6 gap-y-1 text-xs sm:grid-cols-3">
              {Object.entries(data.library_versions)
                .filter(([, value]) => value !== null && value !== '')
                .map(([key, value]) => (
                  <Row key={key} label={key}>
                    <code className="tabular-nums">{String(value)}</code>
                  </Row>
                ))}
            </dl>
          </PanelBody>
        </Panel>
      )}
    </div>
  )
}

function Row({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="flex items-baseline justify-between gap-3 border-b border-line/50 py-1">
      <dt className="shrink-0 text-ink-faint">{label}</dt>
      <dd className="truncate text-right text-ink">{children}</dd>
    </div>
  )
}
