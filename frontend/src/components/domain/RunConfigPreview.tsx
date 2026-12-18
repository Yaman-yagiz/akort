import { Check, Copy, Download, EyeOff, FileJson, Terminal } from 'lucide-react'
import { useMemo, useState } from 'react'
import { useTranslation } from 'react-i18next'
import {
  Alert,
  Badge,
  Button,
  CollapsiblePanel,
  Panel,
  PanelBody,
  PanelHeader,
  SegmentedControl,
  toast,
} from '@/components/ui'
import { KeyValue } from '@/components/ui/table'
import { copyText } from '@/lib/clipboard'
import { exitCodeText, runPreviewText } from '@/lib/serverText'
import type { RunPreview } from '@/lib/types'
import { cn } from '@/lib/utils'

/**
 * "If I had not done this from the UI, what would have run behind it?"
 *
 * The JSON shown is produced by the SAME server function as the real run's
 * `/workspace/config.json` file (`app/services/run_preview.py`).
 * It is not a sample or an approximation; only `run_id` and `mlflow_run_id` are
 * placeholders, because they are generated when the job is queued.
 *
 * Secret values are not shown: the environment variable list holds only the
 * NAME and source of tokens and passwords.
 *
 * `collapsible`: on the new training form the panel starts CLOSED; open, it
 * took 40% of the page and pushed the form down (R5a).
 */
export function RunConfigPreview({
  preview,
  className,
  collapsible = false,
}: {
  preview: RunPreview | null
  className?: string
  collapsible?: boolean
}) {
  const { t } = useTranslation()
  const [tab, setTab] = useState<'json' | 'container' | 'env'>('json')
  const [copied, setCopied] = useState(false)

  const json = useMemo(
    () => (preview ? JSON.stringify(preview.config_json, null, 2) : ''),
    [preview],
  )

  async function copy() {
    if (await copyText(json)) {
      setCopied(true)
      setTimeout(() => setCopied(false), 1500)
    } else {
      toast('warn', t('app.copyFailed'))
    }
  }

  function download() {
    const blob = new Blob([json], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const anchor = document.createElement('a')
    anchor.href = url
    anchor.download = 'config.json'
    anchor.click()
    URL.revokeObjectURL(url)
  }

  const actions = preview && (
    <div className="flex items-center gap-1.5">
      <Button size="sm" variant="ghost" onClick={copy} disabled={!json}>
        {copied ? (
          <Check className="h-3.5 w-3.5 text-ok" aria-hidden />
        ) : (
          <Copy className="h-3.5 w-3.5" aria-hidden />
        )}
        {t('app.copy')}
      </Button>
      <Button size="sm" variant="ghost" onClick={download} disabled={!json}>
        <Download className="h-3.5 w-3.5" aria-hidden />
        {t('app.download')}
      </Button>
    </div>
  )

  const body = (
    <PanelBody className="space-y-3">
      {!preview ? (
        <p className="text-xs text-ink-faint">{t('training.runPreview.empty')}</p>
      ) : (
        <>
          <SegmentedControl
            size="sm"
            aria-label={t('training.runPreview.title')}
            value={tab}
            onValueChange={setTab}
            options={[
              {
                value: 'json',
                label: 'config.json',
                icon: <FileJson className="h-3.5 w-3.5" aria-hidden />,
              },
              {
                value: 'container',
                label: t('training.runPreview.container'),
                icon: <Terminal className="h-3.5 w-3.5" aria-hidden />,
              },
              {
                value: 'env',
                label: t('training.runPreview.environment'),
                icon: <EyeOff className="h-3.5 w-3.5" aria-hidden />,
              },
            ]}
          />

          {tab === 'json' && (
            <pre
              data-testid="run-preview-json"
              className="max-h-104 overflow-auto rounded-panel border border-line bg-surface-sunken p-3 font-mono text-2xs leading-relaxed text-ink"
            >
              {json}
            </pre>
          )}

          {tab === 'container' && (
            <div className="space-y-3">
              <KeyValue
                columns={2}
                items={[
                  {
                    label: t('training.runPreview.image'),
                    value: <code className="font-mono text-xs">{preview.container.image}</code>,
                  },
                  {
                    label: t('training.runPreview.entrypoint'),
                    value: (
                      <code className="font-mono text-xs">{preview.container.entrypoint}</code>
                    ),
                  },
                  {
                    label: t('training.runPreview.queue'),
                    value: (
                      <Badge tone={preview.container.requires_gpu ? 'warn' : 'neutral'}>
                        {preview.container.queue}
                      </Badge>
                    ),
                  },
                  { label: t('training.runPreview.user'), value: preview.container.user },
                ]}
              />
              <div>
                <p className="label-caps mb-1.5">{t('training.runPreview.mounts')}</p>
                {preview.container.mounts.map((mount) => (
                  <p
                    key={mount.container}
                    className="rounded-sm border border-line bg-surface-sunken px-2.5 py-1.5 font-mono text-2xs text-ink-muted"
                  >
                    {mount.host} → {mount.container} ({mount.mode})
                  </p>
                ))}
              </div>
              <div>
                <p className="label-caps mb-1.5">{t('training.runPreview.exitCodes')}</p>
                <div className="grid gap-1 sm:grid-cols-2">
                  {Object.entries(preview.container.exit_codes).map(([code, meaning]) => (
                    <p key={code} className="text-2xs text-ink-muted">
                      <span className="font-mono text-ink">{code}</span> —{' '}
                      {exitCodeText(code, meaning)}
                    </p>
                  ))}
                </div>
              </div>
              <p className="text-2xs leading-relaxed text-ink-faint">
                {preview.container.network_item
                  ? runPreviewText(preview.container.network_item)
                  : preview.container.network}
              </p>
            </div>
          )}

          {tab === 'env' && (
            <div className="space-y-2">
              <Alert tone="info">{t('training.runPreview.secretsHidden')}</Alert>
              <div className="overflow-x-auto">
                <table className="w-full text-xs">
                  <tbody>
                    {preview.environment.map((entry) => (
                      <tr key={entry.name} className="border-b border-line/60 last:border-0">
                        <td className="py-1.5 pr-3 align-top font-mono text-ink">{entry.name}</td>
                        <td className="py-1.5 align-top">
                          {entry.secret ? (
                            <Badge tone={entry.configured === false ? 'danger' : 'neutral'}>
                              {t('training.runPreview.hidden')}
                            </Badge>
                          ) : (
                            <span
                              className={cn(
                                'font-mono text-ink-muted',
                                !entry.value && 'text-ink-faint',
                              )}
                            >
                              {entry.value || '—'}
                            </span>
                          )}
                          {entry.note && (
                            <span className="mt-0.5 block text-2xs text-ink-faint">
                              {runPreviewText({ code: entry.note_code, message: entry.note })}
                            </span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          <ul className="space-y-1 border-t border-line pt-2.5">
            {(preview.note_items ?? preview.notes.map((message) => ({ code: '', message }))).map(
              (note) => (
                <li
                  key={note.message}
                  className="flex gap-1.5 text-2xs leading-relaxed text-ink-faint"
                >
                  <span className="mt-1.5 h-0.5 w-0.5 shrink-0 rounded-full bg-ink-faint" />
                  {runPreviewText(note)}
                </li>
              ),
            )}
          </ul>
        </>
      )}
    </PanelBody>
  )

  if (collapsible) {
    return (
      <CollapsiblePanel
        className={className}
        title={t('training.runPreview.title')}
        description={t('training.runPreview.description')}
      >
        {actions && <div className="flex justify-end px-4 pt-3">{actions}</div>}
        {body}
      </CollapsiblePanel>
    )
  }

  return (
    <Panel className={className}>
      <PanelHeader
        title={t('training.runPreview.title')}
        description={t('training.runPreview.description')}
        actions={actions}
      />
      {body}
    </Panel>
  )
}
