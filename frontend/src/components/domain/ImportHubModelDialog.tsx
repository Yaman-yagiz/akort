import { AlertTriangle, Download, Lock, Search } from 'lucide-react'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Alert, Badge, Button, Dialog, Field, Input, toast } from '@/components/ui'
import { useImportHubModel, useInspectHubModel } from '@/hooks/queries'
import { ApiError } from '@/lib/api'
import { formatNumber } from '@/lib/format'
import type { HubImportPreview } from '@/lib/types'

/**
 * Adding a model from Hugging Face to the base model catalogue.
 *
 * Two steps: first the repo is INSPECTED (no weights are downloaded, only
 * `config.json` is read), the user sees what will be written, then confirms.
 * Since the capacity estimator has to know the architecture, missing fields
 * are reported at this step - not after the model is in the catalogue.
 */
export function ImportHubModelDialog({ open, onClose }: { open: boolean; onClose: () => void }) {
  const { t } = useTranslation()
  const [repoId, setRepoId] = useState('')
  const [preview, setPreview] = useState<HubImportPreview | null>(null)
  const [error, setError] = useState<string | null>(null)
  const inspect = useInspectHubModel()
  const importModel = useImportHubModel()

  const reset = () => {
    setRepoId('')
    setPreview(null)
    setError(null)
    onClose()
  }

  const fail = (exception: unknown) =>
    setError(exception instanceof ApiError ? exception.message : t('errors.unknown'))

  const rows: Array<[string, string]> = preview
    ? [
        ['family', preview.family],
        [t('hardware.model.paramCount'), formatNumber(preview.param_count)],
        ['context_length', formatNumber(preview.context_length)],
        [t('hardware.model.hiddenSize'), String(preview.hidden_size ?? '—')],
        [t('hardware.model.numLayers'), String(preview.num_layers ?? '—')],
        [
          `${t('hardware.model.attentionHeads')} / KV`,
          `${preview.num_attention_heads ?? '—'} / ${preview.num_key_value_heads ?? '—'}`,
        ],
        [t('hardware.model.vocabSize'), formatNumber(preview.vocab_size ?? 0)],
        ['license', preview.license ?? '—'],
      ]
    : []

  return (
    <Dialog
      open={open}
      onClose={reset}
      title={t('hardware.import.title')}
      description={t('hardware.import.subtitle')}
    >
      <div className="space-y-3">
        <Field label={t('hardware.import.repoId')} hint={t('hardware.import.repoIdHint')}>
          <div className="flex gap-2">
            <Input
              value={repoId}
              onChange={(event) => setRepoId(event.target.value)}
              placeholder="Qwen/Qwen2.5-1.5B-Instruct"
              onKeyDown={(event) => {
                if (event.key !== 'Enter' || !repoId.trim()) return
                event.preventDefault()
                setError(null)
                inspect.mutateAsync(repoId.trim()).then(setPreview).catch(fail)
              }}
            />
            <Button
              variant="secondary"
              disabled={!repoId.trim()}
              loading={inspect.isPending}
              onClick={async () => {
                setError(null)
                setPreview(null)
                try {
                  setPreview(await inspect.mutateAsync(repoId.trim()))
                } catch (exception) {
                  fail(exception)
                }
              }}
            >
              <Search className="h-3.5 w-3.5" aria-hidden />
              {t('hardware.import.inspect')}
            </Button>
          </div>
        </Field>

        {error && <Alert tone="danger">{error}</Alert>}

        {preview && (
          <>
            <div className="rounded-panel border border-line bg-surface-sunken px-3 py-2.5">
              <p className="flex flex-wrap items-center gap-2 text-sm text-ink">
                {preview.display_name}
                <Badge>{preview.modality}</Badge>
                {preview.requires_hf_token && (
                  <Badge tone="warn">
                    <Lock className="h-3 w-3" aria-hidden /> {t('hardware.import.gated')}
                  </Badge>
                )}
                {preview.already_exists && (
                  <Badge tone="warn">{t('hardware.import.alreadyExists')}</Badge>
                )}
              </p>
              <dl className="mt-2 grid grid-cols-2 gap-x-4 gap-y-1 sm:grid-cols-3">
                {rows.map(([label, value]) => (
                  <div key={label} className="min-w-0">
                    <dt className="label-caps">{label}</dt>
                    <dd className="truncate font-mono text-2xs text-ink-muted">{value}</dd>
                  </div>
                ))}
              </dl>
              <p className="mt-2 flex flex-wrap gap-1">
                {preview.task_types.map((task) => (
                  <Badge key={task} tone="ok">
                    {task}
                  </Badge>
                ))}
              </p>
            </div>

            {/* The capacity estimate does not work without these fields; the user must
                see this BEFORE adding to the catalogue. */}
            {preview.missing_for_vram.length > 0 && (
              <Alert tone="warn">
                <AlertTriangle className="h-3.5 w-3.5" aria-hidden />
                {t('hardware.import.missingFields', {
                  fields: preview.missing_for_vram.join(', '),
                })}
              </Alert>
            )}

            {preview.requires_hf_token && (
              <Alert tone="info">{t('hardware.import.gatedHint')}</Alert>
            )}

            <Alert tone="info">{t('hardware.import.notVerified')}</Alert>
          </>
        )}

        <div className="flex justify-end gap-2 pt-1">
          <Button variant="ghost" onClick={reset}>
            {t('app.cancel')}
          </Button>
          <Button
            variant="primary"
            disabled={!preview}
            loading={importModel.isPending}
            onClick={async () => {
              if (!preview) return
              setError(null)
              try {
                await importModel.mutateAsync({
                  repo_id: preview.hf_id,
                  overwrite: preview.already_exists,
                })
                toast('ok', t('hardware.import.done', { name: preview.display_name }))
                reset()
              } catch (exception) {
                fail(exception)
              }
            }}
          >
            <Download className="h-3.5 w-3.5" aria-hidden />
            {preview?.already_exists
              ? t('hardware.import.refresh')
              : t('hardware.import.addToCatalog')}
          </Button>
        </div>
      </div>
    </Dialog>
  )
}
