import { RefreshCw, UploadCloud } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { useTranslation } from 'react-i18next'
import {
  Alert,
  Button,
  Dialog,
  Field,
  Input,
  SegmentedControl,
  Switch,
  Textarea,
  toast,
} from '@/components/ui'
import { useCreateExport } from '@/hooks/queries'
import { ApiError, api } from '@/lib/api'
import { ConfirmActionDialog } from './ConfirmDialog'
import type { ExportJobDetail } from '@/lib/types'

const REPO_PATTERN = /^[\w.-]+\/[\w.-]+$/

/**
 * Publishes a GGUF series produced from a base model to the Hugging Face Hub.
 *
 * The model card is filled with the server's draft and edited before publishing:
 * the draft writes the file table, the measurement and the usage; the notices
 * and naming rules the license requires are specific to the model, and the
 * publisher completes them. The server streams the files one by one (a series
 * can be tens of GB).
 */
export function PublishGgufDialog({
  open,
  onClose,
  source,
}: {
  open: boolean
  onClose: () => void
  source: ExportJobDetail
}) {
  const { t } = useTranslation()
  const createExport = useCreateExport()
  const prefix = String(source.config_json.file_prefix ?? 'model')
  const [repoId, setRepoId] = useState('')
  const [isPrivate, setIsPrivate] = useState(true)
  const [gated, setGated] = useState(false)
  const [append, setAppend] = useState(false)
  const [card, setCard] = useState('')
  const [loadingDraft, setLoadingDraft] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [confirmOpen, setConfirmOpen] = useState(false)

  const repoValid = useMemo(() => REPO_PATTERN.test(repoId.trim()), [repoId])

  async function loadDraft(repo: string) {
    setLoadingDraft(true)
    setError(null)
    try {
      const draft = await api.get<{ markdown: string }>(
        `/v1/exports/${source.id}/hub-card-draft`,
        repo ? { repo_id: repo, ...(append ? { append: true } : {}) } : {},
      )
      setCard(draft.markdown)
    } catch (exception) {
      setError(exception instanceof ApiError ? exception.message : t('errors.unknown'))
    } finally {
      setLoadingDraft(false)
    }
  }

  useEffect(() => {
    if (open && !card) void loadDraft('')
    // The draft loads automatically only on first open; after that the user's edits are kept.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open])

  async function submit() {
    setConfirmOpen(false)
    setError(null)
    try {
      await createExport.mutateAsync({
        base_model_id: source.base_model_id,
        project_id: source.project_id,
        target: 'huggingface-hub',
        config: {
          repo_id: repoId.trim(),
          source_export_id: source.id,
          private: isPrivate,
          gated: !isPrivate && gated,
          append,
          model_card: card,
        },
      })
      toast('ok', t('exports.publish.queued'))
      onClose()
    } catch (exception) {
      setError(exception instanceof ApiError ? exception.message : t('errors.unknown'))
    }
  }

  const canSubmit = repoValid && card.trim().length > 0 && !createExport.isPending

  return (
    <>
      <Dialog
        open={open}
        onClose={onClose}
        size="xl"
        title={t('exports.publish.title')}
        description={t('exports.publishGguf.description')}
        footer={
          <div className="flex flex-wrap justify-end gap-2">
            <Button variant="ghost" onClick={onClose}>
              {t('app.cancel')}
            </Button>
            <Button
              variant={isPrivate ? 'primary' : 'danger'}
              disabled={!canSubmit}
              loading={createExport.isPending}
              onClick={() => setConfirmOpen(true)}
            >
              <UploadCloud className="h-3.5 w-3.5" aria-hidden />
              {isPrivate ? t('exports.publish.submit') : t('exports.publish.submitPublic')}
            </Button>
          </div>
        }
      >
        <div className="space-y-4">
          <Field
            label={t('exports.publish.repoId')}
            hint={t('exports.publishGguf.repoHint', { example: `${prefix}-GGUF` })}
            error={repoId && !repoValid ? t('exports.publish.repoIdInvalid') : undefined}
          >
            <Input
              value={repoId}
              placeholder={`username/${prefix}-GGUF`}
              onChange={(event) => setRepoId(event.target.value)}
            />
          </Field>
          <Field label={t('exports.publish.visibility')}>
            <SegmentedControl
              value={isPrivate ? 'private' : 'public'}
              onValueChange={(value) => setIsPrivate(value === 'private')}
              options={[
                { value: 'private', label: t('exports.publish.private') },
                { value: 'public', label: t('exports.publish.public') },
              ]}
            />
          </Field>
          {!isPrivate && (
            <>
              <Alert tone="warn" title={t('exports.publish.publicWarningTitle')}>
                {t('exports.publish.publicWarning')}
              </Alert>
              <Switch
                checked={gated}
                onChange={(event) => setGated(event.target.checked)}
                label={t('exports.publishGguf.gated')}
                description={t('exports.publishGguf.gatedHint')}
              />
            </>
          )}
          <Switch
            checked={append}
            onChange={(event) => setAppend(event.target.checked)}
            label={t('exports.publishGguf.append')}
            description={t('exports.publishGguf.appendHint')}
          />
          <Field label={t('exports.publishGguf.card')} hint={t('exports.publishGguf.cardHint')}>
            <Textarea
              value={card}
              onChange={(event) => setCard(event.target.value)}
              rows={18}
              className="font-mono text-2xs"
              spellCheck={false}
            />
          </Field>
          <Button
            size="sm"
            variant="ghost"
            loading={loadingDraft}
            disabled={!repoValid}
            onClick={() => void loadDraft(repoId.trim())}
          >
            <RefreshCw className="h-3.5 w-3.5" aria-hidden />
            {t('exports.publishGguf.redraft')}
          </Button>
          <Alert tone="info">{t('exports.publishGguf.streamed')}</Alert>
          {error && <Alert tone="danger">{error}</Alert>}
        </div>
      </Dialog>

      <ConfirmActionDialog
        open={confirmOpen}
        onClose={() => setConfirmOpen(false)}
        onConfirm={() => void submit()}
        title={isPrivate ? t('exports.publish.submit') : t('exports.publish.submitPublic')}
        description={
          isPrivate
            ? t('exports.publish.confirmPrivate', { repo: repoId.trim() })
            : t('exports.publish.confirmPublic', { repo: repoId.trim() })
        }
        consequence={isPrivate ? undefined : t('exports.publish.publicWarning')}
        confirmLabel={isPrivate ? t('exports.publish.submit') : t('exports.publish.submitPublic')}
        loading={createExport.isPending}
      />
    </>
  )
}
