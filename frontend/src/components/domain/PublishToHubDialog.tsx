import { AlertTriangle, ExternalLink, Globe, Lock, UploadCloud } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Link } from 'react-router-dom'
import {
  Alert,
  Badge,
  Button,
  Dialog,
  Field,
  Input,
  SegmentedControl,
  Select,
  Switch,
  toast,
} from '@/components/ui'
import { useCreateExport, usePublishReadiness } from '@/hooks/queries'
import { useRequestApproval } from '@/hooks/enterprise'
import { ApiError } from '@/lib/api'
import { hubBlockerText } from '@/lib/serverText'
import { ConfirmActionDialog } from './ConfirmDialog'
import type { Uuid } from '@/lib/types'

/**
 * Publishing to the Hugging Face Hub.
 *
 * Publishing is an irreversible exposure: even if the repo is deleted, the
 * weights may already have been downloaded and cached. So the form:
 *  - shows the blockers BEFOREHAND (no token, unknown license, mock version),
 *  - selects a PRIVATE repo by default,
 *  - asks for the public choice with an explicit warning.
 */
export function PublishToHubDialog({
  open,
  onClose,
  versionId,
  defaultRepoName,
  twoPerson = false,
}: {
  open: boolean
  onClose: () => void
  versionId: Uuid
  defaultRepoName?: string
  /** If the project has the two-person rule, the publish becomes an APPROVAL REQUEST. */
  twoPerson?: boolean
}) {
  const { t } = useTranslation()
  const { data: readiness, isLoading } = usePublishReadiness(open ? versionId : undefined)
  const createExport = useCreateExport()
  const requestApproval = useRequestApproval()

  const [repoId, setRepoId] = useState('')
  const [source, setSource] = useState('adapter')
  const [isPrivate, setIsPrivate] = useState(true)
  const [createPr, setCreatePr] = useState(false)
  const [commitMessage, setCommitMessage] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [confirmOpen, setConfirmOpen] = useState(false)

  useEffect(() => {
    if (!open) return
    setRepoId((current) => current || (defaultRepoName ? `/${defaultRepoName}` : ''))
    setError(null)
  }, [defaultRepoName, open])

  const blockers = readiness?.blockers ?? []
  const errors = blockers.filter((blocker) => blocker.severity === 'error')
  const warnings = blockers.filter((blocker) => blocker.severity === 'warning')
  const sources = readiness?.available_sources ?? ['adapter']

  const repoValid = useMemo(() => /^[\w.-]+\/[\w.-]+$/.test(repoId.trim()), [repoId])
  const canSubmit = Boolean(readiness?.can_publish) && repoValid && !createExport.isPending

  /** The only action that leaves the network and is irreversible; needs a second confirmation. */
  async function submit() {
    setError(null)
    setConfirmOpen(false)
    const config = {
      repo_id: repoId.trim(),
      source,
      private: isPrivate,
      create_pr: createPr,
      commit_message: commitMessage.trim() || undefined,
    }
    try {
      if (twoPerson) {
        await requestApproval.mutateAsync({
          action: 'model_version.publish',
          model_version_id: versionId,
          config,
        })
        toast('ok', t('enterprise.approvals.requested'), t('enterprise.approvals.requestedHint'))
        onClose()
        return
      }
      await createExport.mutateAsync({
        model_version_id: versionId,
        target: 'huggingface-hub',
        config,
      })
      toast('ok', t('exports.publish.queued'))
      onClose()
    } catch (exception) {
      if (exception instanceof ApiError && exception.code === 'two_person_rule') {
        setError(t('enterprise.approvals.ruleActive'))
        return
      }
      setError(exception instanceof ApiError ? exception.message : t('errors.unknown'))
    }
  }

  return (
    <>
      <Dialog
        open={open}
        onClose={onClose}
        size="md"
        title={t('exports.publish.title')}
        description={t('exports.publish.description')}
        footer={
          <div className="flex flex-wrap justify-end gap-2">
            <Button variant="ghost" onClick={onClose}>
              {t('app.cancel')}
            </Button>
            <Button
              variant={isPrivate ? 'primary' : 'danger'}
              disabled={!canSubmit}
              loading={createExport.isPending || requestApproval.isPending}
              onClick={() => setConfirmOpen(true)}
            >
              <UploadCloud className="h-3.5 w-3.5" aria-hidden />
              {twoPerson
                ? t('enterprise.approvals.request')
                : isPrivate
                  ? t('exports.publish.submit')
                  : t('exports.publish.submitPublic')}
            </Button>
          </div>
        }
      >
        <div className="space-y-4">
          {isLoading && <p className="text-xs text-ink-faint">{t('app.loading')}</p>}
          {twoPerson && (
            <Alert tone="security" title={t('enterprise.approvals.ruleTitle')}>
              {t('enterprise.approvals.ruleHintPublish')}
            </Alert>
          )}

          {errors.map((blocker) => (
            <Alert key={blocker.code} tone="danger" title={t('exports.publish.blocked')}>
              {hubBlockerText(blocker)}
              {blocker.code === 'hf_publish_token_missing' && (
                <Link
                  to="/app/settings"
                  className="ml-1 inline-flex items-center gap-1 underline underline-offset-2"
                >
                  {t('settings.credentials.title')}
                  <ExternalLink className="h-3 w-3" aria-hidden />
                </Link>
              )}
            </Alert>
          ))}
          {warnings.map((blocker) => (
            <Alert key={blocker.code} tone="warn">
              {hubBlockerText(blocker)}
            </Alert>
          ))}

          <Field
            label={t('exports.publish.repoId')}
            hint={t('exports.publish.repoIdHint')}
            error={repoId && !repoValid ? t('exports.publish.repoIdInvalid') : undefined}
            required
          >
            <Input
              value={repoId}
              onChange={(event) => setRepoId(event.target.value)}
              placeholder="org/model-name"
              autoComplete="off"
              spellCheck={false}
            />
          </Field>

          <Field label={t('exports.publish.source')} hint={t('exports.publish.sourceHint')}>
            <Select
              value={source}
              onChange={(event) => setSource(event.target.value)}
              aria-label={t('exports.publish.source')}
            >
              {sources.map((item) => (
                <option key={item} value={item}>
                  {t(`exports.publish.sources.${item}`, { defaultValue: item })}
                </option>
              ))}
            </Select>
          </Field>

          <Field label={t('exports.publish.visibility')}>
            <SegmentedControl
              value={isPrivate ? 'private' : 'public'}
              onValueChange={(value) => setIsPrivate(value === 'private')}
              aria-label={t('exports.publish.visibility')}
              options={[
                {
                  value: 'private',
                  label: t('exports.publish.private'),
                  icon: <Lock className="h-3.5 w-3.5" aria-hidden />,
                },
                {
                  value: 'public',
                  label: t('exports.publish.public'),
                  icon: <Globe className="h-3.5 w-3.5" aria-hidden />,
                },
              ]}
            />
          </Field>

          {!isPrivate && (
            <Alert tone="danger" title={t('exports.publish.publicWarningTitle')}>
              <span className="inline-flex items-start gap-1.5">
                <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden />
                {t('exports.publish.publicWarning')}
              </span>
            </Alert>
          )}

          <Field label={t('exports.publish.commitMessage')}>
            <Input
              value={commitMessage}
              onChange={(event) => setCommitMessage(event.target.value)}
              placeholder="Upload from Akort"
              maxLength={200}
            />
          </Field>

          <Switch
            checked={createPr}
            onChange={(event) => setCreatePr(event.target.checked)}
            label={t('exports.publish.createPr')}
            description={t('exports.publish.createPrHint')}
          />

          <div className="rounded-panel border border-line bg-surface-sunken px-3 py-2.5">
            <p className="label-caps mb-1">{t('exports.publish.included')}</p>
            <ul className="space-y-0.5 text-2xs text-ink-muted">
              <li>· {t('exports.publish.includedWeights')}</li>
              <li>· {t('exports.publish.includedCard')}</li>
              <li>· {t('exports.publish.includedLicense')}</li>
            </ul>
          </div>

          {readiness && !isLoading && errors.length === 0 && (
            <Badge tone="ok">{t('exports.publish.ready')}</Badge>
          )}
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
