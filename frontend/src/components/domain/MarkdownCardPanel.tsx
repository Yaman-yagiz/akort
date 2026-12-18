import { Pencil } from 'lucide-react'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Button, Field, Panel, PanelBody, PanelHeader, Textarea, toast } from '@/components/ui'
import { ApiError } from '@/lib/api'

/**
 * Markdown card that is generated automatically and can be edited by hand
 * (dataset card, model card). The edit is written ON TOP of the automatic text;
 * saving it empty returns to the automatic card.
 */
export function MarkdownCardPanel({
  title,
  generated,
  edited,
  canEdit,
  onSave,
}: {
  title: string
  generated: string
  edited: string | null
  canEdit: boolean
  /** Saves the edited text; an empty text removes the edit. */
  onSave: (markdown: string) => Promise<void>
}) {
  const { t } = useTranslation()
  const [editing, setEditing] = useState(false)
  const [draft, setDraft] = useState('')
  const [busy, setBusy] = useState(false)

  async function save(markdown: string) {
    setBusy(true)
    try {
      await onSave(markdown)
      toast('ok', t('dataOps.cardSaved'))
      setEditing(false)
    } catch (exception) {
      toast('danger', exception instanceof ApiError ? exception.message : t('errors.unknown'))
    } finally {
      setBusy(false)
    }
  }

  return (
    <Panel>
      <PanelHeader
        title={title}
        description={edited ? t('datasets.cardEdited') : t('datasets.cardGenerated')}
        actions={
          canEdit && !editing ? (
            <Button
              size="sm"
              variant="secondary"
              onClick={() => {
                setDraft(edited || generated)
                setEditing(true)
              }}
            >
              <Pencil className="h-3.5 w-3.5" aria-hidden />
              {t('datasets.cardEdit')}
            </Button>
          ) : undefined
        }
      />
      <PanelBody className="space-y-3">
        {editing ? (
          <>
            <Field label={t('datasets.cardEdit')}>
              <Textarea
                value={draft}
                onChange={(event) => setDraft(event.target.value)}
                rows={18}
                maxLength={200_000}
              />
            </Field>
            <div className="flex flex-wrap justify-end gap-2">
              {edited && (
                <Button variant="ghost" disabled={busy} onClick={() => void save('')}>
                  {t('dataOps.cardReset')}
                </Button>
              )}
              <Button variant="ghost" onClick={() => setEditing(false)}>
                {t('app.cancel')}
              </Button>
              <Button variant="primary" loading={busy} onClick={() => void save(draft)}>
                {t('dataOps.cardSave')}
              </Button>
            </div>
          </>
        ) : (
          <pre className="whitespace-pre-wrap font-mono text-2xs leading-relaxed text-ink-muted">
            {edited || generated || t('app.empty')}
          </pre>
        )}
      </PanelBody>
    </Panel>
  )
}
