import { useEffect, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Alert, Button, Dialog, Field, Input, Textarea } from '@/components/ui'

/**
 * Confirmation flow for destructive actions (Section 13.2):
 * typing the resource name by hand + a reason.
 */
export function ConfirmDeleteDialog({
  open,
  onClose,
  onConfirm,
  title,
  description,
  expectedName,
  requireReason,
  loading,
}: {
  open: boolean
  onClose: () => void
  onConfirm: (confirmName: string, reason: string) => void
  title: string
  description: string
  expectedName: string
  requireReason?: boolean
  loading?: boolean
}) {
  const { t } = useTranslation()
  const [value, setValue] = useState('')
  const [reason, setReason] = useState('')
  const matches = value === expectedName

  // The fields are cleared when the dialog closes. Since the component stays MOUNTED
  // while closed, a user who cancelled and reopened found what they had typed before.
  useEffect(() => {
    if (open) return
    setValue('')
    setReason('')
  }, [open])

  return (
    // The description only goes in the warning box: when it was also given to the
    // title, the same paragraph was read twice in the dialog.
    <Dialog
      open={open}
      onClose={onClose}
      title={title}
      footer={
        <>
          <Button variant="ghost" onClick={onClose}>
            {t('app.cancel')}
          </Button>
          <Button
            variant="danger"
            disabled={!matches || (requireReason && reason.trim().length === 0)}
            loading={loading}
            onClick={() => onConfirm(value, reason)}
          >
            {t('app.confirm')}
          </Button>
        </>
      }
    >
      <div className="space-y-4">
        <Alert tone="danger">{description}</Alert>
        <Field
          label={
            <>
              {t('app.typeToConfirm')} <span className="font-mono text-signal">{expectedName}</span>
            </>
          }
          error={value && !matches ? t('validation.nameMismatch') : undefined}
          required
        >
          <Input
            value={value}
            onChange={(event) => setValue(event.target.value)}
            autoComplete="off"
            spellCheck={false}
          />
        </Field>
        {requireReason && (
          <Field label={t('training.cancelReason')} required>
            <Textarea value={reason} onChange={(event) => setReason(event.target.value)} rows={2} />
          </Field>
        )}
      </div>
    </Dialog>
  )
}

/**
 * Confirmation without typing the name. For actions that cannot be undone but
 * have no "which record" question: deleting a token, publishing publicly, etc.
 *
 * Using this instead of `window.confirm` is not only about looks: the native
 * dialog does not follow the theme, is not translated, cannot format a long
 * description and cannot explain what the result is.
 */
export function ConfirmActionDialog({
  open,
  onClose,
  onConfirm,
  title,
  description,
  consequence,
  confirmLabel,
  loading,
}: {
  open: boolean
  onClose: () => void
  onConfirm: () => void
  title: string
  description: string
  /** What happens AFTER the action. The user should confirm knowing this. */
  consequence?: string
  confirmLabel?: string
  loading?: boolean
}) {
  const { t } = useTranslation()

  return (
    <Dialog
      open={open}
      onClose={onClose}
      title={title}
      footer={
        <>
          <Button variant="ghost" onClick={onClose}>
            {t('app.cancel')}
          </Button>
          <Button variant="danger" loading={loading} onClick={onConfirm}>
            {confirmLabel ?? t('app.confirm')}
          </Button>
        </>
      }
    >
      <div className="space-y-3">
        <Alert tone="danger">{description}</Alert>
        {consequence && <p className="text-xs leading-relaxed text-ink-muted">{consequence}</p>}
      </div>
    </Dialog>
  )
}
