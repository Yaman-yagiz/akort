import { useEffect, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Alert, Button, Dialog, Field, Input, Textarea } from '@/components/ui'

/**
 * Yikici islemler icin dogrulama akisi (Bolum 13.2):
 * kaynak adinin elle yazilmasi + gerekce.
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

  // Diyalog kapaninca alanlar temizlenir. Bilesen kapaliyken de MONTELI
  // kaldigi icin, vazgecip yeniden acan kullanici eski yazdigini buluyordu.
  useEffect(() => {
    if (open) return
    setValue('')
    setReason('')
  }, [open])

  return (
    // Aciklama yalnizca uyari kutusunda: basliga da verildiginde ayni
    // paragraf pencerede iki kez okunuyordu.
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
 * Ad yazdirmadan onay. Geri alinamaz ama "hangi kayit" sorusu olmayan
 * islemler icin: token silme, herkese acik yayinlama gibi.
 *
 * `window.confirm` yerine bunun kullanilmasinin sebebi yalnizca gorunum
 * degil: yerel diyalog temaya uymaz, ceviriye girmez, uzun aciklamayi
 * bicimlendiremez ve sonucun ne oldugunu anlatamaz.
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
  /** Islemden SONRA ne olacagi. Kullanici bunu bilerek onaylamali. */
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
