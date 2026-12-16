import { useEffect, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Alert, Button, Checkbox, Dialog, Field, Input, Switch, toast } from '@/components/ui'
import { useRoles } from '@/hooks/enterprise'
import { ApiError, api } from '@/lib/api'
import { globalRoleOptions, roleTitle } from '@/lib/roles'
import type { User } from '@/lib/types'

/**
 * Yonetici: kullanicinin adi, rolu, aktifligi ve (yerel hesapta) parolasi.
 *
 * Eskiden bu islemler yalnizca API ile (`PATCH /users/{id}`) yapilabiliyordu;
 * isten ayrilan birini pasife almak icin arayuzde dugme yoktu. Yalnizca
 * DEGISEN alanlar gonderilir: rol degismediyse rol degisikligi denetime
 * yazilmaz. Pasif kullanicinin oturumu da API token'i da hemen reddedilir;
 * yonetici parolayi sifirlarsa kullanicinin butun oturumlari kapanir. Son
 * yoneticiyi pasife alma ya da rolunu dusurme sunucuda reddedilir.
 */
export function EditUserDialog({
  user,
  onClose,
  onSaved,
}: {
  user: User | null
  onClose: () => void
  onSaved: () => void
}) {
  const { t } = useTranslation()
  const [name, setName] = useState('')
  // Kuresel roller (birden fazla olabilir: ornegin arastirmaci + guvenlik denetcisi).
  // Pencere acikken (yalnizca kullanici yoneticisi acar) rol listesi istenir.
  const { data: roleRecords } = useRoles(user !== null)
  const [roles, setRoles] = useState<string[]>([])
  const [active, setActive] = useState(true)
  const [password, setPassword] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [saving, setSaving] = useState(false)
  const local = !user?.auth_provider || user.auth_provider === 'local'
  const currentRoles = [...(user?.roles ?? [])].sort().join(',')

  useEffect(() => {
    if (!user) return
    setName(user.display_name)
    setRoles(currentRoles ? currentRoles.split(',') : [])
    setActive(user.is_active)
    setPassword('')
    setError(null)
  }, [user, currentRoles])

  if (!user) return null

  const patch: Record<string, unknown> = {}
  if (name.trim() && name.trim() !== user.display_name) patch.display_name = name.trim()
  if ([...roles].sort().join(',') !== currentRoles) patch.roles = [...roles].sort()
  if (active !== user.is_active) patch.is_active = active
  if (local && password) patch.password = password
  const passwordTooShort = password.length > 0 && password.length < 8
  const changed = Object.keys(patch).length > 0

  async function save() {
    if (!user) return
    setSaving(true)
    setError(null)
    try {
      await api.patch(`/v1/users/${user.id}`, patch)
      toast('ok', t('settings.userUpdated'))
      onSaved()
      onClose()
    } catch (exception) {
      setError(exception instanceof ApiError ? exception.message : t('errors.unknown'))
    } finally {
      setSaving(false)
    }
  }

  return (
    <Dialog
      open
      onClose={onClose}
      title={t('settings.editUser')}
      description={user.email}
      footer={
        <>
          <Button variant="ghost" onClick={onClose}>
            {t('app.cancel')}
          </Button>
          <Button
            variant="primary"
            disabled={!changed || passwordTooShort || !name.trim() || roles.length === 0}
            loading={saving}
            onClick={() => void save()}
          >
            {t('app.save')}
          </Button>
        </>
      }
    >
      <div className="space-y-4">
        {error && <Alert tone="danger">{error}</Alert>}
        <Field label={t('settings.displayName')} required>
          <Input value={name} onChange={(event) => setName(event.target.value)} maxLength={120} />
        </Field>
        <Field label={t('settings.roles')} hint={t('settings.roleHint')}>
          <div className="grid gap-1.5 sm:grid-cols-2" data-testid="user-roles">
            {globalRoleOptions(roleRecords).map((item) => (
              <Checkbox
                key={item}
                checked={roles.includes(item)}
                onChange={(event) =>
                  setRoles((current) =>
                    event.target.checked
                      ? [...current, item]
                      : current.filter((existing) => existing !== item),
                  )
                }
                label={roleTitle(t, 'global', item, roleRecords)}
              />
            ))}
          </div>
        </Field>
        <Switch
          checked={active}
          onChange={(event) => setActive(event.target.checked)}
          label={t('settings.active')}
          description={t('settings.activeHint')}
        />
        {local ? (
          <Field
            label={t('settings.resetPassword')}
            hint={t('settings.resetPasswordHint')}
            error={passwordTooShort ? t('auth.passwordMin') : undefined}
          >
            <Input
              type="password"
              autoComplete="new-password"
              value={password}
              onChange={(event) => setPassword(event.target.value)}
            />
          </Field>
        ) : (
          <p className="text-2xs text-ink-faint">{t('settings.ssoPasswordNote')}</p>
        )}
      </div>
    </Dialog>
  )
}
