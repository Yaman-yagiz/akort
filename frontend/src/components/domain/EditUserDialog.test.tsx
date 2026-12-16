import { screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'
import i18n from '@/i18n'
import { apiError, stubApi } from '@/components/domain/lifecycle.testing'
import { renderWithProviders } from '@/test/utils'
import type { User } from '@/lib/types'
import { EditUserDialog } from './EditUserDialog'

const t = (key: string) => i18n.t(key)

const USER: User = {
  id: 'u-2',
  email: 'ayse@ofis.lab',
  display_name: 'Ayşe',
  is_active: true,
  last_login_at: null,
  roles: ['researcher'],
  auth_provider: 'local',
  mfa_enabled: false,
} as User

function mount(user: User, onSaved = vi.fn()) {
  const onClose = vi.fn()
  renderWithProviders(<EditUserDialog user={user} onClose={onClose} onSaved={onSaved} />)
  return { onClose, onSaved }
}

describe('Kullanici duzenleme', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('degisiklik yokken kaydet kapali; yalnizca degisen alanlar gonderilir', async () => {
    const { calls } = stubApi({ [`PATCH /v1/users/${USER.id}`]: { ...USER, is_active: false } })
    const { onClose, onSaved } = mount(USER)
    const save = screen.getByRole('button', { name: t('app.save') })
    expect(save).toBeDisabled()

    await userEvent.click(screen.getByRole('switch', { name: new RegExp(t('settings.active')) }))
    await userEvent.click(save)
    await waitFor(() => expect(onSaved).toHaveBeenCalled())
    expect(onClose).toHaveBeenCalled()
    const call = calls.find((c) => c.method === 'PATCH')
    expect(call?.body).toEqual({ is_active: false })
  })

  it('rol ve parola sifirlama; kisa parola kaydi engeller', async () => {
    const { calls } = stubApi({ [`PATCH /v1/users/${USER.id}`]: USER })
    mount(USER)
    // Kuresel roller birden fazla secilebilir (RBAC): arastirmaciyi birak, izleyici ver.
    await userEvent.click(screen.getByRole('switch', { name: t('settings.roleNames.researcher') }))
    await userEvent.click(screen.getByRole('switch', { name: t('settings.roleNames.viewer') }))
    const password = screen.getByLabelText(t('settings.resetPassword'))
    await userEvent.type(password, 'kisa')
    expect(screen.getByRole('button', { name: t('app.save') })).toBeDisabled()
    await userEvent.type(password, 'yeterli-parola')
    await userEvent.click(screen.getByRole('button', { name: t('app.save') }))
    await waitFor(() => expect(calls.some((c) => c.method === 'PATCH')).toBe(true))
    expect(calls.find((c) => c.method === 'PATCH')?.body).toEqual({
      roles: ['viewer'],
      password: 'kisayeterli-parola',
    })
  })

  it('ad degisikligi kirpilarak gonderilir; bos ad kaydi engeller', async () => {
    const { calls } = stubApi({ [`PATCH /v1/users/${USER.id}`]: USER })
    const { onSaved } = mount(USER)
    const name = screen.getByLabelText(`${t('settings.displayName')}*`)
    await userEvent.clear(name)
    expect(screen.getByRole('button', { name: t('app.save') })).toBeDisabled()
    await userEvent.type(name, '  Ayşe Kaya  ')
    await userEvent.click(screen.getByRole('button', { name: t('app.save') }))
    await waitFor(() => expect(onSaved).toHaveBeenCalled())
    expect(calls.find((c) => c.method === 'PATCH')?.body).toEqual({ display_name: 'Ayşe Kaya' })
  })

  it('SSO hesabinda parola alani yok', () => {
    stubApi({})
    mount({ ...USER, auth_provider: 'oidc' } as User)
    expect(screen.queryByLabelText(t('settings.resetPassword'))).toBeNull()
    expect(screen.getByText(t('settings.ssoPasswordNote'))).toBeInTheDocument()
  })

  it('son yonetici reddi kullaniciya gosterilir', async () => {
    stubApi({
      [`PATCH /v1/users/${USER.id}`]: () =>
        apiError(409, 'last_admin', 'Son yonetici pasife alinamaz.'),
    })
    const { onSaved } = mount({ ...USER, roles: ['admin'] } as User)
    await userEvent.click(screen.getByRole('switch', { name: new RegExp(t('settings.active')) }))
    await userEvent.click(screen.getByRole('button', { name: t('app.save') }))
    // Bilinen hata kodu arayuz dilindeki metinle gosterilir.
    expect(await screen.findByText(i18n.t('errors.last_admin'))).toBeInTheDocument()
    expect(onSaved).not.toHaveBeenCalled()
  })

  it('ozel kuresel roller de secilir; rol kalmazsa kaydet kapali', async () => {
    const { calls } = stubApi({
      '/v1/roles': [
        {
          id: 'r1',
          name: 'ml-reviewer',
          scope: 'global',
          title: 'ML gozden gecirici',
          description: null,
          permissions: ['audit:read'],
          is_builtin: false,
          read_only: true,
          assigned: 0,
        },
      ],
      [`PATCH /v1/users/${USER.id}`]: USER,
    })
    mount(USER)
    const custom = await screen.findByRole('switch', { name: 'ML gozden gecirici' })
    await userEvent.click(screen.getByRole('switch', { name: t('settings.roleNames.researcher') }))
    expect(screen.getByRole('button', { name: t('app.save') })).toBeDisabled()
    await userEvent.click(custom)
    await userEvent.click(screen.getByRole('button', { name: t('app.save') }))
    await waitFor(() => expect(calls.some((c) => c.method === 'PATCH')).toBe(true))
    expect(calls.find((c) => c.method === 'PATCH')?.body).toEqual({ roles: ['ml-reviewer'] })
  })
})
