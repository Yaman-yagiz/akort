import { screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { RequirePermission } from './AppShell'
import i18n from '@/i18n'
import { useAuthStore } from '@/store/auth'
import { renderWithProviders } from '@/test/utils'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

function signIn(roles: string[]) {
  useAuthStore.setState({
    user: {
      id: 'u-izleyici',
      email: 'izleyici@example.com',
      display_name: 'Izleyici',
      is_active: true,
      last_login_at: null,
      roles,
    } as never,
    isReady: true,
  })
}

describe('Sayfa duzeyinde yetki', () => {
  it('yetkisi olmayan kullanici formu degil, h1 basligiyla nedenini gorur', () => {
    signIn(['viewer'])
    renderWithProviders(
      <RequirePermission permission="training:run">
        <p>yeni egitim formu</p>
      </RequirePermission>,
    )
    expect(
      screen.getByRole('heading', { level: 1, name: t('app.unauthorizedTitle') }),
    ).toBeInTheDocument()
    expect(screen.queryByText('yeni egitim formu')).toBeNull()
  })

  it('yetkisi olan kullanici sayfanin kendisini gorur', () => {
    signIn(['admin'])
    renderWithProviders(
      <RequirePermission permission="training:run">
        <p>yeni egitim formu</p>
      </RequirePermission>,
    )
    expect(screen.getByText('yeni egitim formu')).toBeInTheDocument()
  })
})
