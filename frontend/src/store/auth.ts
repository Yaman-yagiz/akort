import { create } from 'zustand'
import { persist } from 'zustand/middleware'
import { api, tokenStorage } from '@/lib/api'
import {
  LEGACY_RESEARCHER_PERMISSIONS,
  PROJECT_WRITE_PERMISSIONS,
  hasPermission,
} from '@/lib/permissions'
import { useInferenceChatStore } from '@/store/inferenceChat'
import { useUiStore } from '@/store/ui'
import type { MfaChallenge, RoleName, TokenResponse, User } from '@/lib/types'

interface AuthState {
  user: User | null
  isReady: boolean
  /**
   * Parola girisi. Iki adimli dogrulama gerekiyorsa oturum ACILMAZ ve ara
   * belirtec doner; giris ekrani ikinci adimi (ya da kurulumu) yurutur ve
   * `completeLogin` ile bitirir.
   */
  login: (email: string, password: string) => Promise<MfaChallenge | null>
  completeLogin: (response: TokenResponse) => void
  /** SSO donusu: URL'deki tek kullanimlik devir kodunu oturuma cevirir. */
  loginWithSso: (code: string) => Promise<void>
  logout: () => Promise<void>
  loadSession: () => Promise<void>
  /** `/auth/me` ile yetkileri tazeler; basarisizsa oturuma dokunmaz. */
  refreshPermissions: () => Promise<void>
  hasRole: (...roles: RoleName[]) => boolean
  /**
   * Yetki var mi (RBAC; sunucunun `/auth/me` yaniti). `projectId` verilmezse
   * etkin proje, `null` ise herhangi bir proje. Arayuz yalnizca gosterir;
   * karar sunucudadir.
   */
  can: (permission: string, projectId?: string | null) => boolean
  /** Bu projede (verilmezse etkin projede) okuma disinda bir yetki var mi. */
  canWrite: (projectId?: string | null) => boolean
}

/** Yetki listesi gelmemis eski oturum: eski rol kurali (yonetici her sey, arastirmaci yazar). */
function legacyCan(user: User, permission: string): boolean {
  if (user.roles.includes('admin')) return true
  if (permission === 'project:read' || permission === 'infrastructure:read') return true
  return user.roles.includes('researcher') && LEGACY_RESEARCHER_PERMISSIONS.has(permission)
}

export const useAuthStore = create<AuthState>()(
  persist(
    (set, get) => ({
      user: null,
      isReady: false,

      async login(email, password) {
        const response = await api.post<TokenResponse | MfaChallenge>('/v1/auth/login', {
          email,
          password,
        })
        if ('mfa_required' in response && response.mfa_required) return response
        get().completeLogin(response as TokenResponse)
        return null
      },

      completeLogin(response) {
        tokenStorage.set(response)
        set({ user: response.user, isReady: true })
        // Giris yaniti yetkileri tasimaz: `/auth/me` ile tamamlanir.
        void get().refreshPermissions()
      },

      async loginWithSso(code) {
        const response = await api.post<TokenResponse>('/v1/auth/oidc/exchange', { code })
        tokenStorage.set(response)
        set({ user: response.user, isReady: true })
        void get().refreshPermissions()
      },

      async logout() {
        try {
          await api.post('/v1/auth/logout', { refresh_token: tokenStorage.refresh ?? '' })
        } catch {
          // Sunucuya ulasilamasa da yerel oturum kapatilir.
        }
        tokenStorage.clear()
        // Cikarim sohbetleri sekmede kalmaz: ayni sekmede sonra giris yapan
        // kisi onlari gormemeli (anahtar zaten kullaniciya ozel).
        useInferenceChatStore.getState().clearAll()
        set({ user: null })
      },

      async loadSession() {
        if (!tokenStorage.access) {
          set({ user: null, isReady: true })
          return
        }
        try {
          const user = await api.get<User>('/v1/auth/me')
          set({ user, isReady: true })
        } catch {
          tokenStorage.clear()
          set({ user: null, isReady: true })
        }
      },

      async refreshPermissions() {
        if (!tokenStorage.access) return
        try {
          const me = await api.get<User>('/v1/auth/me')
          const current = get().user
          if (current && current.id === me.id) set({ user: me })
        } catch {
          // Yetkiler gelmezse eski rol kurali gecerli kalir (`legacyCan`).
        }
      },

      hasRole(...roles) {
        const user = get().user
        if (!user) return false
        if (user.roles.includes('admin')) return true
        return roles.some((role) => user.roles.includes(role))
      },

      can(permission, projectId) {
        const user = get().user
        if (!user) return false
        if (!user.permissions) return legacyCan(user, permission)
        const scope = projectId === undefined ? useUiStore.getState().activeProjectId : projectId
        return hasPermission(user.permissions, permission, scope)
      },

      canWrite(projectId) {
        const { can } = get()
        return PROJECT_WRITE_PERMISSIONS.some((permission) => can(permission, projectId))
      },
    }),
    {
      name: 'akort.auth',
      partialize: (state) => ({ user: state.user }),
    },
  ),
)

/**
 * Satir satir yetki (liste satirlari kendi projesinde denetlenir). Kullanici ya
 * da yetkileri degisince bilesen yeniden cizilir.
 */
export function useCan(): AuthState['can'] {
  useAuthStore((state) => state.user)
  return useAuthStore.getState().can
}
