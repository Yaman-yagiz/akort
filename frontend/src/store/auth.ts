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
   * Password login. If two-step verification is needed, the session is NOT
   * opened and an intermediate token is returned; the login screen runs the
   * second step (or the setup) and finishes with `completeLogin`.
   */
  login: (email: string, password: string) => Promise<MfaChallenge | null>
  completeLogin: (response: TokenResponse) => void
  /** SSO return: turns the single-use handoff code in the URL into a session. */
  loginWithSso: (code: string) => Promise<void>
  logout: () => Promise<void>
  loadSession: () => Promise<void>
  /** Refreshes permissions with `/auth/me`; on failure it leaves the session alone. */
  refreshPermissions: () => Promise<void>
  hasRole: (...roles: RoleName[]) => boolean
  /**
   * Whether a permission is held (RBAC; the server's `/auth/me` response). Without
   * `projectId` the active project, with `null` any project. The UI only
   * displays; the server decides.
   */
  can: (permission: string, projectId?: string | null) => boolean
  /** Whether there is any non-read permission in this project (the active one if not given). */
  canWrite: (projectId?: string | null) => boolean
}

/** Old session with no permission list: old role rule (admin: all, researcher: writes). */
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
        // The login response does not carry permissions: completed with `/auth/me`.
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
          // The local session is closed even if the server cannot be reached.
        }
        tokenStorage.clear()
        // Inference chats do not stay in the tab: a person who later signs in
        // in the same tab must not see them (the key is per user anyway).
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
          // If permissions do not arrive, the old role rule stays in effect (`legacyCan`).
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
 * Per-row permission (list rows are checked in their own project). The component
 * re-renders when the user or their permissions change.
 */
export function useCan(): AuthState['can'] {
  useAuthStore((state) => state.user)
  return useAuthStore.getState().can
}
