import { create } from 'zustand'
import { persist } from 'zustand/middleware'

export type Theme = 'dark' | 'light'
/**
 * Table density. Comfortable (~36 px rows) is the default; compact is for
 * users scanning long lists. If a table explicitly asks for its own density
 * with `dense` (such as hardware details), the preference does not override
 * it: not every context gets the same density.
 */
export type Density = 'comfortable' | 'compact'

interface UiState {
  theme: Theme
  sidebarCollapsed: boolean
  activeProjectId: string | null
  logAutoScroll: boolean
  density: Density
  /** Is the collapsible "Yonetim" side-menu group open (the preference is remembered). */
  adminNavOpen: boolean
  /** The dashboard roadmap card can be hidden per project. */
  roadmapHidden: Record<string, boolean>
  setAdminNavOpen: (open: boolean) => void
  setRoadmapHidden: (projectId: string, hidden: boolean) => void
  setDensity: (density: Density) => void
  setTheme: (theme: Theme) => void
  toggleTheme: () => void
  toggleSidebar: () => void
  setActiveProject: (projectId: string | null) => void
  setLogAutoScroll: (value: boolean) => void
}

function applyTheme(theme: Theme) {
  const root = document.documentElement
  root.classList.toggle('dark', theme === 'dark')
  root.classList.toggle('light', theme === 'light')
}

export const useUiStore = create<UiState>()(
  persist(
    (set, get) => ({
      theme: 'dark',
      sidebarCollapsed: false,
      activeProjectId: null,
      logAutoScroll: true,
      density: 'comfortable',
      adminNavOpen: false,
      roadmapHidden: {},

      setAdminNavOpen(open) {
        set({ adminNavOpen: open })
      },
      setRoadmapHidden(projectId, hidden) {
        const next = { ...get().roadmapHidden }
        if (hidden) next[projectId] = true
        else delete next[projectId]
        set({ roadmapHidden: next })
      },
      setDensity(density) {
        set({ density })
      },
      setTheme(theme) {
        applyTheme(theme)
        set({ theme })
      },
      toggleTheme() {
        const next: Theme = get().theme === 'dark' ? 'light' : 'dark'
        applyTheme(next)
        set({ theme: next })
      },
      toggleSidebar() {
        set({ sidebarCollapsed: !get().sidebarCollapsed })
      },
      setActiveProject(projectId) {
        set({ activeProjectId: projectId })
      },
      setLogAutoScroll(value) {
        set({ logAutoScroll: value })
      },
    }),
    {
      name: 'akort.ui',
      onRehydrateStorage: () => (state) => {
        if (state) applyTheme(state.theme)
      },
    },
  ),
)
