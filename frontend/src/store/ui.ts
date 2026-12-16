import { create } from 'zustand'
import { persist } from 'zustand/middleware'

export type Theme = 'dark' | 'light'
/**
 * Tablo yogunlugu. Rahat (~36 px satir) varsayilandir; siki, uzun listeleri
 * tarayan kullanici icindir. Bir tablo `dense` ile kendi yogunlugunu
 * acikca istiyorsa (donanim ayrintilari gibi) tercih onu ezmez: her
 * baglama ayni yogunluk uygulanmaz.
 */
export type Density = 'comfortable' | 'compact'

interface UiState {
  theme: Theme
  sidebarCollapsed: boolean
  activeProjectId: string | null
  logAutoScroll: boolean
  density: Density
  /** Yan menudeki katlanabilir "Yonetim" grubu acik mi (tercih hatirlanir). */
  adminNavOpen: boolean
  /** Panel yol haritasi karti proje basina gizlenebilir. */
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
