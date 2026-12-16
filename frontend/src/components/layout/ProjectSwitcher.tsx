import { useEffect, useMemo } from 'react'
import { useTranslation } from 'react-i18next'
import { Link } from 'react-router-dom'
import { Select } from '@/components/ui'
import { useProjects } from '@/hooks/queries'
import { useUiStore } from '@/store/ui'

/**
 * Proje baglami. "Tum projeler" baglantisi buradadir: proje bir sayfa degil
 * baglamdir (Vercel/Linear kalibi); yonetim ekrani Yonetim grubunda da durur.
 */
export function ProjectSwitcher() {
  const { t } = useTranslation()
  const { data } = useProjects({ limit: 100 })
  const activeProjectId = useUiStore((state) => state.activeProjectId)
  const setActiveProject = useUiStore((state) => state.setActiveProject)

  const projects = useMemo(() => data?.items ?? [], [data])

  useEffect(() => {
    if (!data) return
    if (!activeProjectId && projects.length > 0) {
      setActiveProject(projects[0]!.id)
    }
    // Erisilemeyen proje (uyelikten cikarilan, silinen) secili kalmaz. Eskiden
    // kullanicinin hic projesi kalmayinca eski kimlik kaliyordu: her sayfa ve her
    // menu yoklamasi 403 aliyor, her ret denetime "erisim reddi" yaziliyordu.
    if (activeProjectId && !projects.some((p) => p.id === activeProjectId)) {
      setActiveProject(projects[0]?.id ?? null)
    }
  }, [activeProjectId, data, projects, setActiveProject])

  return (
    <div className="space-y-1">
      <div className="flex items-center justify-between gap-2">
        <p className="label-caps">{t('insights.nav.project')}</p>
        <Link
          to="/app/projects"
          className="text-2xs text-ink-faint transition-colors hover:text-signal"
        >
          {t('insights.nav.allProjects')}
        </Link>
      </div>
      <Select
        value={activeProjectId ?? ''}
        onChange={(event) => setActiveProject(event.target.value || null)}
        className="h-8 text-xs"
        aria-label={t('nav.projects')}
      >
        {projects.length === 0 && <option value="">{t('app.empty')}</option>}
        {projects.map((project) => (
          <option key={project.id} value={project.id}>
            {project.name}
          </option>
        ))}
      </Select>
    </div>
  )
}
