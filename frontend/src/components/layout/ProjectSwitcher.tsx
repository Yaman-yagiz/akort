import { useEffect, useMemo } from 'react'
import { useTranslation } from 'react-i18next'
import { Link } from 'react-router-dom'
import { Select } from '@/components/ui'
import { useProjects } from '@/hooks/queries'
import { useUiStore } from '@/store/ui'

/**
 * Project context. The "Tum projeler" (all projects) link is here: a project is a
 * context, not a page (Vercel/Linear pattern); the management screen is also in the
 * Management group.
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
    // An inaccessible project (membership removed, deleted) does not stay selected. When
    // the user had no projects left, the old id used to remain: every page and every
    // menu poll got a 403, and every rejection wrote an "access denied" audit entry.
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
