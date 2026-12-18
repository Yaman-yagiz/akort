import { Archive, ArchiveRestore, FolderKanban, Plus, ShieldCheck } from 'lucide-react'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { ConfirmDeleteDialog } from '@/components/domain/ConfirmDialog'
import { PageError } from '@/components/domain/PageError'
import { ProjectGovernanceDialog } from '@/components/domain/ProjectGovernanceDialog'
import { PageBody, PageHeader } from '@/components/layout/AppShell'
import {
  Alert,
  Badge,
  Button,
  Dialog,
  EmptyState,
  Field,
  Input,
  LoadingPanel,
  Panel,
  PanelBody,
  Select,
  Switch,
  Textarea,
  toast,
} from '@/components/ui'
import {
  useArchiveProject,
  useCreateProject,
  useProjects,
  useUnarchiveProject,
  type ProjectListItem,
} from '@/hooks/queries'
import { ApiError } from '@/lib/api'
import { formatDate } from '@/lib/format'
import type { Project } from '@/lib/types'
import { cn } from '@/lib/utils'
import { useAuthStore } from '@/store/auth'
import { useUiStore } from '@/store/ui'

const DOMAINS = ['cybersecurity', 'health', 'general'] as const

/**
 * Projects.
 *
 * Archiving (admin only, confirmed by typing the name) removes the project
 * from lists but deletes NO data; it shows with "Arsivlenenleri goster" and
 * an admin or the project owner can restore it. Permanent deletion is left
 * out on purpose: a project ties together datasets, runs, model versions,
 * exports and audit records; it would be an irreversible one-click
 * loss.
 */
export default function ProjectsPage() {
  const { t } = useTranslation()
  // Project creation: global `projects:create`; archive/restore: `project:archive` on the project.
  const canWrite = useAuthStore((state) => state.can('projects:create', null))
  const can = useAuthStore((state) => state.can)
  useAuthStore((state) => state.user)
  const setActiveProject = useUiStore((state) => state.setActiveProject)
  const activeProjectId = useUiStore((state) => state.activeProjectId)
  const [showArchived, setShowArchived] = useState(false)
  const { data, isLoading, error, refetch } = useProjects(
    { limit: 100, ...(showArchived ? { include_archived: true } : {}) },
    // While the key changes, the previous list stays on screen (cards do not flicker).
    { placeholderData: (previous) => previous },
  )
  const createProject = useCreateProject()
  const archiveProject = useArchiveProject()
  const unarchiveProject = useUnarchiveProject()

  const [open, setOpen] = useState(false)
  const [name, setName] = useState('')
  const [description, setDescription] = useState('')
  const [domain, setDomain] = useState<(typeof DOMAINS)[number]>('general')
  const [formError, setFormError] = useState<string | null>(null)
  const [governed, setGoverned] = useState<Project | null>(null)
  const [toArchive, setToArchive] = useState<ProjectListItem | null>(null)

  // Closing clears the previous attempt's error; the old rejection message
  // used to stay in the reopened dialog.
  const closeCreate = () => {
    setOpen(false)
    setFormError(null)
  }

  async function handleCreate() {
    setFormError(null)
    try {
      const project = await createProject.mutateAsync({ name, description, domain })
      toast('ok', t('projects.created'), project.name)
      setActiveProject(project.id)
      setOpen(false)
      setName('')
      setDescription('')
    } catch (exception) {
      setFormError(exception instanceof ApiError ? exception.message : t('errors.unknown'))
    }
  }

  async function handleArchive(project: ProjectListItem, confirmName: string) {
    try {
      await archiveProject.mutateAsync({ id: project.id, confirmName })
      toast('ok', t('projects.archived'), project.name)
      // If an archived project stayed active, other pages would filter by an invisible project.
      if (activeProjectId === project.id) setActiveProject(null)
      setToArchive(null)
    } catch (exception) {
      toast('danger', exception instanceof ApiError ? exception.message : t('errors.unknown'))
    }
  }

  async function handleUnarchive(project: ProjectListItem) {
    try {
      await unarchiveProject.mutateAsync(project.id)
      toast('ok', t('projects.unarchived'), project.name)
    } catch (exception) {
      toast('danger', exception instanceof ApiError ? exception.message : t('errors.unknown'))
    }
  }

  return (
    <>
      <PageHeader
        title={t('projects.title')}
        description={t('projects.subtitle')}
        actions={
          canWrite && (
            <Button variant="primary" size="sm" onClick={() => setOpen(true)}>
              <Plus className="h-3.5 w-3.5" />
              {t('projects.create')}
            </Button>
          )
        }
      />
      <PageBody className="space-y-4">
        <Switch
          label={t('projects.showArchived')}
          checked={showArchived}
          onChange={(event) => setShowArchived(event.target.checked)}
        />

        {isLoading && <LoadingPanel rows={4} />}
        {error && !data && <PageError error={error} onRetry={() => void refetch()} />}

        {data && data.items.length === 0 && (
          <Panel>
            <EmptyState
              icon={FolderKanban}
              title={t('projects.emptyTitle')}
              description={t('projects.emptyBody')}
              action={
                canWrite && (
                  <Button variant="primary" size="sm" onClick={() => setOpen(true)}>
                    {t('projects.create')}
                  </Button>
                )
              }
            />
          </Panel>
        )}

        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {data?.items.map((project) => {
            const archived = Boolean(project.archived_at)
            const canRestore = can('project:archive', project.id)
            return (
              <Panel
                key={project.id}
                data-testid={`project-${project.id}`}
                className={cn(
                  project.id === activeProjectId && !archived
                    ? 'ring-1 ring-signal/40 transition-colors'
                    : 'transition-colors hover:border-line-strong',
                  archived && 'border-dashed bg-surface-sunken',
                )}
              >
                <PanelBody className="space-y-3">
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <h3
                        className={cn(
                          'truncate text-sm font-medium',
                          archived ? 'text-ink-muted' : 'text-ink',
                        )}
                      >
                        {project.name}
                      </h3>
                      <p className="mt-0.5 font-mono text-2xs text-ink-faint">{project.slug}</p>
                    </div>
                    <span className="flex shrink-0 flex-wrap justify-end gap-1">
                      {archived && <Badge tone="warn">{t('projects.archivedBadge')}</Badge>}
                      <Badge
                        tone={
                          project.domain === 'cybersecurity'
                            ? 'signal'
                            : project.domain === 'health'
                              ? 'data'
                              : 'neutral'
                        }
                      >
                        {t(`projects.domains.${project.domain}`)}
                      </Badge>
                    </span>
                  </div>
                  {project.require_two_person && (
                    <Badge tone="info">
                      <ShieldCheck className="h-3 w-3" aria-hidden />
                      {t('enterprise.governance.twoPersonBadge')}
                    </Badge>
                  )}
                  {project.description && (
                    <p className="line-clamp-3 text-xs leading-relaxed text-ink-muted">
                      {project.description}
                    </p>
                  )}
                  <div className="flex items-center justify-between gap-2 border-t border-line pt-3">
                    <span className="text-2xs text-ink-faint">
                      {archived
                        ? t('projects.archivedOn', { date: formatDate(project.archived_at) })
                        : formatDate(project.created_at)}
                    </span>
                    <span className="flex gap-1">
                      <Button
                        size="icon"
                        variant="ghost"
                        aria-label={t('enterprise.governance.open')}
                        title={t('enterprise.governance.open')}
                        onClick={() => setGoverned(project)}
                      >
                        <ShieldCheck className="h-4 w-4" />
                      </Button>
                      {archived ? (
                        canRestore && (
                          <Button
                            size="sm"
                            variant="secondary"
                            loading={
                              unarchiveProject.isPending &&
                              unarchiveProject.variables === project.id
                            }
                            aria-label={`${t('projects.unarchive')} · ${project.name}`}
                            onClick={() => void handleUnarchive(project)}
                          >
                            <ArchiveRestore className="h-3.5 w-3.5" aria-hidden />
                            {t('projects.unarchive')}
                          </Button>
                        )
                      ) : (
                        <>
                          {can('project:archive', project.id) && (
                            <Button
                              size="icon"
                              variant="ghost"
                              aria-label={`${t('projects.archive')} · ${project.name}`}
                              title={t('projects.archive')}
                              onClick={() => setToArchive(project)}
                            >
                              <Archive className="h-4 w-4" />
                            </Button>
                          )}
                          {/* The active project's button used to say "Tumu" but
                              did nothing when clicked (the same project was selected
                              again); "Detay" did not open a page either. The button is
                              a selection toggle and states its status. */}
                          <Button
                            size="sm"
                            variant={project.id === activeProjectId ? 'primary' : 'ghost'}
                            aria-pressed={project.id === activeProjectId}
                            onClick={() => setActiveProject(project.id)}
                          >
                            {project.id === activeProjectId
                              ? t('projects.activeProject')
                              : t('projects.makeActive')}
                          </Button>
                        </>
                      )}
                    </span>
                  </div>
                </PanelBody>
              </Panel>
            )
          })}
        </div>
      </PageBody>

      <ProjectGovernanceDialog project={governed} onClose={() => setGoverned(null)} />

      <ConfirmDeleteDialog
        open={toArchive !== null}
        onClose={() => setToArchive(null)}
        onConfirm={(confirmName) => {
          if (toArchive) void handleArchive(toArchive, confirmName)
        }}
        title={t('projects.archive')}
        description={`${t('projects.archiveWarning')} ${t('projects.archiveConsequence')}`}
        expectedName={toArchive?.name ?? ''}
        loading={archiveProject.isPending}
      />

      <Dialog
        open={open}
        onClose={closeCreate}
        title={t('projects.create')}
        footer={
          <>
            <Button variant="ghost" onClick={closeCreate}>
              {t('app.cancel')}
            </Button>
            <Button
              variant="primary"
              loading={createProject.isPending}
              disabled={name.trim().length === 0}
              onClick={handleCreate}
            >
              {t('app.create')}
            </Button>
          </>
        }
      >
        <div className="space-y-4">
          {formError && <Alert tone="danger">{formError}</Alert>}
          <Field label={t('projects.name')} required>
            <Input value={name} onChange={(event) => setName(event.target.value)} autoFocus />
          </Field>
          <Field label={t('projects.domain')} hint={t('projects.domainHint')}>
            <Select
              value={domain}
              onChange={(event) => setDomain(event.target.value as (typeof DOMAINS)[number])}
            >
              {DOMAINS.map((value) => (
                <option key={value} value={value}>
                  {t(`projects.domains.${value}`)}
                </option>
              ))}
            </Select>
          </Field>
          <Field label={t('projects.description')}>
            <Textarea
              value={description}
              onChange={(event) => setDescription(event.target.value)}
              rows={3}
              className="font-sans text-sm"
            />
          </Field>
        </div>
      </Dialog>
    </>
  )
}
