import { lazy, Suspense, useEffect, type ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import { Navigate, Route, Routes, useNavigate } from 'react-router-dom'
import { AppShell, RequirePermission } from './components/layout/AppShell'
import { Spinner, ToastViewport } from './components/ui'
import { onUnauthorized } from './lib/api'
import { usePageTitle } from './lib/usePageTitle'
import { useAuthStore } from './store/auth'

const LandingPage = lazy(() => import('./pages/LandingPage'))
const LoginPage = lazy(() => import('./pages/LoginPage'))
// The browser demo's badge and tour (src/demo); not bundled in the normal build.
const DEMO = import.meta.env.VITE_DEMO === 'true'
const DemoTour = DEMO
  ? lazy(() => import('./demo/DemoTour').then((module) => ({ default: module.DemoTour })))
  : null
const DashboardPage = lazy(() => import('./pages/DashboardPage'))
const ProjectsPage = lazy(() => import('./pages/ProjectsPage'))
const DatasetsPage = lazy(() => import('./pages/DatasetsPage'))
const DatasetDetailPage = lazy(() => import('./pages/DatasetDetailPage'))
const DatasetCreatePage = lazy(() => import('./pages/DatasetCreatePage'))
const LabelingPage = lazy(() => import('./pages/LabelingPage'))
const LabelingWorkspacePage = lazy(() => import('./pages/LabelingWorkspacePage'))
const RunsPage = lazy(() => import('./pages/RunsPage'))
const RunDetailPage = lazy(() => import('./pages/RunDetailPage'))
const RunComparePage = lazy(() => import('./pages/RunComparePage'))
const NewTrainingPage = lazy(() => import('./pages/NewTrainingPage'))
const SweepsPage = lazy(() => import('./pages/SweepsPage'))
const NewSweepPage = lazy(() => import('./pages/NewSweepPage'))
const EvaluationsPage = lazy(() => import('./pages/EvaluationsPage'))
const EvaluationDetailPage = lazy(() => import('./pages/EvaluationDetailPage'))
const ModelsPage = lazy(() => import('./pages/ModelsPage'))
const RegistryPage = lazy(() => import('./pages/RegistryPage'))
const ModelVersionPage = lazy(() => import('./pages/ModelVersionPage'))
const ExportsPage = lazy(() => import('./pages/ExportsPage'))
const HardwarePage = lazy(() => import('./pages/HardwarePage'))
const RagPage = lazy(() => import('./pages/RagPage'))
const InferencePage = lazy(() => import('./pages/InferencePage'))
const InferenceSessionPage = lazy(() => import('./pages/InferenceSessionPage'))
const InfrastructurePage = lazy(() => import('./pages/InfrastructurePage'))
const AuditPage = lazy(() => import('./pages/AuditPage'))
const ApprovalsPage = lazy(() => import('./pages/ApprovalsPage'))
const SettingsPage = lazy(() => import('./pages/SettingsPage'))
const DocsPage = lazy(() => import('./pages/DocsPage'))
const NotFoundPage = lazy(() => import('./pages/NotFoundPage'))

function FullPageLoader() {
  return (
    <div className="flex h-full items-center justify-center">
      <Spinner className="h-6 w-6" />
    </div>
  )
}

function RequireAuth({ children }: { children: React.ReactNode }) {
  const user = useAuthStore((state) => state.user)
  const isReady = useAuthStore((state) => state.isReady)
  if (!isReady) return <FullPageLoader />
  if (!user) return <Navigate to="/login" replace />
  return <>{children}</>
}

/**
 * Route-level tab title. The title key sits next to the route, so a new
 * route cannot forget its title (App.test.tsx checks every route). The page
 * name comes from i18n; when the language changes, the title changes too.
 */
function RouteTitle({ titleKey, children }: { titleKey: string; children: ReactNode }) {
  const { t } = useTranslation()
  usePageTitle(t(titleKey as never) as string)
  return <>{children}</>
}

function titled(titleKey: string, element: ReactNode) {
  return <RouteTitle titleKey={titleKey}>{element}</RouteTitle>
}

export function App() {
  const loadSession = useAuthStore((state) => state.loadSession)
  const navigate = useNavigate()

  useEffect(() => {
    void loadSession()
  }, [loadSession])

  useEffect(
    () =>
      onUnauthorized(() => {
        useAuthStore.setState({ user: null })
        navigate('/login')
      }),
    [navigate],
  )

  return (
    <>
      <Suspense fallback={<FullPageLoader />}>
        <Routes>
          {/* The browser demo opens on the dashboard. */}
          <Route
            path="/"
            element={titled('app.tagline', DEMO ? <Navigate to="/app" replace /> : <LandingPage />)}
          />
          <Route path="/login" element={titled('auth.loginTitle', <LoginPage />)} />
          <Route
            path="/app"
            element={
              <RequireAuth>
                <AppShell />
              </RequireAuth>
            }
          >
            <Route index element={titled('nav.dashboard', <DashboardPage />)} />
            <Route path="projects" element={titled('nav.projects', <ProjectsPage />)} />
            <Route path="datasets" element={titled('nav.datasets', <DatasetsPage />)} />
            <Route
              path="datasets/new"
              element={titled(
                'nav.pages.newDataset',
                <RequirePermission permission="dataset:write">
                  <DatasetCreatePage />
                </RequirePermission>,
              )}
            />
            <Route
              path="datasets/:datasetId"
              element={titled('nav.pages.dataset', <DatasetDetailPage />)}
            />
            <Route path="labeling" element={titled('nav.labeling', <LabelingPage />)} />
            <Route
              path="labeling/:labelProjectId"
              element={titled('nav.pages.labelingWorkspace', <LabelingWorkspacePage />)}
            />
            <Route path="runs" element={titled('nav.runs', <RunsPage />)} />
            <Route
              path="runs/new"
              element={titled(
                'nav.pages.newRun',
                <RequirePermission permission="training:run">
                  <NewTrainingPage />
                </RequirePermission>,
              )}
            />
            <Route path="runs/compare" element={titled('nav.pages.compare', <RunComparePage />)} />
            <Route path="runs/:jobId" element={titled('nav.pages.run', <RunDetailPage />)} />
            <Route path="sweeps" element={titled('nav.sweeps', <SweepsPage />)} />
            <Route
              path="sweeps/new"
              element={titled(
                'nav.pages.newSweep',
                <RequirePermission permission="training:run">
                  <NewSweepPage />
                </RequirePermission>,
              )}
            />
            <Route path="evaluations" element={titled('nav.evaluations', <EvaluationsPage />)} />
            <Route
              path="evaluations/:evalRunId"
              element={titled('nav.pages.evaluation', <EvaluationDetailPage />)}
            />
            <Route path="models" element={titled('nav.models', <ModelsPage />)} />
            <Route path="registry" element={titled('nav.registry', <RegistryPage />)} />
            <Route
              path="models/versions/:versionId"
              element={titled('nav.pages.modelVersion', <ModelVersionPage />)}
            />
            <Route path="exports" element={titled('nav.exports', <ExportsPage />)} />
            <Route path="hardware" element={titled('nav.hardware', <HardwarePage />)} />
            <Route path="rag" element={titled('nav.rag', <RagPage />)} />
            <Route path="inference" element={titled('nav.inference', <InferencePage />)} />
            <Route
              path="inference/:sessionId"
              element={titled('nav.pages.inferenceSession', <InferenceSessionPage />)}
            />
            <Route
              path="infrastructure"
              element={titled('nav.infrastructure', <InfrastructurePage />)}
            />
            <Route path="approvals" element={titled('nav.approvals', <ApprovalsPage />)} />
            <Route path="audit" element={titled('nav.audit', <AuditPage />)} />
            <Route path="settings" element={titled('nav.settings', <SettingsPage />)} />
            <Route path="docs" element={titled('nav.docs', <DocsPage />)} />
            <Route path="docs/:slug" element={titled('nav.docs', <DocsPage />)} />
            {/* 404 inside the shell: the menu and search stay in place. */}
            <Route path="*" element={titled('notFound.title', <NotFoundPage />)} />
          </Route>
          {/* Unknown address at the root level: a 404 that says what happened
              instead of silently redirecting to the landing page. */}
          <Route path="*" element={titled('notFound.title', <NotFoundPage standalone />)} />
        </Routes>
      </Suspense>
      {DemoTour && (
        <Suspense fallback={null}>
          <DemoTour />
        </Suspense>
      )}
      <ToastViewport />
    </>
  )
}
