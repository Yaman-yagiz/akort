import { screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { findRawKeys } from '@/test/rawKeys'
import { renderWithProviders } from '@/test/utils'

/**
 * Smoke test: every page module can be imported and renders without crashing
 * with an empty API response (or an error). Catches white-screen bugs.
 */

const PAGES = [
  'LandingPage',
  'LoginPage',
  'DashboardPage',
  'ProjectsPage',
  'DatasetsPage',
  'DatasetCreatePage',
  'DatasetDetailPage',
  'LabelingPage',
  'LabelingWorkspacePage',
  'RunsPage',
  'RunDetailPage',
  'RunComparePage',
  'NewTrainingPage',
  'SweepsPage',
  'NewSweepPage',
  'EvaluationsPage',
  'EvaluationDetailPage',
  'ModelsPage',
  'RegistryPage',
  'ModelVersionPage',
  'ExportsPage',
  'HardwarePage',
  'RagPage',
  'InferencePage',
  'InferenceSessionPage',
  'InfrastructurePage',
  'ApprovalsPage',
  'AuditPage',
  'SettingsPage',
  'NotFoundPage',
  'DocsPage',
] as const

const MODULES = import.meta.glob('./*.tsx')

const EMPTY_DISK = {
  total_bytes: 1,
  used_bytes: 0,
  free_bytes: 1,
  used_percent: 0,
  threshold_percent: 85,
  over_threshold: false,
  checkpoint_bytes: 0,
  artifact_bytes: 0,
}

function emptyResponse(url: string): unknown {
  // Endpoints that return arrays: waiting for the page response also draws empty
  // states, so the shape must match the real API.
  if (/\/(saved-views|api-tokens|webhooks|approval-requests|members)(\?|$)/.test(url)) return []
  if (url.includes('/infrastructure/orphans') || url.includes('/infrastructure/telemetry')) {
    return []
  }
  if (url.includes('/dashboard/pulse')) {
    return {
      running_jobs: 0,
      queued_jobs: 0,
      pending_approvals: 0,
      queue_length: 0,
      disk: { used_percent: 0, threshold_percent: 85, over_threshold: false },
      vram: null,
    }
  }
  if (url.includes('/dashboard')) {
    return {
      counts: { datasets: 0, models: 0, runs: 0, promoted_versions: 0, exports: 0 },
      active_runs: [],
      recent_runs: [],
      queue_length: 0,
      total_gpu_seconds: 0,
      total_gpu_hours: 0,
      best_metrics: {},
      lifecycle: {
        ready_datasets: 0,
        completed_runs: 0,
        completed_evaluations: 0,
        model_versions: 0,
        completed_exports: 0,
      },
      attention: {
        window_days: 7,
        failed_runs: [],
        failed_runs_total: 0,
        pending_approvals: 0,
        orphaned_jobs: 0,
        checkpoint_heavy_runs: [],
      },
      disk: EMPTY_DISK,
      gpu: {
        name: 'GPU',
        vram_total_mb: 8192,
        provider: 'mock',
        detected_name: null,
        detected_vram_total_mb: null,
        detected_hostname: null,
      },
    }
  }
  if (url.includes('/users')) return { items: [], total: 0, limit: 50, offset: 0 }
  if (url.includes('/rag/corpora')) return { items: [], total: 0, limit: 50, offset: 0 }
  if (url.includes('/rag/')) return []
  if (url.includes('/inference/benchmarks')) return []
  if (url.includes('/credentials')) return []
  if (url.includes('/hardware/profiles')) return []
  if (url.includes('/hardware/quantizations')) return []
  if (url.includes('/hardware/detected')) return null
  if (url.includes('/hardware/metrics')) {
    return {
      source: 'container',
      source_description: 'test',
      trustworthy: false,
      hostname: null,
      platform: null,
      machine: null,
      cpu: {
        logical_cores: null,
        physical_cores: null,
        usage_percent: null,
        model: null,
        load_average: null,
      },
      memory: { total_mb: null, used_mb: null, used_percent: null, swap_used_mb: null },
      disks: [],
      gpus: [],
      memory_bandwidth_gbps: null,
      agent_version: null,
      warnings: [],
    }
  }
  if (url.includes('/templates')) return []
  if (url.includes('/versions')) return []
  if (url.includes('/auth/me')) {
    return {
      id: 'u1',
      email: 'test@example.com',
      display_name: 'Test',
      is_active: true,
      last_login_at: null,
      roles: ['admin'],
    }
  }
  if (url.includes('/infrastructure')) {
    return {
      nodes: [],
      compute_provider: 'mock',
      gpu_concurrency: 1,
      queues: {},
      active_job: null,
      queue: [],
      disk: {
        total_bytes: 1,
        used_bytes: 0,
        free_bytes: 1,
        used_percent: 0,
        threshold_percent: 85,
        over_threshold: false,
        checkpoint_bytes: 0,
        artifact_bytes: 0,
      },
    }
  }
  return { items: [], total: 0, limit: 50, offset: 0 }
}

describe('Page smoke tests', () => {
  afterEach(() => vi.unstubAllGlobals())

  /**
   * The list is kept by hand, and hand-kept lists in this project fell behind
   * the source many times. If a new page is added but not written into the
   * list, the smoke test NEVER sees it: the test stays green, the page is unguarded.
   *
   * This check ties the list to the file system; there is no third option
   * (silently staying out of scope).
   */
  it('no page is missing from the list', () => {
    const onDisk = Object.keys(MODULES)
      .map((path) => path.replace('./', '').replace('.tsx', ''))
      .filter((name) => name.endsWith('Page'))
      .sort()
    const missing = onDisk.filter((name) => !PAGES.includes(name as (typeof PAGES)[number]))
    expect(missing, `page not added to the smoke test: ${missing.join(', ')}`).toEqual([])
  })

  it('no page in the list that no longer exists', () => {
    const onDisk = new Set(
      Object.keys(MODULES).map((path) => path.replace('./', '').replace('.tsx', '')),
    )
    const stale = PAGES.filter((name) => !onDisk.has(name))
    expect(stale, `deleted page still in the list: ${stale.join(', ')}`).toEqual([])
  })

  it.each(PAGES)('%s renders without crashing', async (name) => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        const url = typeof input === 'string' ? input : input.toString()
        return new Response(JSON.stringify(emptyResponse(url)), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        })
      }),
    )
    const loader = MODULES[`./${name}.tsx`]
    expect(loader, `${name}.tsx not found`).toBeDefined()
    const module = (await loader!()) as { default: React.ComponentType }
    const Page = module.default
    expect(Page).toBeTypeOf('function')

    const { container } = renderWithProviders(<Page />)
    await waitFor(() => expect(container.firstChild).not.toBeNull())
    // No page should show the React error boundary text.
    expect(screen.queryByText(/Minified React error/)).toBeNull()
  })

  /**
   * No page should render a raw translation key (such as `datasets.modalities.image`).
   * It waits until the requests resolve: empty-state texts are drawn only
   * after the response arrives.
   */
  it.each(PAGES)('%s shows no raw translation key', async (name) => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = typeof input === 'string' ? input : input.toString()
      return new Response(JSON.stringify(emptyResponse(url)), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      })
    })
    vi.stubGlobal('fetch', fetchMock)
    const module = (await MODULES[`./${name}.tsx`]!()) as { default: React.ComponentType }
    const Page = module.default
    const { container } = renderWithProviders(<Page />)
    await waitFor(() => expect(container.firstChild).not.toBeNull())
    // A few microtask loops for the responses to be processed.
    for (let index = 0; index < 5; index += 1) {
      await new Promise((resolve) => setTimeout(resolve, 0))
    }
    expect(findRawKeys(document.body), `${name}: raw key`).toEqual([])
  })
})
