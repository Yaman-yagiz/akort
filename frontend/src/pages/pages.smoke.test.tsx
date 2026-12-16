import { screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { findRawKeys } from '@/test/rawKeys'
import { renderWithProviders } from '@/test/utils'

/**
 * Duman testi: her sayfa modulu ice aktarilabilir ve bos bir API yaniti ile
 * (veya hata ile) carpmadan render edilir. Beyaz ekran hatalarini yakalar.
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
  // Dizi donduren uclar: sayfa yaniti beklemek bos durumlari da cizer,
  // bu yuzden sekil gercek API ile ayni olmali.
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

describe('Sayfa duman testleri', () => {
  afterEach(() => vi.unstubAllGlobals())

  /**
   * Liste elle tutuluyor ve elle tutulan listeler bu projede defalarca
   * kaynaktan geri kaldi. Yeni bir sayfa eklenip listeye yazilmazsa
   * duman testi onu HIC gormez: test yesil kalir, sayfa korumasizdir.
   *
   * Bu kontrol listeyi dosya sistemine baglar; ucuncu bir secenek
   * (sessizce kapsam disinda kalmak) yoktur.
   */
  it('listede eksik sayfa yok', () => {
    const onDisk = Object.keys(MODULES)
      .map((path) => path.replace('./', '').replace('.tsx', ''))
      .filter((name) => name.endsWith('Page'))
      .sort()
    const missing = onDisk.filter((name) => !PAGES.includes(name as (typeof PAGES)[number]))
    expect(missing, `duman testine eklenmemis sayfa: ${missing.join(', ')}`).toEqual([])
  })

  it('listede artik var olmayan sayfa yok', () => {
    const onDisk = new Set(
      Object.keys(MODULES).map((path) => path.replace('./', '').replace('.tsx', '')),
    )
    const stale = PAGES.filter((name) => !onDisk.has(name))
    expect(stale, `silinmis sayfa listede duruyor: ${stale.join(', ')}`).toEqual([])
  })

  it.each(PAGES)('%s carpmadan render edilir', async (name) => {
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
    expect(loader, `${name}.tsx bulunamadi`).toBeDefined()
    const module = (await loader!()) as { default: React.ComponentType }
    const Page = module.default
    expect(Page).toBeTypeOf('function')

    const { container } = renderWithProviders(<Page />)
    await waitFor(() => expect(container.firstChild).not.toBeNull())
    // Hicbir sayfa React hata siniri metnini gostermemeli.
    expect(screen.queryByText(/Minified React error/)).toBeNull()
  })

  /**
   * Hicbir sayfa ham ceviri anahtari (`datasets.modalities.image` gibi)
   * render etmemeli. Istekler cozulene kadar beklenir: bos durum metinleri
   * ancak yanit geldikten sonra cizilir.
   */
  it.each(PAGES)('%s ham ceviri anahtari gostermez', async (name) => {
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
    // Yanitlarin islenmesi icin birkac mikro gorev dongusu.
    for (let index = 0; index < 5; index += 1) {
      await new Promise((resolve) => setTimeout(resolve, 0))
    }
    expect(findRawKeys(document.body), `${name}: ham anahtar`).toEqual([])
  })
})
