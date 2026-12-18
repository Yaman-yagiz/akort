/**
 * Shared fetch mock and sample records for tests of the lifecycle flows.
 * Imported only from tests; it does not go into the app bundle.
 *
 * The records follow the shape of live API responses (`GET /v1/training/jobs/:id`,
 * `GET /v1/model-versions/:id`, `GET /v1/evaluation-runs`).
 */
import { vi } from 'vitest'
import { PROJECT_PERMISSIONS } from '@/lib/permissions'
import { useAuthStore } from '@/store/auth'
import type {
  Checkpoint,
  EvaluationSuite,
  JobDetail,
  ModelVersionDetail,
  PromoteGateResult,
} from '@/lib/types'

export interface RecordedCall {
  method: string
  path: string
  query: URLSearchParams
  body: unknown
}

type Handler = unknown | ((call: RecordedCall) => unknown)

function json(status: number, payload: unknown): Response {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { 'content-type': 'application/json' },
  })
}

/** Server error response (turns into an ApiError). */
export function apiError(
  status: number,
  code: string,
  message: string,
  detail: Record<string, unknown> = {},
): Response {
  return json(status, { code, message, detail })
}

/**
 * Path -> response. The key is "GET /v1/x" (method-specific) or "/v1/x" (any
 * method). Matching is on the FULL path; the query string is read via `call.query`.
 * An undefined path returns 404. Every call is recorded in `calls`.
 */
export function stubApi(routes: Record<string, Handler>): { calls: RecordedCall[] } {
  const calls: RecordedCall[] = []
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = new URL(typeof input === 'string' ? input : input.toString(), 'http://test')
      const path = url.pathname.replace(/^\/api/, '')
      const method = (init?.method ?? 'GET').toUpperCase()
      // Only a text body is JSON; file uploads (FormData, Blob) are recorded as is
      // so the test can read the uploaded file and the fields.
      const body =
        typeof init?.body === 'string'
          ? JSON.parse(init.body)
          : init?.body
            ? (init.body as unknown)
            : undefined
      const call: RecordedCall = { method, path, query: url.searchParams, body }
      calls.push(call)
      const handler = routes[`${method} ${path}`] ?? routes[path]
      if (handler === undefined) return apiError(404, 'not_found', 'bulunamadi')
      // The handler may return a Promise: the test chooses when the response arrives (order).
      const payload = await (typeof handler === 'function'
        ? (handler as (c: RecordedCall) => unknown)(call)
        : handler)
      if (payload instanceof Response) return payload
      return json(method === 'POST' ? 201 : 200, payload)
    }),
  )
  return { calls }
}

export function signInAsResearcher(): void {
  useAuthStore.setState({
    user: {
      id: 'u1',
      email: 'researcher@example.com',
      display_name: 'Researcher',
      is_active: true,
      last_login_at: null,
      roles: ['researcher'],
    },
    isReady: true,
  })
}

/** Maintainer permissions in all projects (including delete, promote, approve, publish). */
export function signInAsMaintainer(): void {
  useAuthStore.setState({
    user: {
      id: 'u2',
      email: 'maintainer@example.com',
      display_name: 'Maintainer',
      is_active: true,
      last_login_at: null,
      roles: ['researcher'],
      permissions: {
        global: ['projects:create'],
        all_projects: [...PROJECT_PERMISSIONS],
        projects: {},
        read_only: false,
      },
    },
    isReady: true,
  })
}

export const PROJECT_ID = 'proj-1'
export const JOB_ID = 'job-1'
export const RUN_ID = 'run-1'
export const VERSION_ID = 'ver-1'

export const CHECKPOINTS: Checkpoint[] = [
  {
    id: 'ckpt-50',
    run_id: RUN_ID,
    step: 50,
    epoch: 1,
    s3_prefix: 'runs/run-1/checkpoints/step-50',
    size_bytes: 1024,
    metric_key: 'eval/f1_macro',
    metric_value: 0.7,
    is_best: false,
    is_protected: false,
    deleted_at: null,
    created_at: '2026-09-25T10:00:00Z',
  },
  {
    id: 'ckpt-100',
    run_id: RUN_ID,
    step: 100,
    epoch: 2,
    s3_prefix: 'runs/run-1/checkpoints/step-100',
    size_bytes: 1024,
    metric_key: 'eval/f1_macro',
    metric_value: 0.81,
    is_best: true,
    is_protected: false,
    deleted_at: null,
    created_at: '2026-09-25T10:05:00Z',
  },
  {
    id: 'ckpt-150',
    run_id: RUN_ID,
    step: 150,
    epoch: 3,
    s3_prefix: 'runs/run-1/checkpoints/step-150',
    size_bytes: 1024,
    metric_key: 'eval/f1_macro',
    metric_value: 0.79,
    is_best: false,
    is_protected: false,
    deleted_at: null,
    created_at: '2026-09-25T10:10:00Z',
  },
]

export function makeJob(overrides: Partial<JobDetail> = {}): JobDetail {
  return {
    id: JOB_ID,
    project_id: PROJECT_ID,
    name: 'log-siniflandirici',
    template_key: 'text-classification',
    template_version: '1',
    status: 'completed',
    stage: 'done',
    priority: 100,
    dataset_version_id: 'dsv-1',
    base_model_id: 'bm-1',
    fine_tuned_model_id: null,
    estimated_vram_mb: 1125,
    queued_at: '2026-09-25T09:59:00Z',
    started_at: '2026-09-25T10:00:00Z',
    finished_at: '2026-09-25T10:12:00Z',
    error_code: null,
    error_message: null,
    provider_kind: 'local-process',
    is_mock: false,
    tags: [],
    retry_of_job_id: null,
    created_at: '2026-09-25T09:59:00Z',
    primary_metric: { key: 'eval/f1_macro', value: 0.81, lower_is_better: false },
    config_json: {},
    vram_estimate_json: {},
    queue_position: null,
    dataset_name: 'SOC loglari v1',
    base_model_name: 'BERTurk Base',
    run: {
      id: RUN_ID,
      job_id: JOB_ID,
      project_id: PROJECT_ID,
      mlflow_run_id: null,
      seed: 42,
      total_steps: 150,
      current_step: 150,
      current_epoch: 3,
      eta_seconds: 0,
      throughput_json: { samples_per_sec: 29.3 },
      peak_vram_mb: 536,
      avg_gpu_utilization: null,
      duration_seconds: 725,
      final_metrics_json: { 'eval/f1_macro': 0.81, 'eval/loss': 0.4 },
      primary_metric: { key: 'eval/f1_macro', value: 0.81, lower_is_better: false },
      is_mock: false,
      auto_downscaled: false,
      downscale_note: null,
      last_heartbeat_at: null,
      created_at: '2026-09-25T10:00:00Z',
    },
    ...overrides,
  }
}

export function makeVersion(overrides: Partial<ModelVersionDetail> = {}): ModelVersionDetail {
  return {
    id: VERSION_ID,
    fine_tuned_model_id: 'model-1',
    version_no: 2,
    source_run_id: RUN_ID,
    source_checkpoint_id: 'ckpt-100',
    status: 'draft',
    metrics_snapshot_json: {
      'eval/f1_macro': 0.81,
      'eval/loss': 0.4,
      eval_loss: 0.4,
      'train/loss': 0.52,
      'train/total_flos': 1.2e12,
      'eval/runtime': 0.49,
    },
    primary_metric: { key: 'eval/f1_macro', value: 0.81, lower_is_better: false },
    is_mock: false,
    promoted_at: null,
    notes: null,
    created_at: '2026-09-25T10:15:00Z',
    model_name: 'log-siniflandirici',
    project_id: PROJECT_ID,
    base_model_name: 'BERTurk Base',
    base_model_license: 'MIT',
    artifact_count: 1,
    export_count: 0,
    ...overrides,
  }
}

export function makeSuite(overrides: Partial<EvaluationSuite> = {}): EvaluationSuite {
  return {
    id: 'suite-gold',
    project_id: PROJECT_ID,
    name: 'SOC gold',
    description: null,
    task_type: 'text-classification',
    modality: 'text',
    dataset_version_id: 'dsv-gold',
    metric_config_json: { primary_metric: 'f1_macro', baseline: 'majority' },
    is_gold: true,
    created_at: '2026-09-20T10:00:00Z',
    ...overrides,
  }
}

export function makeGate(overrides: Partial<PromoteGateResult> = {}): PromoteGateResult {
  return {
    allowed: false,
    reason: 'Bu versiyon gold set uzerinde degerlendirilmemis.',
    gold_suite_id: 'suite-gold',
    candidate_metrics: {},
    incumbent_metrics: {},
    comparison: {},
    requires_override: true,
    dossier: { complete: false, missing_items: ['Veri kaynagi'], gaps: ['Veri kaynagi eksik'] },
    ...overrides,
  }
}

export function page<T>(items: T[]): { items: T[]; total: number; limit: number; offset: number } {
  return { items, total: items.length, limit: 50, offset: 0 }
}
