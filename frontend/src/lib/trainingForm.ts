/**
 * Pure helpers of the new training form: extra fields of server responses,
 * classification of preflight issues, task groups and the "Kodu al" (Get code)
 * snippets. Kept apart from the components so the behaviour can be verified
 * with unit tests.
 */
import { BASE_URL } from '@/lib/api'
import type {
  BaseModel,
  PreflightIssue,
  PreflightResult,
  TrainingTemplate,
  Uuid,
} from '@/lib/types'

/* ------------------------------ Server types ------------------------------- */

/** Preflight issue + (if any) the structured config patch that fixes it. */
export type FixableIssue = PreflightIssue & { fix?: Record<string, unknown> | null }

/** Duration estimate based on measurements. If `measured=false` there is NO number. */
export interface DurationEstimate {
  measured: boolean
  /** no_history | no_steps | unknown_hardware */
  reason?: string
  n: number
  config_matched?: boolean
  steps_per_second?: number
  seconds_p50?: number
  seconds_low?: number
  seconds_high?: number
  overhead_seconds?: number
  basis?: { template_key: string; base_model_id: string | null; gpu_model: string | null }
}

export interface PreflightHardware {
  backend?: string
  gpu_model?: string | null
  supports_bitsandbytes?: boolean
}

/** Training backend decision (server: services/training_backend.py). */
export interface TrainingBackendDecision {
  requested?: 'auto' | 'hf' | 'unsloth'
  backend?: 'hf' | 'unsloth'
  /** Reasons why Unsloth was not chosen (codes). */
  reasons?: string[]
}

export type TrainingPreflight = Omit<PreflightResult, 'issues'> & {
  issues: FixableIssue[]
  duration_estimate?: DurationEstimate | null
  hardware?: PreflightHardware
  training_backend?: TrainingBackendDecision
}

/** Defaults the server changed for this machine, and why. */
export interface HardwareDefaults {
  overrides?: Record<string, unknown>
  backend?: string
  gpu_model?: string | null
  message?: string
}

export type FormTemplate = TrainingTemplate & { hardware_defaults?: HardwareDefaults }

/** `is_verified`: there is a measurement on some hardware; which one is `verified_gpu_model`. */
export type CatalogModel = BaseModel & { is_verified?: boolean }

/* ----------------------------- Preflight issues ----------------------------- */

/**
 * "Issues" that exist only because the user has NOT CHOSEN yet. These are not
 * errors but gaps: they are shown in a neutral checklist instead of the red
 * "Kuyruga alinamaz" (cannot be queued) (R5a).
 */
export const MISSING_ISSUE_CODES = new Set(['dataset_required', 'base_model_required'])

export function splitIssues(issues: FixableIssue[]) {
  const missing: FixableIssue[] = []
  const blocking: FixableIssue[] = []
  const warnings: FixableIssue[] = []
  const infos: FixableIssue[] = []
  for (const issue of issues) {
    if (MISSING_ISSUE_CODES.has(issue.code)) missing.push(issue)
    else if (issue.severity === 'error') blocking.push(issue)
    else if (issue.severity === 'warning') warnings.push(issue)
    else infos.push(issue)
  }
  return { missing, blocking, warnings, infos }
}

/** Readable summary of the patch: `quantization = none · optim = adamw_torch`. */
export function describeFix(fix: Record<string, unknown>): string {
  return Object.entries(fix)
    .map(([key, value]) => `${key} = ${String(value)}`)
    .join(' · ')
}

/* ------------------------------- Task groups -------------------------------- */

export const TEMPLATE_GROUPS = ['llm', 'text', 'audio', 'image', 'tabular', 'evaluation'] as const
export type TemplateGroup = (typeof TEMPLATE_GROUPS)[number] | 'other'

export function templateGroup(template: Pick<TrainingTemplate, 'key' | 'task_type' | 'modality'>) {
  if (template.key === 'evaluation-only') return 'evaluation' as const
  if (template.task_type.startsWith('llm')) return 'llm' as const
  const modality = String(template.modality)
  if ((TEMPLATE_GROUPS as readonly string[]).includes(modality)) return modality as TemplateGroup
  return 'other' as const
}

export function groupTemplates<T extends Pick<TrainingTemplate, 'key' | 'task_type' | 'modality'>>(
  templates: T[],
): Array<[TemplateGroup, T[]]> {
  const groups = new Map<TemplateGroup, T[]>()
  for (const template of templates) {
    const group = templateGroup(template)
    groups.set(group, [...(groups.get(group) ?? []), template])
  }
  const order: TemplateGroup[] = [...TEMPLATE_GROUPS, 'other']
  return order.filter((group) => groups.has(group)).map((group) => [group, groups.get(group)!])
}

/** Whether the template accepts this dataset (modality + format). */
export function acceptsDataset(
  template: Pick<TrainingTemplate, 'modality' | 'accepted_formats'>,
  dataset: { modality: string; dataset_format: string },
): boolean {
  if (String(dataset.modality) !== String(template.modality)) return false
  return template.accepted_formats.length === 0
    ? false
    : template.accepted_formats.includes(dataset.dataset_format)
}

/* -------------------------------- Get code --------------------------------- */

export interface JobDraft {
  projectId: Uuid
  name: string
  templateKey: string
  config: Record<string, unknown>
  versionId: string
  baseModelId: string
  initFromVersionId: string
  modelName: string
  previewFingerprint: string | null
  /** Queue priority 1-1000; smaller is more urgent. If omitted, the server default (100). */
  priority?: number
  /** The card on a machine with several GPUs; null/omitted means Automatic. */
  deviceIndex?: number | null
}

/** `POST /v1/training/jobs` body. The UI and "Kodu al" (Get code) use the SAME object. */
export function buildJobBody(draft: JobDraft): Record<string, unknown> {
  return {
    project_id: draft.projectId,
    name: draft.name,
    template_key: draft.templateKey,
    config: draft.config,
    dataset_version_id: draft.versionId || null,
    base_model_id: draft.baseModelId || null,
    init_from_model_version_id: draft.initFromVersionId || null,
    fine_tuned_model_name: draft.modelName || null,
    tokenization_preview_fingerprint: draft.previewFingerprint,
    ...(draft.priority !== undefined ? { priority: draft.priority } : {}),
    ...(draft.deviceIndex != null ? { device_index: draft.deviceIndex } : {}),
  }
}

/** Full address of the API root (a relative `/api` is appended to the page origin). */
export function apiRoot(base: string = BASE_URL, origin?: string): string {
  if (/^https?:\/\//.test(base)) return base.replace(/\/$/, '')
  const host = origin ?? (typeof window === 'undefined' ? '' : window.location.origin)
  return `${host}${base}`.replace(/\/$/, '')
}

export interface SnippetOptions {
  apiRoot: string
  /** The template wants an approved tokenization preview and it is not approved yet. */
  previewPending: boolean
  /** Token creation instruction (a comment line; per language). */
  tokenHint: string
  previewHint: string
}

/**
 * curl equivalent. The token VALUE is not written: it is read from the
 * `$AKORT_TOKEN` environment variable. The body is passed via a heredoc; a
 * single quote inside the JSON does not break the shell quoting.
 */
export function curlSnippet(body: Record<string, unknown>, options: SnippetOptions): string {
  const lines = [
    `# ${options.tokenHint}`,
    `export AKORT_API="${options.apiRoot}"`,
    'export AKORT_TOKEN="..."',
    '',
  ]
  if (options.previewPending) lines.push(`# ${options.previewHint}`)
  lines.push(
    'curl -sS -X POST "$AKORT_API/v1/training/jobs" \\',
    '  -H "Authorization: Bearer $AKORT_TOKEN" \\',
    '  -H "Content-Type: application/json" \\',
    "  --data-binary @- <<'JSON'",
    JSON.stringify(body, null, 2),
    'JSON',
  )
  return lines.join('\n')
}

function pythonString(value: string): string {
  return JSON.stringify(value)
}

/** Converts a JSON value to a Python literal (true -> True, null -> None). */
export function toPythonLiteral(value: unknown, indent = 0): string {
  const pad = ' '.repeat(indent)
  const inner = ' '.repeat(indent + 4)
  if (value === null || value === undefined) return 'None'
  if (typeof value === 'boolean') return value ? 'True' : 'False'
  if (typeof value === 'number') return Number.isFinite(value) ? String(value) : 'None'
  if (typeof value === 'string') return pythonString(value)
  if (Array.isArray(value)) {
    if (value.length === 0) return '[]'
    const items = value.map((item) => `${inner}${toPythonLiteral(item, indent + 4)},`)
    return `[\n${items.join('\n')}\n${pad}]`
  }
  const entries = Object.entries(value as Record<string, unknown>)
  if (entries.length === 0) return '{}'
  const items = entries.map(
    ([key, item]) => `${inner}${pythonString(key)}: ${toPythonLiteral(item, indent + 4)},`,
  )
  return `{\n${items.join('\n')}\n${pad}}`
}

/** Python (httpx) equivalent; the token is again read from the environment variable. */
export function pythonSnippet(body: Record<string, unknown>, options: SnippetOptions): string {
  const lines = [
    'import os',
    '',
    'import httpx',
    '',
    `# ${options.tokenHint}`,
    `API = os.environ.get("AKORT_API", ${pythonString(options.apiRoot)})`,
    'TOKEN = os.environ["AKORT_TOKEN"]',
    '',
    `body = ${toPythonLiteral(body)}`,
    '',
    'with httpx.Client(',
    '    base_url=API, headers={"Authorization": f"Bearer {TOKEN}"}, timeout=30',
    ') as client:',
  ]
  if (options.previewPending) {
    lines.push(
      `    # ${options.previewHint}`,
      '    preview = client.post(',
      '        "/v1/training/tokenization-preview",',
      '        json={',
      '            "template_key": body["template_key"],',
      '            "config": body["config"],',
      '            "dataset_version_id": body["dataset_version_id"],',
      '            "base_model_id": body["base_model_id"],',
      '        },',
      '    )',
      '    preview.raise_for_status()',
      '    body["tokenization_preview_fingerprint"] = preview.json()["fingerprint"]',
    )
  }
  lines.push(
    '    response = client.post("/v1/training/jobs", json=body)',
    '    response.raise_for_status()',
    '    job = response.json()',
    '    print(job["id"], job["status"])',
  )
  return lines.join('\n')
}

/* ------------------- Prefill from the hardware page -------------------- */

/** Fields the hardware page suggests that can be carried over to New training. */
export const PREFILL_CONFIG_KEYS = [
  'quantization',
  'max_seq_length',
  'per_device_batch_size',
  'gradient_accumulation_steps',
  'lora_r',
  'lora_alpha',
  'gradient_checkpointing',
  'optim',
  'bf16',
] as const

/**
 * Catalogue quantization word -> the template's. The capacity search says
 * `none-bf16`, the LLM template only accepts `none`; previously the suggestion
 * was carried into the form as is and the preflight rejected it with a schema
 * error.
 */
function templateQuantization(value: unknown): unknown {
  return typeof value === 'string' && value.startsWith('none-') ? 'none' : value
}

/** New training address with the suggested configuration (SFT; base model preselected). */
export function newTrainingLink(
  baseModelId: string,
  recommended: Partial<Record<(typeof PREFILL_CONFIG_KEYS)[number], unknown>>,
  templateKey = 'llm-sft-lora',
): string {
  const config = Object.fromEntries(
    PREFILL_CONFIG_KEYS.filter((key) => recommended[key] !== undefined).map((key) => [
      key,
      key === 'quantization' ? templateQuantization(recommended[key]) : recommended[key],
    ]),
  )
  const params = new URLSearchParams({
    template: templateKey,
    base_model: baseModelId,
    config: JSON.stringify(config),
  })
  return `/app/runs/new?${params.toString()}`
}

/**
 * Reads the prefill from the address. Only known fields and primitive values
 * are taken; broken JSON is ignored (the form opens with defaults).
 */
export function prefillFromSearch(params: URLSearchParams): {
  templateKey: string | null
  baseModelId: string | null
  config: Record<string, unknown>
} {
  const config: Record<string, unknown> = {}
  try {
    const raw = JSON.parse(params.get('config') || '{}') as Record<string, unknown>
    for (const key of PREFILL_CONFIG_KEYS) {
      const value = raw?.[key]
      if (['string', 'number', 'boolean'].includes(typeof value)) config[key] = value
    }
  } catch {
    // Broken address: no prefill.
  }
  return {
    templateKey: params.get('template'),
    baseModelId: params.get('base_model'),
    config,
  }
}
