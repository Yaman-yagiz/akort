/**
 * Yeni egitim formunun saf yardimcilari: sunucu yanitlarinin ek alanlari,
 * on-ucus sorunlarinin siniflandirilmasi, gorev gruplari ve "Kodu al"
 * parcaciklari. Bilesenlerden ayri tutulur ki davranis birim testle
 * dogrulanabilsin.
 */
import { BASE_URL } from '@/lib/api'
import type {
  BaseModel,
  PreflightIssue,
  PreflightResult,
  TrainingTemplate,
  Uuid,
} from '@/lib/types'

/* ------------------------------ Sunucu tipleri ----------------------------- */

/** On-ucus sorunu + (varsa) sorunu gideren yapisal config yamasi. */
export type FixableIssue = PreflightIssue & { fix?: Record<string, unknown> | null }

/** Olcume dayali sure tahmini. `measured=false` ise sayi YOKTUR. */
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

/** Egitim arka ucu karari (sunucu: services/training_backend.py). */
export interface TrainingBackendDecision {
  requested?: 'auto' | 'hf' | 'unsloth'
  backend?: 'hf' | 'unsloth'
  /** Unsloth'un secilmeme nedenleri (kodlar). */
  reasons?: string[]
}

export type TrainingPreflight = Omit<PreflightResult, 'issues'> & {
  issues: FixableIssue[]
  duration_estimate?: DurationEstimate | null
  hardware?: PreflightHardware
  training_backend?: TrainingBackendDecision
}

/** Sunucunun bu makine icin degistirdigi varsayilanlar ve nedeni. */
export interface HardwareDefaults {
  overrides?: Record<string, unknown>
  backend?: string
  gpu_model?: string | null
  message?: string
}

export type FormTemplate = TrainingTemplate & { hardware_defaults?: HardwareDefaults }

/** `is_verified`: herhangi bir donanimda olcum var; hangisi `verified_gpu_model`. */
export type CatalogModel = BaseModel & { is_verified?: boolean }

/* ----------------------------- On-ucus sorunlari ---------------------------- */

/**
 * Kullanici henuz SECMEDIGI icin olusan "sorunlar". Bunlar hata degil,
 * eksiktir: kirmizi "Kuyruga alinamaz" yerine notr kontrol listesinde
 * gosterilir (R5a).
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

/** Yamanin okunur ozeti: `quantization = none · optim = adamw_torch`. */
export function describeFix(fix: Record<string, unknown>): string {
  return Object.entries(fix)
    .map(([key, value]) => `${key} = ${String(value)}`)
    .join(' · ')
}

/* ------------------------------- Gorev gruplari ----------------------------- */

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

/** Sablon bu veri setini kabul ediyor mu (modalite + format). */
export function acceptsDataset(
  template: Pick<TrainingTemplate, 'modality' | 'accepted_formats'>,
  dataset: { modality: string; dataset_format: string },
): boolean {
  if (String(dataset.modality) !== String(template.modality)) return false
  return template.accepted_formats.length === 0
    ? false
    : template.accepted_formats.includes(dataset.dataset_format)
}

/* --------------------------------- Kodu al --------------------------------- */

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
  /** Kuyruk onceligi 1-1000; kucuk deger daha acil. Verilmezse sunucunun varsayilani (100). */
  priority?: number
  /** Birden fazla GPU'lu makinede kart; null/verilmezse Otomatik. */
  deviceIndex?: number | null
}

/** `POST /v1/training/jobs` govdesi. Arayuz ve "Kodu al" AYNI nesneyi kullanir. */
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

/** API kokunun tam adresi (goreli `/api` ise sayfanin kokenine eklenir). */
export function apiRoot(base: string = BASE_URL, origin?: string): string {
  if (/^https?:\/\//.test(base)) return base.replace(/\/$/, '')
  const host = origin ?? (typeof window === 'undefined' ? '' : window.location.origin)
  return `${host}${base}`.replace(/\/$/, '')
}

export interface SnippetOptions {
  apiRoot: string
  /** Sablon onayli tokenizasyon onizlemesi istiyor ve henuz onaylanmadi. */
  previewPending: boolean
  /** Token olusturma talimati (yorum satiri; dile gore). */
  tokenHint: string
  previewHint: string
}

/**
 * curl karsiligi. Token DEGERI yazilmaz: `$AKORT_TOKEN` ortam
 * degiskeninden okunur. Govde heredoc ile verilir; JSON icindeki tek
 * tirnak kabuk alintisini bozmaz.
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

/** JSON degerini Python literaline cevirir (true -> True, null -> None). */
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

/** Python (httpx) karsiligi; token yine ortam degiskeninden okunur. */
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

/* ------------------- Donanim sayfasindan on doldurma ------------------- */

/** Donanim sayfasinin onerdigi ve Yeni egitime tasinabilen alanlar. */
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
 * Katalogun quantization kelimesi -> sablonunki. Kapasite aramasi `none-bf16`
 * der, LLM sablonu yalnizca `none` kabul eder; eskiden oneri forma oldugu gibi
 * tasiniyor ve on kontrol sema hatasiyla reddediyordu.
 */
function templateQuantization(value: unknown): unknown {
  return typeof value === 'string' && value.startsWith('none-') ? 'none' : value
}

/** Onerilen konfigurasyonla Yeni egitim adresi (SFT; taban model onceden secili). */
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
 * Adresteki on doldurmayi okur. Yalnizca bilinen alanlar ve ilkel degerler
 * alinir; bozuk JSON yok sayilir (form varsayilanla acilir).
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
    // Bozuk adres: on doldurma yok.
  }
  return {
    templateKey: params.get('template'),
    baseModelId: params.get('base_model'),
    config,
  }
}
