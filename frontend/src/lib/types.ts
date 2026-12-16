import type { UserPermissions } from '@/lib/permissions'
import type { PrimaryMetric } from './metrics'

/** Backend API tipleri (OpenAPI ile hizali). */

export type Uuid = string

export interface Page<T> {
  items: T[]
  total: number
  limit: number
  offset: number
}

export interface ApiErrorBody {
  code: string
  message: string
  detail: Record<string, unknown>
  request_id?: string | null
}

/** Kuresel rol: hazir (admin, security_auditor, operator, researcher, viewer) ya da ozel. */
export type RoleName = 'admin' | 'security_auditor' | 'operator' | 'researcher' | 'viewer' | string

export interface User {
  id: Uuid
  email: string
  display_name: string
  is_active: boolean
  last_login_at: string | null
  roles: RoleName[]
  /** `local` (parola) ya da `oidc` (SSO; MFA'yi kimlik saglayici yurutur). */
  auth_provider?: 'local' | 'oidc' | string
  mfa_enabled?: boolean
  /** Yalnizca `/v1/auth/me`: etkin yetkiler (RBAC). */
  permissions?: UserPermissions
  /** Yalnizca `/v1/auth/me`: proje kimligi -> proje rolu. */
  project_roles?: Record<string, string>
}

/** Rol kaydi (`/v1/roles`). Hazir rollerin yetkileri sunucuda sabittir. */
export interface RoleRecord {
  id: Uuid | null
  name: string
  scope: 'global' | 'project'
  title: string
  description: string | null
  permissions: string[]
  is_builtin: boolean
  read_only: boolean
  /** Kuresel rolde kullanici, proje rolunde uyelik sayisi. */
  assigned: number
}

export interface PermissionRecord {
  code: string
  scope: 'global' | 'project'
  description: string
  read: boolean
}

export interface TokenResponse {
  access_token: string
  refresh_token: string
  token_type: string
  expires_in: number
  user: User
}

/**
 * Parola dogru, oturum henuz acilmadi. `verify`: dogrulayici kodu istenir;
 * `setup`: rol icin MFA zorunlu, once kurulur.
 */
export interface MfaChallenge {
  mfa_required: true
  purpose: 'verify' | 'setup'
  mfa_token: string
  expires_in: number
}

export interface MfaSetup {
  secret: string
  otpauth_uri: string
  issuer: string
  account: string
}

export interface MfaStatus {
  enabled: boolean
  enabled_at: string | null
  required: boolean
  managed_by_idp: boolean
  recovery_codes_remaining: number
}

export interface MfaEnabledResponse extends TokenResponse {
  recovery_codes: string[]
}

export type ProjectDomain = 'cybersecurity' | 'health' | 'general'

export interface Project {
  id: Uuid
  org_id: Uuid
  name: string
  slug: string
  description: string | null
  domain: ProjectDomain
  created_at: string
  updated_at: string
  created_by_id?: Uuid | null
  /** Terfi ve yayin icin istek sahibinden baska birinin onayi. */
  require_two_person?: boolean
  quota_gpu_hours_month?: number | null
  quota_storage_gb?: number | null
}

export interface ProjectDetail extends Project {
  stats: {
    dataset_count: number
    model_count: number
    run_count: number
    active_run_count: number
  }
}

export type Modality = 'text' | 'audio' | 'image' | 'tabular'
export type DataClassification = 'public' | 'internal' | 'confidential' | 'restricted'
export type DatasetVersionStatus = 'uploading' | 'validating' | 'ready' | 'invalid'

export interface Dataset {
  id: Uuid
  project_id: Uuid
  name: string
  description: string | null
  modality: Modality
  task_type: string
  dataset_format: string
  license: string | null
  tags: string[]
  classification: DataClassification
  retention_note: string | null
  deidentified: boolean | null
  created_at: string
  updated_at: string
}

export interface DatasetVersion {
  id: Uuid
  dataset_id: Uuid
  version_no: number
  status: DatasetVersionStatus
  content_hash: string | null
  split_hash: string | null
  row_count: number | null
  size_bytes: number
  is_immutable: boolean
  notes: string | null
  derived_from_version_id: Uuid | null
  created_at: string
}

export interface DatasetFile {
  id: Uuid
  filename: string
  role: string
  size_bytes: number
  sha256: string | null
  row_count: number | null
  content_type: string | null
  created_at: string
}

export interface DatasetVersionDetail extends DatasetVersion {
  stats_json: DatasetStats
  split_config_json: Record<string, unknown>
  validation_errors_json: Array<{ file?: string; line: number; code: string; message: string }>
  lineage_json: Record<string, unknown>
  files: DatasetFile[]
}

export interface DatasetStats {
  format?: string
  row_count?: number
  aggregate?: {
    label_distribution?: Record<string, number>
    label_ratio?: Record<string, number>
    label_count?: number
    char_length?: LengthStats
    turns?: LengthStats
    total_duration_hours?: number
    speaker_count?: number
    sample_rate_distribution?: Record<string, number>
    duration_seconds_histogram?: Array<{ bucket: string; count: number }>
  }
  split?: {
    counts?: Record<string, number>
    ratios?: Record<string, number>
    source?: string
    config?: Record<string, unknown>
  }
  leakage?: {
    pair_count: number
    threshold: number
    method: string
    leaked_eval_ratio: number
    pairs: Array<{
      train_index: number
      eval_index: number
      eval_split: string
      similarity: number
      preview: string
    }>
  }
  duplicates?: { exact_duplicate_count: number; unique_ratio: number }
  warnings?: Array<{ code: string; message: string; [key: string]: unknown }>
  files?: Array<{ filename: string; row_count: number; valid_row_count: number }>
  audio_analysis?: Record<string, unknown>
}

export interface LengthStats {
  min?: number
  max?: number
  mean?: number
  p50?: number
  p90?: number
  p95?: number
  p99?: number
  histogram?: Array<{ from: number; to: number; count: number }>
}

export interface BaseModel {
  id: Uuid
  key: string
  display_name: string
  hf_id: string | null
  local_path: string | null
  family: string
  modality: Modality
  task_types: string[]
  param_count: number
  context_length: number
  license: string | null
  requires_hf_token: boolean
  supported_quantizations: string[]
  is_verified_on_this_gpu: boolean
  /** Dogrulamanin ait oldugu GPU; calisilan makineyle ayni olmayabilir. */
  verified_gpu_model?: string | null
  notes: string | null
  /** Kaynak: hf (Hub) | local | ollama | upload (yerel modeller). */
  source?: BaseModelSource
  /** Agirlik bicimi: hf (safetensors) | gguf (yalnizca llama.cpp oturumu). */
  weights_format?: 'hf' | 'gguf'
  weights_bytes?: number | null
  weights_quantization?: string | null
}

export type BaseModelSource = 'hf' | 'local' | 'ollama' | 'upload'

/** Sunucudaki yerel model adayi (GET /v1/base-models/local). */
export interface LocalModelCandidate {
  path: string
  format: 'hf' | 'gguf'
  source: BaseModelSource
  name: string
  size_bytes: number
  file_count: number
  imported_base_model_id: Uuid | null
}

export interface LocalModelList {
  enabled: boolean
  roots: Array<{ source: BaseModelSource; path: string; writable: boolean }>
  candidates: LocalModelCandidate[]
  uploads_enabled: boolean
  truncated: boolean
}

/** Kataloga yazilacaginin onizlemesi (POST /v1/base-models/local/inspect). */
export interface LocalModelPreview {
  key: string
  display_name: string
  local_path: string
  source: BaseModelSource
  weights_format: 'hf' | 'gguf'
  weights_bytes: number | null
  weights_quantization: string | null
  family: string
  modality: Modality
  task_types: string[]
  param_count: number
  param_count_estimated: boolean
  context_length: number
  hidden_size: number | null
  num_layers: number | null
  num_attention_heads: number | null
  num_key_value_heads: number | null
  vocab_size: number | null
  license: string | null
  license_url: string | null
  has_chat_template: boolean
  missing_for_vram: string[]
  warnings: string[]
  gguf: Record<string, unknown> | null
  already_exists: boolean
}

export interface LocalUploadStatus {
  id: Uuid
  name: string
  format: 'hf' | 'gguf'
  files: Array<{ path: string; size_bytes: number; received_bytes: number }>
  chunk_bytes: number
  complete: boolean
}

export interface BaseModelDetail extends BaseModel {
  hidden_size: number | null
  num_layers: number | null
  vram_profile_json: Record<string, unknown>
  verified_configs_json: Array<{
    quantization: string
    max_seq_length: number
    batch_size: number
    peak_vram_mb: number
    note: string
  }>
}

export interface TrainingTemplate {
  key: string
  name: string
  description: string
  modality: Modality
  task_type: string
  version: string
  accepted_formats: string[]
  requires_base_model: boolean
  requires_tokenization_preview: boolean
  supports_resume: boolean
  supports_generation_samples: boolean
  /** Onceki bir model versiyonunun agirliklarindan baslatilabilir mi. */
  supports_init_from: boolean
  tags: string[]
  config_schema: JsonSchema
}

export interface JsonSchema {
  properties?: Record<string, JsonSchemaProperty>
  required?: string[]
  $defs?: Record<string, JsonSchema>
  title?: string
}

export interface JsonSchemaProperty {
  type?: string | string[]
  title?: string
  description?: string
  default?: unknown
  minimum?: number
  maximum?: number
  exclusiveMinimum?: number
  maxLength?: number
  maxItems?: number
  enum?: string[]
  anyOf?: JsonSchemaProperty[]
  const?: string
  items?: JsonSchemaProperty
  $ref?: string
}

export type JobStatus =
  'queued' | 'preparing' | 'running' | 'completed' | 'failed' | 'cancelled' | 'orphaned'

/**
 * Is hata ozeti (sunucu `failure_text`): ozet cumlesinin kodu ve AYRI ham
 * cikti. `error_message` degismez; arayuz ozeti `jobFailure.<kod>`dan kendi
 * dilinde kurar, ciktiyi cevirmeden ayri blokta gosterir.
 */
export interface JobFailure {
  code: string
  /** Ozetin ASCII Turkce hali; ceviri kurulamazsa gosterilir. */
  message: string
  detail: Record<string, unknown>
  /** Yigin izi, betigin bildirdigi hata, konteyner ciktisinin sonu. */
  output: string | null
}

/** Sunucu metninin kodlu cumlesi (`{code, params}`). */
export interface CodedPart {
  code: string
  params?: Record<string, unknown>
}

export interface TrainingJob {
  id: Uuid
  project_id: Uuid
  name: string
  template_key: string
  template_version: string
  status: JobStatus
  stage: string
  priority: number
  dataset_version_id: Uuid | null
  base_model_id: Uuid | null
  fine_tuned_model_id: Uuid | null
  estimated_vram_mb: number | null
  queued_at: string | null
  started_at: string | null
  finished_at: string | null
  error_code: string | null
  error_message: string | null
  failure?: JobFailure | null
  provider_kind: string
  /** Isin kostugu egitim arka ucu; secim sunmayan sablonda null. */
  training_backend?: 'hf' | 'unsloth' | null
  /** Birden fazla GPU'lu makinede istenen kart; null = Otomatik. */
  requested_device_index?: number | null
  is_mock: boolean
  tags: string[]
  retry_of_job_id: Uuid | null
  created_at: string
  /** Son kosunun birincil metrigi (sunucuda belirlenir). */
  primary_metric?: PrimaryMetric | null
}

export interface TrainingRun {
  id: Uuid
  job_id: Uuid
  project_id: Uuid
  mlflow_run_id: string | null
  seed: number
  total_steps: number | null
  current_step: number
  current_epoch: number
  eta_seconds: number | null
  throughput_json: Record<string, number>
  peak_vram_mb: number | null
  /** Koşunun koştuğu kart (NVML dizini); null = bilinmiyor. */
  device_index?: number | null
  /** İş konteynerinin host bellek tepesi (cgroup anon + shmem); null = ölçülmedi. */
  peak_host_ram_mb?: number | null
  avg_gpu_utilization: number | null
  duration_seconds: number | null
  final_metrics_json: Record<string, number>
  primary_metric?: PrimaryMetric | null
  is_mock: boolean
  auto_downscaled: boolean
  downscale_note: string | null
  last_heartbeat_at: string | null
  /**
   * Hükümden sonraki son işlem (model versiyonu, retention, repro) bitti.
   * null = sürüyor ya da hiç koşmadı; alan yok = eski sunucu.
   */
  post_processed_at?: string | null
  created_at: string
  resource_usage?: ResourceUsage
}

/** Bir koşunun tükettiği kaynak. Ölçülemeyen alan `null` kalır, uydurulmaz. */
export interface ResourceUsage {
  duration_seconds: number | null
  gpu_hours: number | null
  peak_vram_mb: number | null
  peak_host_ram_mb?: number | null
  tokens_per_second: number | null
  total_tokens: number | null
  total_tokens_is_estimate: boolean
  total_flops: number | null
  energy_wh: number | null
  energy_kwh: number | null
  energy: EnergySummary
  /** Tepe bellegin neyi olctugu (services/resources.peak_memory_label). */
  peak_memory?: { value_mb: number; kind: string; label: string } | null
}

export interface EnergySummary {
  measured: boolean
  /** power_not_reported | partial_coverage | no_continuous_window */
  reason: string | null
  wh: number | null
  kwh: number | null
  power_sample_count: number
  telemetry_sample_count: number
  covered_seconds: number | null
  coverage_ratio: number | null
  carbon: {
    grams_co2e: number
    region: string
    intensity_g_per_kwh: number
    source: string
    as_of: number
  } | null
}

export interface JobDetail extends TrainingJob {
  config_json: Record<string, unknown>
  vram_estimate_json: VramEstimate
  run: TrainingRun | null
  queue_position: number | null
  dataset_name: string | null
  base_model_name: string | null
}

export interface VramEstimate {
  total_mb?: number
  capacity_mb?: number
  zone?: 'green' | 'yellow' | 'red'
  utilization?: number
  fits?: boolean
  method?: string
  breakdown?: Record<string, number>
  suggestions?: Array<{
    code: string
    message: string
    field: string | null
    value: unknown
    /** Önerinin bütün config yaması (batch küçülürken birikim de artar). */
    fix?: Record<string, unknown> | null
  }>
  calibrated_from?: Record<string, unknown> | null
  /** Yalnizca Unsloth: katman sinirlari host RAM'e tasinir (MB). */
  host_ram_mb?: number | null
}

export interface PreflightIssue {
  code: string
  severity: 'error' | 'warning' | 'info'
  message: string
  field: string | null
  detail: Record<string, unknown>
}

export interface PreflightResult {
  ok: boolean
  can_queue: boolean
  vram: VramEstimate
  disk: DiskStatus
  issues: PreflightIssue[]
  resolved_config: Record<string, unknown>
  requires_tokenization_preview: boolean
  estimated_total_steps: number | null
}

export interface DiskStatus {
  total_bytes: number
  used_bytes: number
  free_bytes: number
  used_percent: number
  threshold_percent: number
  over_threshold: boolean
  checkpoint_bytes: number
  artifact_bytes: number
  /** Son pencerede silinen; nesne deposu bu alani birkac dakika gecikmeyle iade eder. */
  recently_deleted_bytes?: number
  release_window_minutes?: number
}

export interface TokenView {
  index: number
  id: number
  text: string
  in_loss: boolean
  is_special: boolean
}

export interface TokenizationSample {
  source_index: number
  rendered_text: string
  token_count: number
  loss_token_count: number
  loss_ratio: number
  truncated: boolean
  messages: Array<{ role: string; content: string }>
  /** `detail` uyarinin sayilarini tasir (or. reddedilen yanitin token sayisi). */
  warnings: Array<{ code: string; message: string; detail?: Record<string, unknown> }>
  tokens: TokenView[]
}

/** Bu orani asan ogrenilemez satirla egitim baslamaz (betik de durur). */
export const MAX_UNLEARNABLE_RATIO = 0.5

export interface TokenizationPreview {
  base_model: string
  chat_template_source: string
  pad_token: string | null
  eos_token: string | null
  bos_token: string | null
  padding_side: string
  vocab_size: number
  max_seq_length: number
  train_on_completions_only: boolean
  samples: TokenizationSample[]
  length_stats: LengthStats & {
    sampled_rows?: number
    over_max_seq_length_count?: number
    over_max_seq_length_ratio?: number
    /** Cevabi max_seq_length'te tamamen kesilen (ogrenilemez) satirlar. */
    no_loss_count?: number
    no_loss_ratio?: number
  }
  warnings: Array<{ code: string; message: string; detail?: Record<string, unknown> }>
  fingerprint: string
}

export interface MetricSeries {
  key: string
  points: Array<{ step: number; epoch: number | null; value: number; ts: string }>
}

export interface LogLine {
  ts: string
  level: string
  message: string
  seq: number
}

export interface Checkpoint {
  id: Uuid
  run_id: Uuid
  step: number
  epoch: number | null
  s3_prefix: string
  size_bytes: number
  metric_key: string | null
  metric_value: number | null
  is_best: boolean
  is_protected: boolean
  deleted_at: string | null
  created_at: string
}

/** Kosunun zaman cizelgesi olayi (`GET /runs/{id}/events`). */
export interface JobEventEntry {
  id: Uuid
  ts: string
  type: string
  payload_json: Record<string, unknown>
}

export type ModelVersionStatus = 'draft' | 'validated' | 'promoted' | 'archived'

export interface FineTunedModel {
  id: Uuid
  project_id: Uuid
  name: string
  description: string | null
  base_model_id: Uuid | null
  task_type: string
  modality: Modality
  created_at: string
}

export interface ModelVersion {
  id: Uuid
  fine_tuned_model_id: Uuid
  version_no: number
  source_run_id: Uuid | null
  source_checkpoint_id: Uuid | null
  status: ModelVersionStatus
  metrics_snapshot_json: Record<string, number>
  /** Birincil metrik (sunucuda belirlenir; arayuz tahmin etmez). */
  primary_metric?: PrimaryMetric | null
  is_mock: boolean
  promoted_at: string | null
  notes: string | null
  created_at: string
}

export interface ModelVersionDetail extends ModelVersion {
  model_name: string | null
  project_id: Uuid | null
  base_model_name: string | null
  base_model_license: string | null
  artifact_count: number
  export_count: number
}

export interface PromoteGateResult {
  allowed: boolean
  reason: string
  /** `reason`in kodlu cumleleri (`promoteGate.<kod>`); eski sunucuda yok. */
  reason_parts?: CodedPart[]
  gold_suite_id: Uuid | null
  candidate_metrics: Record<string, unknown>
  incumbent_metrics: Record<string, unknown>
  comparison: Record<string, unknown>
  requires_override: boolean
  /** Uyum dosyasinin durumu. Eksik madde varsa terfi engellenir. */
  dossier?: { complete: boolean; missing_items: string[]; gaps: string[] }
}

/** Beyan formundaki tek soru (datasheet ya da model beyani). */
export interface QuestionnaireEntry {
  key: string
  section: string
  /** Bolumun kararli anahtari; baslik arayuzde bundan kurulur. */
  section_key?: string
  question: string
  required: boolean
  annex_xi: string | null
  answer: string | null
  /** Sentetik veride "riza" gibi sorularin dogru cevabi yoktur. */
  not_applicable: boolean
  updated_at: string | null
}

export interface QuestionnaireCompleteness {
  required: number
  answered: number
  missing: string[]
  complete: boolean
}

export interface Questionnaire {
  questions: QuestionnaireEntry[]
  completeness: QuestionnaireCompleteness
}

export interface Datasheet extends Questionnaire {
  dataset_id: Uuid
  version_id: Uuid | null
  /** Platformun OLCTUGU yari. Beyanla karistirilmaz. */
  measured: Record<string, unknown>
  labeling: Record<string, unknown>
}

/**
 * Uyum dosyasi durumu. Bes deger, karistirilmadan:
 * olculdu / beyan / dayandirildi / eksik / kapsam disi.
 */
export type DossierStatus = 'measured' | 'declared' | 'derived' | 'missing' | 'out_of_scope'

export interface DossierItem {
  id: string
  section: string
  title: string
  requirement: string
  status: DossierStatus
  summary: string
  /** Ozetin kodlu cumleleri (`dossierSummary.<kod>`); bos: insan beyani. */
  summary_parts?: CodedPart[]
  basis: string[]
  gaps: string[]
  details: Record<string, unknown>
}

export interface Dossier {
  schema: string
  generated_at: string
  disclaimer: string
  model_version: { id: Uuid; model: string; version_no: number; status: string; is_mock: boolean }
  items: DossierItem[]
  nist_ai_rmf: Array<{
    function: string
    subcategory: string
    topic: string
    items: string[]
    status: DossierStatus
    note: string | null
  }>
  declarations: QuestionnaireEntry[]
  promotion: {
    status: string
    promoted_at: string | null
    events: Array<{
      ts: string
      action: string
      actor: string | null
      override_reason: string | null
    }>
  }
  summary: {
    total: number
    counts: Partial<Record<DossierStatus, number>>
    missing_items: string[]
    gaps: string[]
    complete: boolean
  }
}

export interface FileNode {
  name: string
  path: string
  size_bytes: number
  sha256: string | null
  created_at: string | null
  artifact_id: Uuid | null
  artifact_type: string | null
  bucket: string
}

export type ExportTarget =
  | 'adapter-only'
  | 'merged-safetensors'
  | 'gguf'
  | 'vllm-ready'
  | 'ollama-modelfile'
  | 'huggingface-hub'
  | 'bundle-zip'

/** GGUF kalite olcumu: her tur BF16/F16 referansa karsi (llama-perplexity). */
export interface GgufQualityRow {
  size_bytes: number
  ppl?: number
  ppl_base?: number
  ppl_ratio?: number
  kld_mean?: number
  kld_median?: number
  kld_p99?: number
  kld_p999?: number
  kld_max?: number
  same_top_p?: number
  rms_dp?: number
}

/** Kalibrasyon / degerlendirme metninin kaynagi ve ozeti. */
export interface GgufTextSource {
  dataset_version_id: Uuid
  text_field: string
  split: string | null
  rows: number
  chars: number
  sha256: string
  chunks: number
  context: number
}

export interface GgufQuality {
  reference?: { type: string; ppl?: number | null }
  evaluation?: (GgufTextSource & { reference_seconds?: number }) | null
  imatrix?: (GgufTextSource & { computed_on: string; seconds: number }) | null
  quantizations?: Record<string, GgufQualityRow>
}

export interface ExportJob {
  id: Uuid
  project_id: Uuid
  /** Kaynak: egitilmis bir versiyon YA DA (egitimsiz) katalogdaki bir taban model. */
  model_version_id: Uuid | null
  base_model_id?: Uuid | null
  target: ExportTarget
  status: 'queued' | 'preparing' | 'running' | 'completed' | 'failed' | 'cancelled'
  stage: string | null
  progress_percent: number
  queued_at: string | null
  started_at: string | null
  finished_at: string | null
  duration_seconds: number | null
  output_artifact_ids: string[]
  tool_versions_json: Record<string, string>
  quality_json?: GgufQuality
  base_model_license: string | null
  error_code: string | null
  error_message: string | null
  failure?: JobFailure | null
  requires_gpu: boolean
  created_at: string
  /** Liste yaniti: hash yerine "model adi vN" (eski sunucuda yok). */
  model_name?: string | null
  version_no?: number | null
  base_model_ref?: string | null
  artifact_count?: number
  total_size_bytes?: number
  directory_artifacts?: number
  /** Listeden dogrudan indirilebilecek ana dosya; dizin ciktilarinda yok. */
  download?: {
    name: string
    path: string
    bucket: string
    size_bytes: number
    artifact_type: string | null
  } | null
}

export interface ExportJobDetail extends ExportJob {
  config_json: Record<string, unknown>
  log_tail: string | null
  artifacts: FileNode[]
}

export interface EvaluationSuite {
  id: Uuid
  project_id: Uuid
  name: string
  description: string | null
  task_type: string
  modality: Modality
  dataset_version_id: Uuid
  metric_config_json: Record<string, unknown>
  is_gold: boolean
  created_at: string
  /** Bu setle kosulmus degerlendirme sayisi (silme onayinda soylenir). */
  run_count?: number
}

export interface EvaluationRun {
  id: Uuid
  suite_id: Uuid
  project_id: Uuid
  model_version_id: Uuid | null
  checkpoint_id: Uuid | null
  /** Hedef bir cikarim oturumuysa (tahminler oturumun ucundan). */
  inference_session_id?: Uuid | null
  /** Olculen hedefin olusturma anindaki kimligi (oturum hedefinde dolu). */
  target_json?: Record<string, unknown>
  status: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled'
  baseline_kind: string | null
  is_mock: boolean
  started_at: string | null
  finished_at: string | null
  /** Calisan kosuda iptal istendi; yurutucu konteyneri durduruyor. */
  cancel_requested_at?: string | null
  error_message: string | null
  failure?: JobFailure | null
  created_at: string
}

export interface EvaluationRunDetail extends EvaluationRun {
  results_json: EvaluationResults
  baseline_comparison_json: {
    kind?: string
    available?: boolean
    metrics?: Record<string, number>
    deltas?: Record<string, number>
    note?: string
    /** Onceki versiyon farkli hassasiyetle olculdu; karsilastirilmadi. */
    precision_mismatch?: { candidate: string | null; other: string | null }
  }
  error_analysis_json: {
    top_errors?: Array<Record<string, unknown>>
    by_cell?: Record<string, Array<Record<string, unknown>>>
    error_count?: number
  }
  suite_name: string | null
  model_name: string | null
  has_baseline: boolean
}

/** Olcumun hassasiyeti (`services/evaluation.resolve_precision`). */
export interface EvaluationPrecision {
  quantization: string | null
  reason: 'explicit' | 'served' | 'too_large' | 'no_bitsandbytes' | 'not_applicable' | 'session'
  trained_quantization?: string | null
  required_mb?: number | null
  capacity_mb?: number | null
}

export interface EvaluationResults {
  /** LLM degerlendirmesinde tabanin yuklendigi hassasiyet ve nedeni. */
  precision?: EvaluationPrecision
  f1_macro?: number
  f1_micro?: number
  f1_weighted?: number
  accuracy?: number
  pr_auc?: number
  roc_auc?: number
  labels?: string[]
  confusion_matrix?: number[][]
  per_class?: Record<string, { precision: number; recall: number; f1: number; support: number }>
  fpr_at_tpr?: Array<{ target_tpr: number; tpr: number; fpr: number; threshold: number }>
  alarm_volume_per_1000?: Array<{
    target_tpr: number
    threshold: number
    positives_per_1000: number
  }>
  brier_score?: number
  expected_calibration_error?: number
  reliability_diagram?: Array<{
    bin_low: number
    bin_high: number
    count: number
    mean_predicted: number
    observed_rate: number
  }>
  recall_oriented_thresholds?: Array<Record<string, number>>
  subgroups?: Record<string, Record<string, number>>
  class_balance?: {
    minority_ratio: number
    imbalanced: boolean
    distribution: Record<string, number>
  }
  display_policy?: {
    /** Notun kararli kodu (`displayPolicy.<kod>`); eski sonuclarda yok. */
    code?: string
    hide_accuracy?: boolean
    primary_metric?: string
    note?: string
  }
  eval_loss?: number
  perplexity?: number
  exact_match?: number
  rouge_l?: number
  wer_raw?: number
  cer_raw?: number
  wer_normalized?: number
  cer_normalized?: number
  rtf?: number
  roc_curve?: { fpr: number[]; tpr: number[] }
  pr_curve?: { precision: number[]; recall: number[] }
  support?: number
  judge_score?: number
  judge?: JudgeSummary
  evidence?: EvidenceBlock
  [key: string]: unknown
}

/**
 * Bir kosunun ORTAM parmak izi ve tekrarlanabilirlik hukmu
 * (`services/repro`).
 */
export interface RunEnvironment {
  image: {
    ref: string | null
    resolved: boolean
    image_id?: string | null
    repo_digest?: string | null
    /** Imajin derlendigi commit (OCI `org.opencontainers.image.revision`). */
    revision?: string | null
    revision_dirty?: boolean
    reason?: string | null
  }
  accelerator: {
    declared: string | null
    measured: string | null
    kind: string | null
    cuda: string | null
    cudnn: number | string | null
    /** `match` | `mismatch` | `declared_only` | `measured_only` | `unknown` */
    agreement: string
    /** Okuyan icin TEK cevap: olcum varsa odur. */
    effective: string | null
  }
  model_ref: string | null
  reproducibility: {
    /** `reproducible` | `best_effort` | `not_reproducible` */
    verdict: string
    /** Hukmu `not_reproducible` yapan olgular. */
    blockers: string[]
    /** Hukmu `best_effort`'a dusuren olgular. */
    caveats: string[]
  }
}

/** On-ucus tahmini ile OLCULEN tepe VRAM'i ayni raporda (`services/vram`). */
export interface VramCalibration {
  estimated_mb: number | null
  measured_peak_mb: number | null
  capacity_mb: number | null
  method: string | null
  predicted_zone: string | null
  conditions: Record<string, unknown>
  measured: boolean
  reason?: string
  error_ratio?: number
  error_mb?: number
  within_tolerance?: boolean
  /** `under` | `over` | `exact` */
  direction?: string
  measured_utilization?: number
  measured_zone?: string
  /** Yesil gosterilen bir yapilandirma saride kostuysa verilen guvence yanlisti. */
  zone_shifted?: boolean
  note?: string
  /** Unsloth host RAM tahmini ile işin ölçülen cgroup tepesi; ikisi de yoksa null. */
  host_ram?: HostRamCalibration | null
}

export interface HostRamCalibration {
  estimated_mb: number | null
  measured_peak_mb: number | null
  calibrated_from: Record<string, unknown> | null
  error_ratio?: number
  error_mb?: number
}

export interface RunEvidence {
  run_id: Uuid
  environment: RunEnvironment | null
  git: {
    commit: string | null
    dirty: boolean
    branch: string | null
    /** `git`: depodan okundu (host worker); `image`: imaja derlemede yazildi. */
    source?: 'git' | 'image'
  } | null
  library_versions: Record<string, unknown>
  dataset: Record<string, unknown>
  vram_calibration: VramCalibration
}

/** Belirsizlik blogu (`services/uncertainty.summarize`). */
export interface ConfidenceBlock {
  level: number
  method: string
  /**
   * METRIK BASINA yontem. `method` alani blogun genelini soyler
   * ("wilson+bootstrap") ama hangi sayinin hangisiyle uretildigini
   * soylemez; bu alan onu soyler.
   */
  methods?: Record<string, string>
  sample_count: number
  intervals: Record<string, number[]>
  underpowered: boolean
  minimum_detectable_difference: number | null
}

/**
 * Tek bir metrigin KANIT SATIRI (`services/evidence`).
 *
 * Sayinin yaninda durmasi gereken her sey. Bir alan bossa `missing`
 * onu adlandirir ve arayuz "eksik kanit" gosterir: eksigi gizlemek,
 * olculmemis bir sayiyi olculmus gibi sunmakla ayni seydir.
 */
export interface EvidenceLine {
  key: string
  value: number
  /** Kac birim uzerinde olculdu. Yargic puaninda TOPLAM ornek degil, puanlanabilen ornek. */
  sample_count: number | null
  /** `n` neyi sayiyor: ornek / sozce / sorgu. */
  unit: string | null
  /** Metrigin KENDI paydasi. WER'de n sozce, payda referans kelime sayisidir. */
  denominator: string | null
  /** `denominator`in kararli kodu (`evidenceSpec.<kod>`); eski bloklarda yok. */
  denominator_code?: string | null
  ci_method: string | null
  ci: number[] | null
  level: number | null
  split_hash: string | null
  suite_version: string | null
  /** `measured` | `derived` | `estimated` */
  source: string | null
  missing: string[]
  complete: boolean
}

export interface EvidenceBlock {
  schema: string
  context: {
    suite_version: string | null
    split_hash: string | null
    content_hash: string | null
    dataset_version_id: string | null
    /** Veri seti versiyonunun TUM satirlari. */
    row_count: number | null
    /** Olculen bolum (`test`...), o bolumun satir sayisi ve olculen ornek sayisi. */
    split?: string | null
    split_row_count?: number | null
    evaluated_count?: number | null
  }
  lines: Record<string, EvidenceLine>
  complete: boolean
  incomplete_keys: string[]
}

/**
 * LLM-as-judge ozeti.
 *
 * Puanlarin yaninda yargicin KENDI gecerliligi de tasinir: bir sayi
 * uretmis olmasi, o sayinin bir sey olctugu anlamina gelmez.
 */
export interface JudgeSummary {
  mean: number
  scored_count: number
  unscored_count: number
  std_dev: number
  distinct_scores: number
  per_criterion: Record<string, number>
  confidence?: ConfidenceBlock
  /** Kac cevap okunamadi. Yuksek oran yargicin bu ise uygun olmadigini gosterir. */
  parse_failure_rate: number | null
  /** Tum orneklere ayni puani veren olcutler: hicbir sey olcmuyorlar. */
  degenerate_criteria: string[]
  /** Yargic TUM orneklere ayni puani verdi. */
  degenerate: boolean
  /**
   * `validity.verdict === "trusted"` demektir; TEK kaynaktan turetilir.
   * Ayri bir kosulla hesaplansaydi hukumle bayrak zamanla ayrisirdi.
   */
  trustworthy: boolean
  /**
   * Uc degerli gecerlilik hukmu. Bir boolean yetmiyordu: "olculmedi"
   * ile "gecti" ayni sey degil ve tek bayrak ikisini ayiramaz.
   *
   * 21 yargic uzerinde yapilan calisma (arXiv 2606.19544), tekrar-testi
   * guvenilirligi >0.95 olan iki uretim yargicinda ciddi pozisyon
   * yanliligi buldu. Gecen testlerin hepsini gecip yine de yanli olmak
   * mumkundur.
   */
  validity?: JudgeValidity
  /** Pozisyon takasi olcumu. Yoksa takas kosulmamistir. */
  position?: JudgePosition
  /** Insan referans kumesiyle uyum. Yoksa olculmemistir. */
  human_agreement?: JudgeHumanAgreement
  warnings?: string[]
  warning?: string
  // --- Kimlik: konteynerin `judge.json` dosyasindan geri okunur ---
  /** Hangi model puanladi. */
  model_ref?: string
  /** model + rubrik + olcek + istem. Degisirse puanlar KARSILASTIRILAMAZ. */
  fingerprint?: string
  /** Yargic bir cikarim oturumunda calistiysa motoru ve oturumu; yoksa konteynerde yuklendi. */
  runtime?: {
    kind?: string
    engine?: string | null
    quantization?: string | null
    session_id?: string | null
    served_model_name?: string | null
  } | null
  scale?: number[]
  criteria?: string[]
  reference_probe_count?: number
  /** Referans cevaplara verilen ortalama puan (kalibrasyon sondasi). */
  reference_mean?: number | null
}

/** Tek bir gecerlilik kontrolunun sonucu. */
export interface JudgeCheck {
  name: string
  /** `passed` | `failed` | `not_measured` */
  status: string
  /** Gerekcesiz hukum, hukum degildir. ASCII Turkce; arayuz `code`'dan kurar. */
  detail: string
  /** Kararli kod (`judgeCheck.<code>`); eski kosularda yok. */
  code?: string
  params?: Record<string, unknown>
  /** Birden fazla gerekceli kontrolde her gerekcenin kodu, sirasiyla. */
  parts?: Array<{ code: string; params?: Record<string, unknown> }>
}

export interface JudgeValidity {
  /** `trusted` | `unverified` | `untrusted` */
  verdict: string
  checks: JudgeCheck[]
  failed: string[]
  not_measured: string[]
}

/**
 * Pozisyon takasi: ayni cift IKI SIRAYLA da karsilastirilir.
 *
 * Icerige bakan bir yargic iki sirada da ayni cevabi secer; pozisyona
 * bakan ikisinde de ayni KONUMU secer ve iki yanit celisir.
 */
export interface JudgePosition {
  measured: boolean
  reason?: string
  /** `reason`in kararli kodu (`judgeCheck.<kod>`). */
  reason_code?: string
  pair_count?: number
  unreadable_count?: number
  /** Tarafsiz deger 0.50. Sapma dogrudan pozisyon yanliligidir. */
  first_position_rate?: number
  position_bias?: number
  conflict_rate?: number
  consistent_count?: number
  /** Iki sirada da ayni karar verilen orneklerde altin cevabin kazanma orani. */
  reference_win_rate?: number | null
  bias_threshold?: number
  conflict_threshold?: number
  position_biased?: boolean
  inconsistent?: boolean
  underpowered?: boolean
  criterion?: string | null
  skipped_identical?: number
  warnings?: string[]
  /** `warnings` ile ayni sirada, makine okunur kod + sayilar. */
  warning_items?: Array<{ code: string; params?: Record<string, unknown> }>
}

/**
 * Insan referansiyla uyum.
 *
 * Ham eslesme, iki tarafin rastgele de ayni puani verebilecegini yok
 * sayar. Kappa sansa duseni cikarir; ikisi arasindaki fark
 * (`inflation`) tam-eslesmenin ne kadar sistiginin olcusudur.
 */
export interface JudgeHumanAgreement {
  item_count: number
  raw_agreement: number | null
  kappa: number | null
  weights: string | null
  inflation: number | null
  interpretation: string
  floor: number
  meets_floor: boolean
  underpowered: boolean
  minimum_items: number
  label_project_id?: string
  eval_run_id?: string
  criterion?: string | null
  scale?: number[]
  uncertain_count?: number
  unmatched_count?: number
  annotated_count?: number
}

/** Bir taramanin tek denemesi. Her deneme SIRADAN bir egitim isidir. */
export interface SweepTrial {
  job_id: Uuid
  name: string
  status: JobStatus
  config: Record<string, unknown>
  /** Metrigi olmayan deneme LISTEDEN ATILMAZ; `rank` almaz. */
  metric_value: number | null
  duration_seconds: number | null
  error_code: string | null
  rank: number | null
  /** OOM sonrası küçültülerek yeniden denenen denemenin kaynak işi. */
  retry_of_job_id?: Uuid | null
}

export interface SweepSummary {
  metric_key: string
  /** Metrigin yonu backend'den gelir. */
  lower_is_better?: boolean
  trial_count: number
  scored_count: number
  statuses: Record<string, number>
  best: SweepTrial | null
  trials: SweepTrial[]
  /** Kazanan ile ikinci arasindaki fark. */
  margin?: number
  /** En iyi ile en kotu arasindaki yayilim. */
  range?: number
  /** Fark, yayilimin %10'undan kucukse siralama gurultu olabilir. */
  margin_is_narrow?: boolean
  /** Dar farkta gercekte kac adayin ayirt edilemedigi. */
  indistinguishable_count?: number
  margin_note?: string
  /**
   * Aramanin NE KADARA mal oldugu. Bu sayilar olmadan "en iyi
   * konfigurasyon bu" cumlesi, aramanin ne kadarinin gerceklestigini
   * gizler.
   */
  budget?: {
    measured_trials: number
    total_seconds: number | null
    mean_seconds: number | null
    max_seconds: number | null
  }
  failures?: {
    count: number
    by_code: Record<string, number>
    unscored_count: number
  }
  /** Tamamlanan denemelerin gercekten urettigi degerlendirme metrikleri. */
  reported_metrics?: string[]
  /** Siralama metrigi olarak secilebilecekler (sablonun ve denemelerin). */
  metric_options?: string[]
  /** Denemeler tamamlandi ama hicbiri siralama metrigini uretmedi. */
  metric_missing?: boolean
  /** Ayni taramayi ikinci kez uretmek icin gereken her sey. */
  reproduction?: {
    strategy: string | null
    seed: number | null
    requested_trials: number | null
    queued_trials: number | null
    search_space: Record<string, unknown> | null
    rejected: Array<Record<string, unknown>>
    rejected_count: number
    coverage: number | null
  }
}

export interface Sweep {
  id: Uuid
  project_id: Uuid
  name: string
  template_key: string
  strategy: 'grid' | 'random'
  seed: number
  metric_key: string
  search_space_json: Record<string, unknown>
  base_config_json: Record<string, unknown>
  requested_trials: number
  queued_trials: number
  /** On-ucusun reddettigi kombinasyonlar SESSIZCE atilmaz. */
  rejected_json: Array<{
    /** Denenen alan degerleri - cozumlenmis konfigurasyonun TAMAMI degil. */
    overrides?: Record<string, unknown>
    code?: string | null
    reason?: string
    /** On-ucus reddinde denemeyi dusuren sorunlar (kod + sayilar). */
    issues?: PreflightIssue[]
    /** Kodun metnindeki sayilar (or. sablon adi). */
    detail?: Record<string, unknown>
  }>
  status: string
  created_at: string
}

export interface SweepDetail extends Sweep {
  summary: SweepSummary
}

/** Tarama silmenin sonucu: kosmus denemeler Egitimler'de kalir. */
export interface SweepDeleteResult {
  deleted_trials: number
  kept_trials: number
  deleted_models: number
}

/** `POST /training/sweeps/plan`: bir denemenin on-ucus sonucu (kayit yazilmaz). */
export interface SweepTrialPlan {
  overrides: Record<string, unknown>
  can_queue: boolean
  issues: PreflightIssue[]
  vram_mb: number | null
  vram_capacity_mb: number | null
  /** Yalnizca olculmus gecmisten; olculmemisse null (uydurulmaz). */
  duration_seconds: number | null
}

export interface SweepPlan {
  requested: number
  viable: number
  trials: SweepTrialPlan[]
  /** Her denemede ortak sorun: taramanin kendisine aittir, bir kez gosterilir. */
  common_issues: PreflightIssue[]
  metric_key: string
  lower_is_better: boolean
  metric_options: string[]
  requires_tokenization_preview: boolean
  estimated_seconds: number | null
  estimated_trials: number
}

/** Zincirlenebilir bir model versiyonu (`/training/init-from-candidates`). */
export interface InitFromCandidate {
  id: Uuid
  model_name: string
  version_no: number
  source_template_key: string
  status: string
  created_at: string
}

export type LabelTaskKind = 'text-classification' | 'transcript-correction' | 'judge-score'

export interface LabelProject {
  id: Uuid
  project_id: Uuid
  name: string
  description: string | null
  kind: LabelTaskKind
  source_dataset_version_id: Uuid
  label_schema_json: {
    labels?: string[]
    multi_label?: boolean
    language?: string
    version?: string
    /** Yargic referans kumelerinde: insanin puanlayacagi olcek. */
    scale?: number[]
    criterion?: string
  }
  /**
   * Etiketleyiciye gosterilen yonerge. Yazili olmayan bir yonerge, her
   * etiketleyicinin kafasindaki FARKLI bir yonergedir; etiketler
   * arasindaki tutarsizligin en yaygin kaynagi budur.
   */
  guideline_md?: string | null
  /** Yargic gecerliligi icin uretilen kumelerde kaynak degerlendirme. */
  source_eval_run_id?: Uuid | null
  status: string
  exported_dataset_version_id: Uuid | null
  created_at: string
}

export interface LabelProjectDetail extends LabelProject {
  progress: {
    total: number
    counts: Record<string, number>
    annotated: number
    progress: number
    /**
     * Altin orneklerde isabet. Dusuk isabet iki sey anlatabilir:
     * etiketleyiciler farkli orneklerde yaniliyorsa sorun dikkattir,
     * herkes AYNI ornekte yaniliyorsa sorun yonergededir. Bu yuzden
     * yanlislar tek tek dondurulur.
     */
    golden?: {
      measured: boolean
      total: number
      reason?: string
      answered?: number
      correct?: number
      accuracy?: number
      misses?: Array<{
        order_index: number
        expected: Record<string, unknown>
        actual: Record<string, unknown>
        annotator_id: string | null
      }>
    }
  }
}

export interface LabelTask {
  id: Uuid
  label_project_id: Uuid
  order_index: number
  payload_json: {
    text?: string
    existing_label?: string
    audio_path?: string
    duration?: number
    speaker_id?: string | null
    raw?: Record<string, unknown>
    /** Yargic referansi: beklenen cevap ve puanlanacak cevap (yargicin puani YOK). */
    reference?: string
    answer?: string
  }
  status: string
}

export interface InfrastructureNode {
  id: Uuid
  hostname: string
  provider_kind: string | null
  gpu_model: string | null
  gpu_count: number
  vram_total_mb: number
  cpu_cores: number | null
  ram_total_mb: number | null
  driver_version: string | null
  cuda_version: string | null
  /** Birlesik bellek: VRAM ayri sayac degil, sistem bellegidir. */
  unified_memory?: boolean
  backend?: string | null
  /** Kartların envanteri ve son nabzın ölçümü (eski sunucuda yok). */
  devices?: GpuDevice[]
  status: string
  last_heartbeat_at: string | null
  heartbeat_stale: boolean
  telemetry: TelemetrySample | null
}

/** Düğümdeki bir GPU kartı (`services/gpu_devices`); ölçülemeyen alan null. */
export interface GpuDevice {
  index: number
  name: string
  memory_total_mb: number | null
  unified_memory: boolean
  uuid: string | null
  compute_capability: string | null
  memory_used_mb: number | null
  utilization_percent: number | null
  temperature_c: number | null
  power_watts: number | null
}

/** Kart seçicinin verisi (`GET /v1/infrastructure/devices`). */
export interface GpuDevicesPayload {
  node: string | null
  multi_gpu: boolean
  devices: GpuDevice[]
}

export interface TelemetrySample {
  ts: string
  /** Örneğin okunduğu kart; null = 0. kart (eski kayıt). */
  device_index?: number | null
  vram_used_mb: number
  vram_total_mb: number
  /** null = host kullanim yuzdesini olcemiyor (birlesik bellekli macOS). */
  utilization_percent: number | null
  temperature_c: number | null
  power_watts: number | null
  throttling: boolean
  host_ram_used_mb: number | null
  host_ram_total_mb: number | null
}

/** Bellek defterinde bir isin ayirmasi (`services/admission`). */
export interface MemoryLedgerEntry {
  id: Uuid
  kind: 'training' | 'evaluation' | 'export' | 'rag'
  ref_id: Uuid | null
  /** Baska projenin egitiminde gizlenir (`restricted: true`). */
  label: string | null
  memory_mb: number
  status: 'waiting' | 'held'
  priority: number
  /** Yerleştiği kart; bekleyen Otomatik ayırmada null. */
  device_index?: number | null
  /** İstenen kart; null = Otomatik. */
  requested_device_index?: number | null
  requested_at: string | null
  admitted_at: string | null
  detail: {
    needed_mb?: number
    budget_mb?: number
    held_mb?: number
    sessions_mb?: number
    free_mb?: number
    waiting_ahead?: number
    blocked_by?: string | null
    checked_at?: string
    device_index?: number | null
    device_missing?: boolean
  }
  restricted?: boolean
}

export interface MemoryLedger {
  total_mb: number
  budget_mb: number
  held_mb: number
  sessions_mb: number
  free_mb: number
  unified_memory: boolean
  held: MemoryLedgerEntry[]
  waiting: MemoryLedgerEntry[]
  /** Kart başına bütçe. Birden fazla kartta üst alanlar toplamdır (eski sunucuda yok). */
  devices?: MemoryLedgerDevice[]
}

export interface MemoryLedgerDevice {
  device_index: number
  device_name: string | null
  total_mb: number
  budget_mb: number
  held_mb: number
  sessions_mb: number
  free_mb: number
  unified_memory: boolean
}

export interface InfrastructureOverview {
  nodes: InfrastructureNode[]
  compute_provider: string
  gpu_concurrency: number
  queues: Record<string, number>
  active_job: { id: Uuid; name: string; stage: string; status: string } | null
  /** Kosan butun egitimler (coklu yuvada birden fazla; eski sunucuda yok). */
  active_jobs?: Array<{
    id: Uuid | null
    name: string | null
    stage: string
    status: string
    estimated_vram_mb: number | null
    /** Koşunun kartı (birden fazla kartta); henüz yerleşmediyse null. */
    device_index?: number | null
    restricted?: boolean
  }>
  /** Bellek defteri (yalnizca coklu yuvada; tek yuvada null). */
  memory_ledger?: MemoryLedger | null
  queue: Array<{
    id: Uuid
    /** Kuyrukta yalnizca egitim yoktur; export'lar da burada listelenir. */
    kind: 'training' | 'export'
    name: string
    queued_at: string | null
    estimated_vram_mb: number | null
    position: number
  }>
  running_exports: Array<{ id: Uuid; target: string; status: string }>
  disk: DiskStatus
}

export interface DashboardData {
  counts: {
    datasets: number
    models: number
    runs: number
    promoted_versions: number
    exports: number
  }
  active_runs: Array<{
    job_id: Uuid
    run_id: Uuid | null
    name: string
    status: JobStatus
    stage: string
    is_mock: boolean
    current_step: number
    total_steps: number | null
    eta_seconds: number | null
    peak_vram_mb: number | null
  }>
  recent_runs: Array<{
    run_id: Uuid
    job_id: Uuid
    name: string
    status: JobStatus
    template_key: string | null
    is_mock: boolean
    duration_seconds: number | null
    final_metrics: Record<string, number>
    /** Sunucuda belirlenen birincil metrik; olculmemisse null. */
    primary_metric?: PrimaryMetric | null
    created_at: string
  }>
  queue_length: number
  total_gpu_seconds: number
  total_gpu_hours: number
  /** Sablon basina en iyi sonuc (son 30 gun, birincil metrige gore). */
  best_metrics: Record<string, DashboardBestResult>
  /** Yol haritasi icin gercek sayilar (eski sunucuda yok). */
  lifecycle?: DashboardLifecycle
  /** Eyleme donuk ogeler (eski sunucuda yok). */
  attention?: DashboardAttention
  disk: DiskStatus
  gpu: {
    /** .env'deki planlama butcesi (hedef makine), calisilan makine degil. */
    name: string
    vram_total_mb: number
    provider: string
    /** Bu kurulumda gercekten nabiz gonderen dugum; yoksa null. */
    detected_name: string | null
    detected_vram_total_mb: number | null
    detected_hostname: string | null
    /** On-ucusun karsilastirdigi kapasite (olculen dugum ya da etkin profil). */
    capacity_mb?: number
    capacity_source?: string
  }
}

export interface DashboardBestResult extends PrimaryMetric {
  run_id: Uuid
  job_id: Uuid
  name: string
}

export interface DashboardLifecycle {
  ready_datasets: number
  completed_runs: number
  completed_evaluations: number
  model_versions: number
  completed_exports: number
}

export interface DashboardAttention {
  window_days: number
  failed_runs: Array<{
    job_id: Uuid
    name: string
    error_code: string | null
    error_message: string | null
    finished_at: string | null
    created_at: string
  }>
  failed_runs_total: number
  pending_approvals: number
  orphaned_jobs: number
  checkpoint_heavy_runs: Array<{
    job_id: Uuid
    name: string
    checkpoint_bytes: number
    checkpoints: number
  }>
}

/** `/v1/dashboard/pulse`: menu rozetleri ve kenar cubugu nabzi (tek hafif istek). */
export interface NavPulse {
  running_jobs: number
  queued_jobs: number
  pending_approvals: number
  queue_length: number
  disk: { used_percent: number; threshold_percent: number; over_threshold: boolean }
  /** `ts`: olcum zamani; eski olcum arayuzde "simdi" gibi gosterilmez. */
  vram: { used_mb: number; total_mb: number; ts?: string; unified_memory?: boolean } | null
}

export interface RemoteInspectResult {
  source_type: string
  ref: string
  columns: string[]
  rows: Array<Record<string, unknown>>
  /** Hugging Face: secilebilir config/split ciftleri. */
  available: Array<{ config: string; split: string }>
  /** Kaggle: arsivdeki dosyalar. */
  available_files: string[]
  config: string | null
  split: string | null
  file: string | null
  suggested_mapping: Record<string, string>
  required_fields: string[]
  optional_fields: string[]
  /** Secilen kaynaktaki toplam satir; bilinmiyorsa null. */
  total_rows?: number | null
  /** Bir ice aktarmada alinabilecek en fazla satir. */
  max_rows?: number
}

export interface HubImportPreview {
  key: string
  display_name: string
  hf_id: string
  family: string
  modality: string
  task_types: string[]
  param_count: number
  context_length: number
  hidden_size: number | null
  num_layers: number | null
  num_attention_heads: number | null
  num_key_value_heads: number | null
  vocab_size: number | null
  license: string | null
  license_url: string | null
  requires_hf_token: boolean
  supported_quantizations: string[]
  hub: { downloads?: number; last_modified?: string; tags?: string[]; gated?: boolean }
  already_exists: boolean
  /** Bos degilse VRAM hesaplayicisi bu model icin calismaz. */
  missing_for_vram: string[]
}

export interface AuditFacets {
  actions: Array<{ value: string; group: string; count: number }>
  object_types: Array<{ value: string; count: number }>
  results: Array<{ value: string; count: number }>
}

export interface AuditLogEntry {
  id: Uuid
  ts: string
  user_id: Uuid | null
  actor_email: string | null
  action: string
  object_type: string | null
  object_id: string | null
  project_id: Uuid | null
  ip: string | null
  user_agent: string | null
  result: 'success' | 'denied' | 'error'
  detail: Record<string, unknown>
}

// --- Donanim, quantization ve kapasite hesabi -------------------------------

export type ComputeBackendKind = 'cuda' | 'mps' | 'rocm' | 'cpu'
export type CapacityZone = 'green' | 'yellow' | 'red'
export type MetricsSourceKind = 'host-agent' | 'host-mount' | 'container' | 'unknown'

export interface BackendCapabilities {
  bitsandbytes: boolean
  paged_optimizers: boolean
  flash_attention: boolean
  gradient_checkpointing: boolean
  torch_compile: boolean
  mlx: boolean
  llama_cpp: boolean
  vllm: boolean
  container_gpu_passthrough: boolean
}

export interface HardwareProfile {
  key: string
  name: string
  backend: ComputeBackendKind
  hardware_class: string
  accelerator_memory_mb: number
  usable_memory_mb: number
  usable_memory_fraction: number
  /** Katalogdaki ayrik kart profilinde null: kart makineyi tanimlamaz. */
  system_ram_mb: number | null
  cpu_cores: number | null
  unified_memory: boolean
  compute_capability: string | null
  memory_bandwidth_gbps: number | null
  /** Üreticinin bildirdiği tepe güç; ölçüm değildir. */
  tdp_watts: number | null
  vendor: string
  notes: string[]
  /** `notes` ile ayni sirada, makine okunur kod + sayilar (`hardwareNote.<kod>`). */
  note_items?: Array<{ code: string; message: string; detail?: Record<string, unknown> }>
  /** Donanim OLCULEMEDIGINDE kullanilan yedek profil mi. Hedef kart DEGIL. */
  is_fallback: boolean
  capabilities: BackendCapabilities
}

export interface TrainingQuantizationSpec {
  key: string
  name: string
  family: string
  bits: number
  bytes_per_param: number
  backends: ComputeBackendKind[]
  requires_prequantized: boolean
  quality_loss: string
  speed_note: string
  description: string
  recommended_for_8gb: boolean
}

export interface ExportQuantizationSpec {
  key: string
  name: string
  family: string
  bits_per_weight: number
  bytes_per_param: number
  targets: string[]
  /** kayipsiz | cok-yuksek | yuksek | orta | dusuk | cok-dusuk */
  quality: string
  recommended: boolean
  description: string
}

export interface CapacityBlocker {
  code: string
  message: string
  severity: 'error' | 'warning' | 'info'
  detail: Record<string, unknown>
}

export interface RecommendedTrainingConfig {
  quantization: string
  max_seq_length: number
  per_device_batch_size: number
  gradient_accumulation_steps: number
  lora_r: number
  lora_alpha: number
  gradient_checkpointing: boolean
  optim: string
  bf16: boolean
  estimated_vram_mb: number
  utilization: number
  zone: CapacityZone
  tight: boolean
}

export interface TrainingFeasibility {
  feasible: boolean
  zone: CapacityZone
  estimate_mb: number
  usable_memory_mb: number
  utilization: number
  method: string
  breakdown: Record<string, number>
  blockers: CapacityBlocker[]
  suggestions: Array<Record<string, unknown>>
  recommended_config: RecommendedTrainingConfig | null
}

export interface InferenceFeasibility {
  feasible: boolean
  zone: CapacityZone
  weights_mb: number
  kv_cache_mb: number
  overhead_mb: number
  total_mb: number
  usable_memory_mb: number
  utilization: number
  context_length: number
  max_context_tokens: number
  estimated_tokens_per_sec: number | null
  blockers: CapacityBlocker[]
}

export interface QuantizationMatrixRow extends TrainingQuantizationSpec {
  supported_on_hardware: boolean
  feasible: boolean
  zone: CapacityZone
  estimate_mb: number
  blockers: CapacityBlocker[]
}

export interface CapacityResponse {
  hardware: HardwareProfile
  model_name: string | null
  training: TrainingFeasibility
  inference: InferenceFeasibility
  quantization_matrix: QuantizationMatrixRow[]
  recommended_config: RecommendedTrainingConfig | null
}

export interface ModelCompatibilityRow {
  base_model_id: Uuid
  key: string
  display_name: string
  param_count: number
  family: string | null
  modality: string
  license: string | null
  requires_hf_token: boolean
  is_verified_on_this_gpu: boolean
  /** Dogrulamanin ait oldugu GPU; calisilan makineyle ayni olmayabilir. */
  verified_gpu_model?: string | null
  trainable: boolean
  training_zone: CapacityZone
  training_estimate_mb: number
  best_training_quantization: string | null
  recommended_config: RecommendedTrainingConfig | null
  inferable: boolean
  inference_zone: CapacityZone
  inference_estimate_mb: number
  max_context_tokens: number
  estimated_tokens_per_sec: number | null
  blockers: CapacityBlocker[]
}

export interface CompatibilityMatrix {
  hardware: HardwareProfile
  rows: ModelCompatibilityRow[]
  trainable_count: number
  inferable_count: number
}

export interface CustomHardwareInput {
  name: string
  backend: ComputeBackendKind
  accelerator_memory_mb: number
  system_ram_mb: number
  cpu_cores: number
  unified_memory?: boolean
  memory_bandwidth_gbps?: number | null
  compute_capability?: string | null
}

export interface CapacityRequest {
  hardware_profile?: string | null
  custom_hardware?: CustomHardwareInput | null
  base_model_id?: Uuid | null
  param_count?: number | null
  hidden_size?: number | null
  num_layers?: number | null
  vocab_size?: number | null
  num_attention_heads?: number | null
  num_key_value_heads?: number | null
  context_length?: number | null
  quantization?: string
  lora_r?: number
  target_modules_preset?: string
  per_device_batch_size?: number
  max_seq_length?: number
  gradient_checkpointing?: boolean
  optim?: string
  full_finetune?: boolean
  inference_quantization?: string
  inference_context_tokens?: number
  concurrent_sequences?: number
}

export interface HostMetricsPayload {
  source: MetricsSourceKind
  source_description: string
  trustworthy: boolean
  hostname: string | null
  platform: string | null
  machine: string | null
  cpu: {
    logical_cores: number | null
    physical_cores: number | null
    usage_percent: number | null
    model: string | null
    load_average: number[] | null
  }
  memory: {
    total_mb: number | null
    used_mb: number | null
    used_percent: number | null
    swap_used_mb: number | null
    /** Host ajaninin CPU kopyalama olcumu (GB/s); olculmediyse null. */
    bandwidth_gbps?: number | null
  }
  disks: Array<{
    path: string
    total_bytes: number
    used_bytes: number
    free_bytes?: number
    used_percent?: number
  }>
  gpus: MeasuredGpu[]
  agent_version: string | null
  warnings: string[]
  /** Olcumun yapildigi an (yanit onbellekten gelebilir). */
  measured_at?: string | null
}

/**
 * Olculen GPU. Host ajani (`source` yok, NVML) ya da API konteyneri GPU
 * goremediginde GPU worker'inin NVML olcumu (`source: 'worker'`).
 */
export interface MeasuredGpu {
  name?: string | null
  count?: number | null
  memory_total_mb?: number | null
  memory_used_mb?: number | null
  memory_source?: string | null
  unified_memory?: boolean | null
  utilization_percent?: number | null
  temperature_c?: number | null
  power_watts?: number | null
  driver_version?: string | null
  cuda_version?: string | null
  compute_capability?: string | null
  source?: string | null
  node?: string | null
}

// --- Kimlik bilgileri -------------------------------------------------------

/**
 * Bir sirrin DURUMU. Deger alani bilerek YOKTUR: API token'in duz metnini
 * hicbir kosulda dondurmez (Bolum 0.2), yalnizca maskeli `hint` doner.
 */
export interface CredentialStatus {
  name: string
  configured: boolean
  source: 'managed' | 'env' | 'none'
  hint: string | null
  description: string | null
  env_var: string | null
  rotated_at: string | null
  rotated_by_email: string | null
  editable: boolean
  /** Hugging Face token'lari: Hub'dan okunan yetki; bilinmiyorsa null. */
  token_scope?: 'read' | 'write' | null
}

/** Kayitli token'in servise karsi sinanmasi (token degeri yer almaz). */
export interface CredentialCheck {
  code: string
  status: 'ok' | 'warn' | 'fail' | 'unknown'
  detail: Record<string, string | number | null>
}

export interface CredentialTestResult {
  name: string
  ok: boolean
  checked_at: string
  account: string | null
  token_name: string | null
  scope: 'read' | 'write' | null
  checks: CredentialCheck[]
}

// --- Calistirma onizlemesi --------------------------------------------------

export interface RunPreviewEnvEntry {
  name: string
  value: string | null
  secret: boolean
  note?: string
  /** Notun kararli kodu; arayuz metni `runPreviewText.<kod>`dan. */
  note_code?: string
  configured?: boolean
}

export interface RunPreviewItem {
  code: string
  message: string
  detail?: Record<string, unknown>
}

export interface RunPreview {
  /** Konteynerde `/workspace/config.json` olarak yer alan icerik. */
  config_json: Record<string, unknown>
  container: {
    image: string
    entrypoint: string
    requires_gpu: boolean
    queue: string
    user: string
    network: string
    /** Ag kurali kodlu (`network` ayni metnin eski bicimi). */
    network_item?: RunPreviewItem
    mounts: Array<{ host: string; container: string; mode: string }>
    workdir: string
    exit_codes: Record<string, string>
  }
  environment: RunPreviewEnvEntry[]
  notes: string[]
  /** `notes` ile ayni notlar, ayni sirayla, kodlu. */
  note_items?: RunPreviewItem[]
}

// --- Hugging Face Hub'a yayinlama -------------------------------------------

export interface PublishBlocker {
  code: string
  message: string
  severity: 'error' | 'warning'
  detail: Record<string, unknown>
}

export interface PublishReadiness {
  can_publish: boolean
  blockers: PublishBlocker[]
  /** Hangi agirliklar yuklenebilir: adapter her zaman, digerleri export'a bagli. */
  available_sources: string[]
}

// --- Retrieval degerlendirmesi (RAG) ----------------------------------------

export interface RagCorpus {
  id: Uuid
  project_id: Uuid
  name: string
  description: string | null
  source_dataset_version_id: Uuid | null
  text_field: string
  chunk_size: number
  chunk_overlap: number
  chunk_count: number
  created_at: string
}

export interface RagChunk {
  ordinal: number
  /** Gommeye giden metin: baglam + govde. */
  text: string
  /** Eklenen ust baglam; yoksa null. */
  context?: string | null
  source_row: number | null
  token_estimate: number | null
}

export interface RagChunkPreview {
  /** Baglam onekinin parca metnindeki payi (0-1). */
  context_ratio: number
  total_rows: number
  sampled_rows: number
  chunks_from_sample: number
  estimated_total_chunks: number
  /** true ise toplam, orneklemden genisletilmis TAHMINDIR. */
  is_estimate: boolean
  rows_missing_text_field: number
  available_fields: string[]
  chunk_chars_min: number
  chunk_chars_mean: number
  chunk_chars_max: number
  estimated_tokens_per_chunk: number
  chunks: RagChunk[]
  warnings: string[]
}

export interface RagIndex {
  id: Uuid
  corpus_id: Uuid
  label: string
  model_ref: string
  dimensions: number
  normalized: boolean
  status: 'pending' | 'running' | 'ready' | 'failed' | 'cancelled'
  embedded_count: number
  error_message: string | null
  failure?: JobFailure | null
  cancel_requested_at?: string | null
  /** Gommenin calistigi cihaz (cuda | cpu); null = bilinmiyor. */
  device?: string | null
  started_at: string | null
  finished_at: string | null
}

export interface RagQuerySet {
  id: Uuid
  corpus_id: Uuid
  name: string
  description: string | null
  query_count: number
  created_at: string
}

/** Veri setinden kurulan sorgu kumesinin dokumu (services/rag_query_sets.py). */
export interface RagQuerySetBuildStats {
  rows: number
  matched: number
  unmatched: number
  empty: number
  oversized: number
  used: number
  documents: number
  unmatched_examples: string[]
}

export interface RagQuerySetBuild {
  query_set: RagQuerySet
  stats: RagQuerySetBuildStats
}

export interface RagEvaluation {
  id: Uuid
  index_id: Uuid
  query_set_id: Uuid
  top_k: number
  /** vector | keyword | hybrid */
  retrieval_mode: string
  rerank_top_n: number | null
  reranker_model_ref: string | null
  /** Uctan uca olcumde yaniti ureten cikarim oturumu. */
  inference_session_id?: Uuid | null
  generation_json?: Partial<RagGenerationConfig>
  status: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled'
  results_json: RagResults
  error_message: string | null
  failure?: JobFailure | null
  cancel_requested_at?: string | null
  device?: string | null
  started_at: string | null
  finished_at: string | null
  created_at: string
}

export interface RagEvaluationDetail extends RagEvaluation {
  /** Kirilimin parca metnini hangi korpustan okuyacagi. */
  corpus_id: Uuid | null
  per_query_json: Array<{
    query: string
    relevant: number[]
    retrieved: number[]
    scores: number[]
    hit: boolean
    /** Uctan uca olcum: oturumun yaniti ve (varsa) referansa gore puani. */
    answer?: string | null
    reference_answer?: string | null
    answer_rouge_l?: number
    /** Buyuk/kucuk harf ve noktalama yok sayilarak. */
    answer_rouge_l_normalized?: number
    /** Kaynaga dayanma (services/rag_grounding.py); eski olcumlerde yok. */
    answer_support?: number | null
    unsupported_numbers?: string[]
    latency_ms?: number
    prompt_tokens?: number | null
    completion_tokens?: number | null
    error?: string
  }>
}

export interface RagGenerationConfig {
  context_top_n: number
  max_tokens: number
  system_prompt: string | null
}

/** Uctan uca olcumun yanit metrikleri (`results_json.answers`). */
export interface RagAnswerMetrics {
  queries: number
  answered: number
  failed: number
  scored: number
  answer_rouge_l: number | null
  answer_exact_match: number | null
  /** Buyuk/kucuk harf ve noktalama yok sayilarak (eski olcumlerde yok). */
  answer_rouge_l_normalized?: number | null
  answer_exact_match_normalized?: number | null
  latency_ms_p50: number | null
  latency_ms_p95: number | null
  completion_tokens_mean: number | null
  model: string
  /** 0: kapali kitap taban cizgisi (baglamsiz). */
  context_top_n: number
  closed_book?: boolean
  max_tokens: number
  /** Kaynaga dayanma: icerik kelimelerinin parcalarda gecme orani (ortalama). */
  support_mean?: number | null
  answers_with_unsupported_numbers?: number
  unsupported_numbers_rate?: number | null
  /** Cevabin karsilastirildigi getirilen parca sayisi. */
  grounding_sources?: number
}

/** Tek cevabin kaynaga dayanmasi (POST /rag/grounding). */
export interface RagGrounding {
  support: number | null
  content_words: number
  unsupported_numbers: string[]
}

/** Getirme metrikleri (`recall@10` ...) ve uctan uca olcumde `answers` blogu. */
export type RagResults = { [metric: string]: number | RagAnswerMetrics | undefined } & {
  answers?: RagAnswerMetrics
}

export interface RagComparison {
  baseline: { id: Uuid; metrics: Record<string, number> }
  candidate: { id: Uuid; metrics: Record<string, number> }
  comparison: Record<
    string,
    { baseline: number; candidate: number; delta: number; relative: number }
  >
}

// --- Değerlendirme geçmişi: trend ve örnek bazında fark ---------------------

export interface TrendPoint {
  eval_run_id: string
  finished_at: string | null
  model_version_id: string | null
  model_name: string | null
  version_no: number | null
  value: number
  interval: [number, number] | null
  sample_count: number | null
  underpowered: boolean
  minimum_detectable_difference: number | null
  is_mock: boolean
  delta?: number | null
  improved?: boolean | null
  /** Fark ölçüm belirsizliğinin altındaysa grafikteki hareket gerçek değildir. */
  noise?: boolean | null
}

export interface SuiteTrend {
  suite_id: string
  suite_name: string
  task_type: string
  metric: string
  lower_is_better: boolean
  points: TrendPoint[]
  best: number | null
  latest: number | null
  /** Eğriye alınmayan mock değerlendirme sayısı. Sessizce düşmezler. */
  excluded_mock: number
}

export interface DiffExample {
  id: string
  text: string
  y_true: string
  base_pred: string
  candidate_pred: string
  base_score: number
  candidate_score: number
  delta: number
}

export interface PredictionDiff {
  base_run_id: string
  candidate_run_id: string
  suite_id: string
  suite_name: string
  task_type: string
  matched_by: 'id' | 'index'
  lower_is_better: boolean
  min_delta: number | null
  counts: {
    base_total: number
    candidate_total: number
    compared: number
    unmatched: number
    regressed: number
    improved: number
    unchanged: number
    both_correct: number | null
    both_wrong: number | null
  }
  /** Kötüleşen + düzelen. Ortalama aynı kalsa da model değişmiş olabilir. */
  churn: number
  regressed: DiffExample[]
  improved: DiffExample[]
}

// --- Koşu raporu ------------------------------------------------------------

export interface RunReport {
  run_id: Uuid
  generated_at: string
  markdown: string
}

// --- Yap/satın al -----------------------------------------------------------

export interface MakeOrBuyComparison {
  key: string
  name: string
  kind: 'per_hour' | 'per_token'
  price: number
  as_of: string
  note: string
  cloud_cost_per_hour: number
  cloud_hours_per_month: number
  cloud_cost_per_month: number
  delta_per_month: number
  own_is_cheaper: boolean
  breakeven_hours_per_month: number | null
  breakeven_tokens_per_month: number | null
  breakeven_reachable: boolean | null
}

export interface MakeOrBuyResult {
  currency: string
  assumptions: {
    cloud_relative_speed: number
    cloud_speed_is_measured: boolean
    bias: string
    practical_duty_cycle: number
  }
  measured: { tokens_per_second: number; tokens_per_hour: number; power_watts: number }
  demand: {
    tokens_per_month: number
    hours_per_month: number | null
    exceeds_capacity: boolean
    practical_capacity_tokens_per_month: number
  }
  own: {
    monthly_amortization: number
    electricity_per_month: number
    marginal_cost_per_hour: number
    total_per_month: number
    cost_per_million_tokens: number | null
  }
  cloud: MakeOrBuyComparison[]
  throughput_source: {
    measured: boolean
    run_count: number
    tokens_per_second: number | null
    overridden: boolean
    /** user: elle girilen guc; profile_tdp: profildeki uretici TDP'si. */
    power_source: 'user' | 'profile_tdp' | string
    power_watts?: number
    power_profile?: string
    base_model_id?: string | null
    gpu_model?: string | null
  }
}

/**
 * Kosu karsilastirmasinda bir metrigin referansa gore hukmu.
 * Kazanan YALNIZCA `distinguishable` iken soylenir.
 */
export type CompareVerdict =
  'baseline' | 'distinguishable' | 'indistinguishable' | 'not_comparable' | 'no_interval'

export interface RunComparison {
  baseline_job_id: Uuid | null
  suite_version: string | null
  same_data: boolean
  same_split: boolean
  runs: Array<{
    job_id: Uuid
    name: string
    run_id: Uuid | null
    content_hash: string | null
    split_hash: string | null
    is_mock: boolean
    evaluation: {
      eval_run_id: Uuid
      suite_name: string
      suite_version: string | null
      finished_at: string | null
    } | null
  }>
  metrics: Array<{
    metric: string
    lower_is_better: boolean
    cells: Array<{
      job_id: Uuid
      value: number | null
      ci: number[] | null
      sample_count: number | null
      verdict: CompareVerdict
      candidate_better?: boolean | null
      difference?: number | null
      reason?: string | null
    }>
  }>
  summary: Partial<Record<CompareVerdict, number>>
}

/** Kullaniciya ozel, adlandirilmis filtre. */
export interface SavedView {
  id: Uuid
  page: string
  name: string
  params_json: Record<string, unknown>
  created_at: string
}

/* ------------------------------ Kurumsal katman ------------------------------ */

export interface ApiTokenScope {
  key: string
  description: string
}

export interface ApiTokenInfo {
  id: Uuid
  name: string
  prefix: string
  scopes: string[]
  created_at: string | null
  expires_at: string
  last_used_at: string | null
  revoked_at: string | null
  active: boolean
  owner?: string
}

/** Olusturma yaniti: `token` YALNIZCA burada, bir kez gelir. */
export interface ApiTokenCreated extends ApiTokenInfo {
  token: string
}

export type ApprovalAction = 'model_version.promote' | 'model_version.publish'
export type ApprovalStatus = 'pending' | 'executed' | 'rejected' | 'cancelled' | 'failed'

export interface ApprovalRequest {
  id: Uuid
  project_id: Uuid
  action: ApprovalAction
  object_type: string
  object_id: Uuid
  payload: { override_reason?: string | null; config?: Record<string, unknown> }
  status: ApprovalStatus
  requested_by: string | null
  requested_by_id: Uuid | null
  decided_by: string | null
  decided_at: string | null
  decision_note: string | null
  result: Record<string, unknown>
  created_at: string | null
}

export interface ProjectQuota {
  period_start: string
  gpu_hours: number
  running_runs_counted: number
  storage_bytes: number
  storage_gb: number
  limits: { gpu_hours_month: number | null; storage_gb: number | null }
  exceeded: string[]
}

export interface ProjectMember {
  user_id: Uuid
  email: string
  display_name: string | null
  /** Hesabin kuresel rolleri. */
  roles: RoleName[]
  /** Bu projedeki rolu (sahip, bakimci, katkici, onaylayici, izleyici ya da ozel). */
  project_role?: string
  auth_provider: string
  added_at: string
}

export interface WebhookDeliveryInfo {
  id: Uuid
  event: string
  status: 'pending' | 'delivered' | 'retrying' | 'failed' | 'skipped'
  attempts: number
  response_status: number | null
  error: string | null
  created_at: string | null
  delivered_at: string | null
}

export interface WebhookInfo {
  id: Uuid
  project_id: Uuid | null
  name: string
  url_hint: string
  events: string[]
  is_active: boolean
  created_at: string | null
  last_delivery: WebhookDeliveryInfo | null
}

// --- Gelistirme amacli cikarim: oturumlar ve kapasite olcumleri ----------------

export type InferenceEngine = 'vllm' | 'tensorrt-llm' | 'transformers' | 'pooling' | 'llama.cpp'

/** Oturum acarken motor secimi (sunucu `EngineChoice`). */
export type InferenceEngineChoice = 'auto' | 'vllm' | 'tensorrt-llm' | 'llama.cpp'

export type InferenceStatus = 'queued' | 'starting' | 'ready' | 'stopping' | 'stopped' | 'failed'

/** Motor ayarlari (sunucuda beyaz listeli; serbest bayrak yok). */
export interface InferenceSessionConfig {
  max_model_len: number
  gpu_memory_utilization: number
  max_num_seqs: number
  max_num_batched_tokens: number | null
  dtype: 'auto' | 'bfloat16' | 'float16'
  kv_cache_dtype: 'auto' | 'fp8'
  enable_prefix_caching: boolean
  enable_chunked_prefill: boolean
  async_scheduling: boolean
  enforce_eager: boolean
  language_model_only: boolean
  trust_remote_code: boolean
  attention_backend: 'flashinfer' | 'flash_attn' | 'triton_attn' | null
  moe_backend: 'marlin' | 'triton' | 'cutlass' | 'flashinfer' | null
  speculative_mtp_tokens: number | null
  load_format: 'auto' | 'safetensors' | 'fastsafetensors'
  reasoning_parser: 'qwen3' | 'deepseek_r1' | null
  tool_call_parser: 'qwen3_xml' | 'hermes' | 'llama3_json' | 'mistral' | null
  enable_auto_tool_choice: boolean
}

export interface InferencePreset {
  key: string
  engine: InferenceEngine
  base_model_hf_id: string | null
  config: InferenceSessionConfig
  source: string | null
}

export interface InferenceOptions {
  supported: boolean
  engine: InferenceEngine | null
  reason: string | null
  unified_memory: boolean
  memory_fraction_cap: number
  resident_fraction: number
  default_ttl_minutes: number
  max_ttl_minutes: number
  presets: InferencePreset[]
  /** Metin ureten oturumun acilabilecegi motorlar (eski sunucuda yok). */
  engines?: InferenceEngine[]
  servable_tasks: string[]
  min_job_fraction: number
  /** Coklu yuvada: kosan islerin ayirdigi bellek, havuzun orani (tek yuvada null). */
  jobs_reserved_fraction?: number | null
  /** Coklu yuvada: islere ayrilabilir butce, havuzun orani (tek yuvada null). */
  memory_budget_fraction?: number | null
  /**
   * Birden fazla GPU'lu makinede kartlar; tek kartta boş (seçici görünmez).
   * Üst alanlar Otomatik seçimin kartına aittir.
   */
  devices?: InferenceDeviceOption[]
}

export interface InferenceDeviceOption {
  index: number
  name: string
  memory_total_mb: number | null
  resident_fraction: number
  jobs_reserved_fraction?: number | null
  memory_budget_fraction?: number | null
}

/** Motorun nasil secildigi (`source_json.engine_decision`). */
export interface InferenceEngineDecision {
  requested: InferenceEngineChoice
  engine: InferenceEngine
  reason:
    'requested' | 'only_engine' | 'adapter_weights' | 'vllm_settings' | 'measured' | 'not_measured'
  /** Motor basina olculen verim (ayni model, ayni agirlik). */
  measured: Partial<Record<InferenceEngine, { concurrency: number; tok_s: number }>>
  compared_at: number | null
  kv_cache_max_tokens?: number
}

export interface InferenceSource {
  kind: 'base_model' | 'model_version'
  label: string
  base_model_ref?: string | null
  checkpoint_prefix?: string | null
  checkpoint_run_id?: string | null
  inference_only?: boolean
  param_count?: number | null
  /** Gomme ya da yeniden siralama oturumu (`engine: 'pooling'`). */
  pooling_mode?: 'embed' | 'rerank' | null
  hf_id?: string | null
  /** Sunulan agirlik: birlestirilmis disa aktarim, taban + LoRA ya da tam checkpoint. */
  weights?: 'merged' | 'lora' | 'full' | null
  weights_requested?: InferenceWeights
  merged_export_id?: Uuid | null
  merged_target?: string | null
  merged_prefix?: string | null
  engine_decision?: InferenceEngineDecision | null
}

/** Oturum acarken agirlik secimi (sunucu `SessionWeights`). */
export type InferenceWeights = 'auto' | 'adapter' | 'merged'

export interface InferenceSession {
  id: Uuid
  project_id: Uuid
  name: string
  base_model_id: Uuid | null
  model_version_id: Uuid | null
  source_json: InferenceSource
  engine: InferenceEngine
  provider_kind: string
  config_json: InferenceSessionConfig
  served_model_name: string
  status: InferenceStatus
  ttl_minutes: number
  expires_at: string | null
  started_at: string | null
  ready_at: string | null
  stopped_at: string | null
  stop_requested_at: string | null
  memory_fraction: number
  /** İstenen kart (null = Otomatik) ve oturumun yerleştiği kart. */
  requested_device_index?: number | null
  device_index?: number | null
  load_seconds: number | null
  error_code: string | null
  error_message: string | null
  failure?: JobFailure | null
  created_at: string
  /** Kuyruktaki oturumun yeri; yalnizca `queued` iken ve okunabildiyse. */
  queue?: InferenceQueueStanding | null
  /** OpenAI uyumlu istemcilerin `base_url`'i (API kokune gore). */
  base_path: string
}

/** Belgelerle sohbet: indekste canli arama (backend/app/services/rag_search.py). */
export interface RagSearchHit {
  ordinal: number
  score: number
  text: string
  context: string | null
  source_row: number | null
}

export interface RagSearchResult {
  hits: RagSearchHit[]
  /** Uctan uca degerlendirmedeki istem: varsayilan sistem istemi + baglamli soru. */
  prompt: { system: string; user: string }
  retrieval_mode: string
  reranked: boolean
  embedding_session_id: Uuid | null
  rerank_session_id: Uuid | null
  index_id: Uuid
  corpus_id: Uuid
  latency_ms: number
}

/** Talimat izleme sinamasi (backend/app/services/instruction_probes.py). */
export interface ProbeResult {
  key: string
  category: 'language' | 'format' | 'length'
  placement: 'system' | 'user'
  instruction: string
  question: string
  answer?: string
  passed?: boolean
  reason?: string
  error?: string | null
  latency_ms?: number | null
}

export interface ProbeTally {
  passed: number
  total: number
}

export interface ProbeRun {
  id: Uuid
  project_id: Uuid
  session_id: Uuid | null
  session_snapshot_json: { source?: InferenceSource; served_model_name?: string; engine?: string }
  probe_set_version: string
  status: 'queued' | 'running' | 'completed' | 'failed'
  results_json: ProbeResult[]
  summary_json: Partial<
    ProbeTally & {
      rate: number | null
      failed_requests: number
      by_category: Record<string, ProbeTally>
      by_placement: Record<string, ProbeTally>
      probe_set_version: string
    }
  >
  error_message: string | null
  failure?: JobFailure | null
  started_at: string | null
  finished_at: string | null
  created_at: string
  /** Setteki sinama sayisi (ilerleme icin). */
  probe_count: number
}

export interface InferenceQueueStanding {
  /** 1: siradaki; 0: baslatma isi calisiyor. */
  position: number
  ahead: number
  /** Kuyrugun basinda calisan is(ler): egitim, oturum baslatma... */
  running: Array<{ kind: string; label: string | null }>
}

export interface InferenceCapacity {
  engine: InferenceEngine | null
  unified_memory: boolean
  counts: Record<string, number>
  sessions: Array<{
    id: Uuid
    name: string
    status: InferenceStatus
    engine: InferenceEngine
    estimate_mb: number | null
    memory_fraction: number
  }>
  estimated_mb: number
  reserved_fraction: number
  fraction_cap: number
  /** Yalnizca transformers motorunda ve olcum taze ise. */
  host: {
    hostname: string
    total_mb: number
    available_mb: number
    swap_used_mb: number | null
    reserve_mb: number
    measured_at: string
  } | null
}

export interface InferenceSessionLogs {
  session_id: Uuid
  status: InferenceStatus
  log_tail: string
}

export interface BenchmarkPercentiles {
  p50: number | null
  p95: number | null
  mean?: number | null
}

export interface BenchmarkLevel {
  concurrency: number
  requests: number
  succeeded: number
  failed: number
  errors: string[]
  wall_seconds: number
  ttft_ms: BenchmarkPercentiles
  latency_ms: BenchmarkPercentiles
  decode_tok_s_per_stream: number | null
  output_tok_s_total: number | null
  prompt_tokens_mean: number | null
  completion_tokens_mean: number | null
  speedup_vs_1: number | null
}

export interface InferenceBenchmarkConfig {
  concurrency_levels: number[]
  requests_per_level: number
  input_tokens: number
  output_tokens: number
  shared_prefix: boolean
}

export interface InferenceBenchmark {
  id: Uuid
  project_id: Uuid
  session_id: Uuid | null
  session_snapshot_json: Record<string, unknown>
  config_json: InferenceBenchmarkConfig
  status: 'queued' | 'running' | 'completed' | 'failed'
  results_json: { levels?: BenchmarkLevel[] }
  error_message: string | null
  failure?: JobFailure | null
  started_at: string | null
  finished_at: string | null
  created_at: string
}
