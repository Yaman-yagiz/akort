import type { UserPermissions } from '@/lib/permissions'
import type { PrimaryMetric } from './metrics'

/** Backend API types (aligned with OpenAPI). */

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

/** Global role: built-in (admin, security_auditor, operator, researcher, viewer) or custom. */
export type RoleName = 'admin' | 'security_auditor' | 'operator' | 'researcher' | 'viewer' | string

export interface User {
  id: Uuid
  email: string
  display_name: string
  is_active: boolean
  last_login_at: string | null
  roles: RoleName[]
  /** `local` (password) or `oidc` (SSO; the identity provider handles MFA). */
  auth_provider?: 'local' | 'oidc' | string
  mfa_enabled?: boolean
  /** Only `/v1/auth/me`: effective permissions (RBAC). */
  permissions?: UserPermissions
  /** Only `/v1/auth/me`: project id -> project role. */
  project_roles?: Record<string, string>
}

/** Role record (`/v1/roles`). Permissions of built-in roles are fixed on the server. */
export interface RoleRecord {
  id: Uuid | null
  name: string
  scope: 'global' | 'project'
  title: string
  description: string | null
  permissions: string[]
  is_builtin: boolean
  read_only: boolean
  /** Number of users for a global role, of memberships for a project role. */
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
 * Password correct, session not opened yet. `verify`: the authenticator code is
 * requested; `setup`: MFA is mandatory for the role and is set up first.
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
  /** Approval by someone other than the requester for promotion and publishing. */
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
  /** The GPU the verification belongs to; may differ from the machine in use. */
  verified_gpu_model?: string | null
  notes: string | null
  /** Source: hf (Hub) | local | ollama | upload (local models). */
  source?: BaseModelSource
  /** Weight format: hf (safetensors) | gguf (llama.cpp session only). */
  weights_format?: 'hf' | 'gguf'
  weights_bytes?: number | null
  weights_quantization?: string | null
}

export type BaseModelSource = 'hf' | 'local' | 'ollama' | 'upload'

/** A local model candidate on the server (GET /v1/base-models/local). */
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

/** Preview of what will be written to the catalogue (POST /v1/base-models/local/inspect). */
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
  /** Whether it can start from the weights of a previous model version. */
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
 * Job failure summary (server `failure_text`): the code of the summary sentence
 * and the raw output SEPARATELY. `error_message` is unchanged; the UI builds the
 * summary in its own language from `jobFailure.<code>` and shows the output,
 * untranslated, in a separate block.
 */
export interface JobFailure {
  code: string
  /** ASCII Turkish form of the summary; shown if the translation cannot be built. */
  message: string
  detail: Record<string, unknown>
  /** Stack trace, the error reported by the script, the tail of the container output. */
  output: string | null
}

/** Coded sentence of a server text (`{code, params}`). */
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
  /** The training backend the job ran on; null for a template that offers no choice. */
  training_backend?: 'hf' | 'unsloth' | null
  /** The card requested on a machine with several GPUs; null = Automatic. */
  requested_device_index?: number | null
  is_mock: boolean
  tags: string[]
  retry_of_job_id: Uuid | null
  created_at: string
  /** Primary metric of the last run (decided on the server). */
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
  /** The card the run ran on (NVML index); null = unknown. */
  device_index?: number | null
  /** Host memory peak of the job container (cgroup anon + shmem); null = not measured. */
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
   * The last post-verdict step (model version, retention, repro) has finished.
   * null = still running or never ran; field missing = old server.
   */
  post_processed_at?: string | null
  created_at: string
  resource_usage?: ResourceUsage
}

/** Resources consumed by a run. A field that cannot be measured stays `null`, not made up. */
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
  /** What the peak memory measures (services/resources.peak_memory_label). */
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
    /** The suggestion's full config patch (as batch shrinks, accumulation grows). */
    fix?: Record<string, unknown> | null
  }>
  calibrated_from?: Record<string, unknown> | null
  /** Unsloth only: layer boundaries are moved to host RAM (MB). */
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
  /** Deleted in the last window; the object store releases this space with a few minutes' delay. */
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
  /** `detail` carries the warning's numbers (e.g. token count of the rejected answer). */
  warnings: Array<{ code: string; message: string; detail?: Record<string, unknown> }>
  tokens: TokenView[]
}

/** Training does not start with unlearnable rows above this ratio (the script stops too). */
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
    /** Rows whose answer is fully truncated at max_seq_length (unlearnable). */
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

/** Run timeline event (`GET /runs/{id}/events`). */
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
  /** Primary metric (decided on the server; the UI does not guess). */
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
  /** Coded sentences of `reason` (`promoteGate.<code>`); absent on an old server. */
  reason_parts?: CodedPart[]
  gold_suite_id: Uuid | null
  candidate_metrics: Record<string, unknown>
  incumbent_metrics: Record<string, unknown>
  comparison: Record<string, unknown>
  requires_override: boolean
  /** State of the compliance dossier. A missing item blocks promotion. */
  dossier?: { complete: boolean; missing_items: string[]; gaps: string[] }
}

/** A single question in a declaration form (datasheet or model declaration). */
export interface QuestionnaireEntry {
  key: string
  section: string
  /** Stable key of the section; the UI builds the title from it. */
  section_key?: string
  question: string
  required: boolean
  annex_xi: string | null
  answer: string | null
  /** In synthetic data, questions such as "consent" have no correct answer. */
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
  /** The half the platform MEASURES. Not mixed up with the declaration. */
  measured: Record<string, unknown>
  labeling: Record<string, unknown>
}

/**
 * Compliance dossier state. Five values, kept apart:
 * measured / declared / grounded / missing / out of scope.
 */
export type DossierStatus = 'measured' | 'declared' | 'derived' | 'missing' | 'out_of_scope'

export interface DossierItem {
  id: string
  section: string
  title: string
  requirement: string
  status: DossierStatus
  summary: string
  /** Coded sentences of the summary (`dossierSummary.<code>`); empty: a person's declaration. */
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

/** GGUF quality measurement: each type against the BF16/F16 reference (llama-perplexity). */
export interface GgufQualityRow {
  size_bytes: number
  ppl?: number
  ppl_base?: number
  ppl_ratio?: number
  /** PPL against the reference pass (not the stored, floored reference). */
  ppl_ratio_reference?: number
  kld_mean?: number
  kld_median?: number
  kld_p99?: number
  kld_p999?: number
  kld_max?: number
  same_top_p?: number
  rms_dp?: number
}

/** Source and summary of the calibration / evaluation text. */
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
  /** Does the saved reference reproduce the reference pass's perplexity on this text? */
  reference_check?: { ppl: number; stored_ppl: number; gap: number; consistent: boolean }
  /** Other GGUF files measured against the same reference on the same text, by `repo/file`. */
  comparisons?: Record<string, GgufComparison>
}

/** Another release's GGUF file compared with this series (never published). */
export interface GgufComparison extends Partial<GgufQualityRow> {
  repo_id: string
  file: string
  revision?: string
  /** Why it could not be measured (another model or tokenizer, download error). */
  error?: string
}

export interface ExportJob {
  id: Uuid
  project_id: Uuid
  /** Source: a trained version OR a catalog base model (no training). */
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
  /** List response: "model name vN" instead of a hash (absent on an old server). */
  model_name?: string | null
  version_no?: number | null
  base_model_ref?: string | null
  artifact_count?: number
  total_size_bytes?: number
  directory_artifacts?: number
  /** Main file downloadable straight from the list; absent for directory outputs. */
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
  /** Number of evaluations run with this set (mentioned in the delete confirmation). */
  run_count?: number
}

export interface EvaluationRun {
  id: Uuid
  suite_id: Uuid
  project_id: Uuid
  model_version_id: Uuid | null
  checkpoint_id: Uuid | null
  /** If the target is an inference session (predictions from the session's endpoint). */
  inference_session_id?: Uuid | null
  /** Id of the measured target at creation time (set for a session target). */
  target_json?: Record<string, unknown>
  status: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled'
  baseline_kind: string | null
  is_mock: boolean
  started_at: string | null
  finished_at: string | null
  /** Cancellation requested on a running run; the executor is stopping the container. */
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
    /** The previous version was measured at a different precision; not compared. */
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

/** Precision of the measurement (`services/evaluation.resolve_precision`). */
export interface EvaluationPrecision {
  quantization: string | null
  reason: 'explicit' | 'served' | 'too_large' | 'no_bitsandbytes' | 'not_applicable' | 'session'
  trained_quantization?: string | null
  required_mb?: number | null
  capacity_mb?: number | null
}

export interface EvaluationResults {
  /** Precision the base was loaded in for an LLM evaluation, and why. */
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
    /** Stable code of the note (`displayPolicy.<code>`); absent in old results. */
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
 * A run's ENVIRONMENT fingerprint and reproducibility verdict
 * (`services/repro`).
 */
export interface RunEnvironment {
  image: {
    ref: string | null
    resolved: boolean
    image_id?: string | null
    repo_digest?: string | null
    /** The commit the image was built from (OCI `org.opencontainers.image.revision`). */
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
    /** The ONE answer for the reader: the measurement, if there is one. */
    effective: string | null
  }
  model_ref: string | null
  reproducibility: {
    /** `reproducible` | `best_effort` | `not_reproducible` */
    verdict: string
    /** Facts that make the verdict `not_reproducible`. */
    blockers: string[]
    /** Facts that lower the verdict to `best_effort`. */
    caveats: string[]
  }
}

/** Preflight estimate and MEASURED peak VRAM in the same report (`services/vram`). */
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
  /** If a configuration shown green ran in the yellow zone, the assurance given was wrong. */
  zone_shifted?: boolean
  note?: string
  /** Unsloth host RAM estimate vs the job's measured cgroup peak; null if both are missing. */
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
    /** `git`: read from the repository (host worker); `image`: written into the image at build. */
    source?: 'git' | 'image'
  } | null
  library_versions: Record<string, unknown>
  dataset: Record<string, unknown>
  vram_calibration: VramCalibration
}

/** Uncertainty block (`services/uncertainty.summarize`). */
export interface ConfidenceBlock {
  level: number
  method: string
  /**
   * Method PER METRIC. The `method` field describes the block as a whole
   * ("wilson+bootstrap") but does not say which number was produced with which;
   * this field says that.
   */
  methods?: Record<string, string>
  sample_count: number
  intervals: Record<string, number[]>
  underpowered: boolean
  minimum_detectable_difference: number | null
}

/**
 * The EVIDENCE ROW of a single metric (`services/evidence`).
 *
 * Everything that should stand next to the number. If a field is empty,
 * `missing` names it and the UI shows "missing evidence": hiding a gap is the
 * same as presenting an unmeasured number as measured.
 */
export interface EvidenceLine {
  key: string
  value: number
  /** How many units it was measured on. For a judge score, the scorable samples, NOT the total. */
  sample_count: number | null
  /** What `n` counts: sample / utterance / query. */
  unit: string | null
  /** The metric's OWN denominator. For WER n is utterances, the denominator is reference words. */
  denominator: string | null
  /** Stable code of `denominator` (`evidenceSpec.<code>`); absent in old blocks. */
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
    /** ALL rows of the dataset version. */
    row_count: number | null
    /** The measured split (`test`...), its row count and the number of samples measured. */
    split?: string | null
    split_row_count?: number | null
    evaluated_count?: number | null
  }
  lines: Record<string, EvidenceLine>
  complete: boolean
  incomplete_keys: string[]
}

/**
 * LLM-as-judge summary.
 *
 * Next to the scores the judge's OWN validity is carried too: having produced
 * a number does not mean that number measures anything.
 */
export interface JudgeSummary {
  mean: number
  scored_count: number
  unscored_count: number
  std_dev: number
  distinct_scores: number
  per_criterion: Record<string, number>
  confidence?: ConfidenceBlock
  /** How many answers could not be parsed. A high ratio shows the judge is unfit for this job. */
  parse_failure_rate: number | null
  /** Criteria that gave every sample the same score: they measure nothing. */
  degenerate_criteria: string[]
  /** The judge gave ALL samples the same score. */
  degenerate: boolean
  /**
   * Means `validity.verdict === "trusted"`; derived from ONE source.
   * Computed with a separate condition, the verdict and the flag would drift apart.
   */
  trustworthy: boolean
  /**
   * Three-valued validity verdict. A boolean was not enough: "not measured"
   * and "passed" are not the same, and a single flag cannot tell them apart.
   *
   * A study of 21 judges (arXiv 2606.19544) found serious position bias in two
   * production judges with test-retest reliability >0.95. It is possible to
   * pass every test and still be biased.
   */
  validity?: JudgeValidity
  /** Position swap measurement. If absent, the swap was not run. */
  position?: JudgePosition
  /** Agreement with the human reference set. If absent, it was not measured. */
  human_agreement?: JudgeHumanAgreement
  warnings?: string[]
  warning?: string
  // --- Identity: read back from the container's `judge.json` file ---
  /** Which model scored. */
  model_ref?: string
  /** model + rubric + scale + prompt. If it changes, scores are NOT COMPARABLE. */
  fingerprint?: string
  /** Engine and session if the judge ran in an inference session; else loaded in the container. */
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
  /** Average score given to the reference answers (calibration probe). */
  reference_mean?: number | null
}

/** Result of a single validity check. */
export interface JudgeCheck {
  name: string
  /** `passed` | `failed` | `not_measured` */
  status: string
  /** A verdict without a rationale is no verdict. ASCII Turkish; the UI builds it from `code`. */
  detail: string
  /** Stable code (`judgeCheck.<code>`); absent in old runs. */
  code?: string
  params?: Record<string, unknown>
  /** For a check with several rationales, the code of each rationale, in order. */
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
 * Position swap: the same pair is compared in BOTH ORDERS.
 *
 * A judge that looks at content picks the same answer in both orders; one that
 * looks at position picks the same POSITION in both and the two answers
 * contradict each other.
 */
export interface JudgePosition {
  measured: boolean
  reason?: string
  /** Stable code of `reason` (`judgeCheck.<code>`). */
  reason_code?: string
  pair_count?: number
  unreadable_count?: number
  /** The neutral value is 0.50. The deviation is position bias directly. */
  first_position_rate?: number
  position_bias?: number
  conflict_rate?: number
  consistent_count?: number
  /** Win rate of the gold answer on samples where both orders gave the same decision. */
  reference_win_rate?: number | null
  bias_threshold?: number
  conflict_threshold?: number
  position_biased?: boolean
  inconsistent?: boolean
  underpowered?: boolean
  criterion?: string | null
  skipped_identical?: number
  warnings?: string[]
  /** In the same order as `warnings`, machine-readable code + numbers. */
  warning_items?: Array<{ code: string; params?: Record<string, unknown> }>
}

/**
 * Agreement with the human reference.
 *
 * Raw agreement ignores that the two sides may also give the same score by
 * chance. Kappa subtracts the chance share; the difference between the two
 * (`inflation`) measures how much exact agreement is inflated.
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

/** A single trial of a sweep. Every trial is an ORDINARY training job. */
export interface SweepTrial {
  job_id: Uuid
  name: string
  status: JobStatus
  config: Record<string, unknown>
  /** A trial without a metric is NOT DROPPED FROM THE LIST; it gets no `rank`. */
  metric_value: number | null
  duration_seconds: number | null
  error_code: string | null
  rank: number | null
  /** Source job of a trial retried after shrinking following an OOM. */
  retry_of_job_id?: Uuid | null
}

export interface SweepSummary {
  metric_key: string
  /** The metric's direction comes from the backend. */
  lower_is_better?: boolean
  trial_count: number
  scored_count: number
  statuses: Record<string, number>
  best: SweepTrial | null
  trials: SweepTrial[]
  /** Gap between the winner and the runner-up. */
  margin?: number
  /** Spread between the best and the worst. */
  range?: number
  /** If the gap is below 10% of the spread, the ranking may be noise. */
  margin_is_narrow?: boolean
  /** How many candidates are actually indistinguishable within a narrow gap. */
  indistinguishable_count?: number
  margin_note?: string
  /**
   * HOW MUCH the search cost. Without these numbers, the sentence "this is the
   * best configuration" hides how much of the search actually happened.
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
  /** Evaluation metrics the completed trials actually produced. */
  reported_metrics?: string[]
  /** Ones selectable as the ranking metric (from the template and the trials). */
  metric_options?: string[]
  /** Trials completed but none produced the ranking metric. */
  metric_missing?: boolean
  /** Everything needed to reproduce the same sweep. */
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
  /** Combinations the preflight rejected are NOT dropped SILENTLY. */
  rejected_json: Array<{
    /** Field values tried - NOT the WHOLE resolved configuration. */
    overrides?: Record<string, unknown>
    code?: string | null
    reason?: string
    /** Issues that dropped the trial on a preflight rejection (code + numbers). */
    issues?: PreflightIssue[]
    /** Numbers in the code's text (e.g. template name). */
    detail?: Record<string, unknown>
  }>
  status: string
  created_at: string
}

export interface SweepDetail extends Sweep {
  summary: SweepSummary
}

/** Result of deleting a sweep: trials that ran stay in Trainings. */
export interface SweepDeleteResult {
  deleted_trials: number
  kept_trials: number
  deleted_models: number
}

/** `POST /training/sweeps/plan`: the preflight result of one trial (nothing is stored). */
export interface SweepTrialPlan {
  overrides: Record<string, unknown>
  can_queue: boolean
  issues: PreflightIssue[]
  vram_mb: number | null
  vram_capacity_mb: number | null
  /** Only from measured history; null if unmeasured (not made up). */
  duration_seconds: number | null
}

export interface SweepPlan {
  requested: number
  viable: number
  trials: SweepTrialPlan[]
  /** An issue common to every trial: it belongs to the sweep itself and is shown once. */
  common_issues: PreflightIssue[]
  metric_key: string
  lower_is_better: boolean
  metric_options: string[]
  requires_tokenization_preview: boolean
  estimated_seconds: number | null
  estimated_trials: number
}

/** A chainable model version (`/training/init-from-candidates`). */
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
    /** In judge reference sets: the scale the human scores on. */
    scale?: number[]
    criterion?: string
  }
  /**
   * Guideline shown to the labeller. An unwritten guideline is a DIFFERENT
   * guideline in each labeller's head; this is the most common source of
   * inconsistency between labels.
   */
  guideline_md?: string | null
  /** Source evaluation for sets produced for judge validity. */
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
     * Accuracy on gold samples. Low accuracy can mean two things:
     * if labellers err on different samples the problem is attention,
     * if everyone errs on the SAME sample the problem is the guideline. That
     * is why the mistakes are returned one by one.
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
    /** Judge reference: expected answer and the answer to score (NO judge score). */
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
  /** Unified memory: VRAM is not a separate counter, it is system memory. */
  unified_memory?: boolean
  backend?: string | null
  /** Card inventory and the last heartbeat's measurement (absent on an old server). */
  devices?: GpuDevice[]
  status: string
  last_heartbeat_at: string | null
  heartbeat_stale: boolean
  telemetry: TelemetrySample | null
}

/** A GPU card on the node (`services/gpu_devices`); a field that cannot be measured is null. */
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

/** Data for the card picker (`GET /v1/infrastructure/devices`). */
export interface GpuDevicesPayload {
  node: string | null
  multi_gpu: boolean
  devices: GpuDevice[]
}

export interface TelemetrySample {
  ts: string
  /** The card the sample was read from; null = card 0 (old record). */
  device_index?: number | null
  vram_used_mb: number
  vram_total_mb: number
  /** null = the host cannot measure usage percent (macOS with unified memory). */
  utilization_percent: number | null
  temperature_c: number | null
  power_watts: number | null
  throttling: boolean
  host_ram_used_mb: number | null
  host_ram_total_mb: number | null
}

/** A job's reservation in the memory ledger (`services/admission`). */
export interface MemoryLedgerEntry {
  id: Uuid
  kind: 'training' | 'evaluation' | 'export' | 'rag'
  ref_id: Uuid | null
  /** Hidden for another project's training (`restricted: true`). */
  label: string | null
  memory_mb: number
  status: 'waiting' | 'held'
  priority: number
  /** The card it was placed on; null for a pending Automatic reservation. */
  device_index?: number | null
  /** Requested card; null = Automatic. */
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
  /** Per-card budget. With several cards the top fields are totals (absent on an old server). */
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
  /** All running trainings (more than one with multiple slots; absent on an old server). */
  active_jobs?: Array<{
    id: Uuid | null
    name: string | null
    stage: string
    status: string
    estimated_vram_mb: number | null
    /** The run's card (with several cards); null if not placed yet. */
    device_index?: number | null
    restricted?: boolean
  }>
  /** Memory ledger (only with multiple slots; null with a single slot). */
  memory_ledger?: MemoryLedger | null
  queue: Array<{
    id: Uuid
    /** The queue holds more than training; exports are listed here too. */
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
    /** Primary metric decided on the server; null if not measured. */
    primary_metric?: PrimaryMetric | null
    created_at: string
  }>
  queue_length: number
  total_gpu_seconds: number
  total_gpu_hours: number
  /** Best result per template (last 30 days, by primary metric). */
  best_metrics: Record<string, DashboardBestResult>
  /** Real counts for the roadmap (absent on an old server). */
  lifecycle?: DashboardLifecycle
  /** Actionable items (absent on an old server). */
  attention?: DashboardAttention
  disk: DiskStatus
  gpu: {
    /** Planning budget from .env (target machine), not the machine in use. */
    name: string
    vram_total_mb: number
    provider: string
    /** The node actually sending heartbeats in this install; otherwise null. */
    detected_name: string | null
    detected_vram_total_mb: number | null
    detected_hostname: string | null
    /** The capacity the preflight compares against (measured node or active profile). */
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

/** `/v1/dashboard/pulse`: menu badges and sidebar pulse (a single light request). */
export interface NavPulse {
  running_jobs: number
  queued_jobs: number
  pending_approvals: number
  queue_length: number
  disk: { used_percent: number; threshold_percent: number; over_threshold: boolean }
  /** `ts`: measurement time; an old measurement is not shown as "now" in the UI. */
  vram: { used_mb: number; total_mb: number; ts?: string; unified_memory?: boolean } | null
}

export interface RemoteInspectResult {
  source_type: string
  ref: string
  columns: string[]
  rows: Array<Record<string, unknown>>
  /** Hugging Face: selectable config/split pairs. */
  available: Array<{ config: string; split: string }>
  /** Kaggle: files in the archive. */
  available_files: string[]
  config: string | null
  split: string | null
  file: string | null
  suggested_mapping: Record<string, string>
  required_fields: string[]
  optional_fields: string[]
  /** Total rows in the selected source; null if unknown. */
  total_rows?: number | null
  /** Maximum rows that can be taken in one import. */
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
  /** If not empty, the VRAM calculator does not work for this model. */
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

// --- Hardware, quantization and capacity calculation ------------------------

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
  /** null for a discrete card profile in the catalogue: the card does not define the machine. */
  system_ram_mb: number | null
  cpu_cores: number | null
  unified_memory: boolean
  compute_capability: string | null
  memory_bandwidth_gbps: number | null
  /** The manufacturer's stated peak power; not a measurement. */
  tdp_watts: number | null
  vendor: string
  notes: string[]
  /** In the same order as `notes`, machine-readable code + numbers (`hardwareNote.<code>`). */
  note_items?: Array<{ code: string; message: string; detail?: Record<string, unknown> }>
  /** Whether this is the fallback used when hardware CANNOT BE MEASURED. NOT the target card. */
  is_fallback: boolean
  capabilities: BackendCapabilities
}

/** The profile jobs are planned with (`GET /v1/hardware/active`). */
export interface ActiveHardware {
  /** A measurement's source (`worker`, `host-agent`...), `configured` or `fallback`. */
  source: string
  profile: HardwareProfile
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
  /** The GPU the verification belongs to; may differ from the machine in use. */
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
    /** Host agent's CPU copy measurement (GB/s); null if not measured. */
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
  /** When the measurement was taken (the response may come from a cache). */
  measured_at?: string | null
}

/**
 * The measured GPU. The host agent (no `source`, NVML), or the GPU worker's NVML
 * measurement (`source: 'worker'`) when the API container cannot see a GPU.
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

// --- Credentials ------------------------------------------------------------

/**
 * The STATE of a secret. There is deliberately NO value field: the API never
 * returns a token's plain text under any condition (Section 0.2), only the
 * masked `hint`.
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
  /** Hugging Face tokens: permission read from the Hub; null if unknown. */
  token_scope?: 'read' | 'write' | null
}

/** Testing a stored token against the service (the token value is not included). */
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

// --- Run preview ------------------------------------------------------------

export interface RunPreviewEnvEntry {
  name: string
  value: string | null
  secret: boolean
  note?: string
  /** Stable code of the note; the UI text comes from `runPreviewText.<code>`. */
  note_code?: string
  configured?: boolean
}

export interface RunPreviewItem {
  code: string
  message: string
  detail?: Record<string, unknown>
}

export interface RunPreview {
  /** Content placed in the container as `/workspace/config.json`. */
  config_json: Record<string, unknown>
  container: {
    image: string
    entrypoint: string
    requires_gpu: boolean
    queue: string
    user: string
    network: string
    /** Coded network rule (`network` is the old form of the same text). */
    network_item?: RunPreviewItem
    mounts: Array<{ host: string; container: string; mode: string }>
    workdir: string
    exit_codes: Record<string, string>
  }
  environment: RunPreviewEnvEntry[]
  notes: string[]
  /** The same notes as `notes`, in the same order, coded. */
  note_items?: RunPreviewItem[]
}

// --- Publishing to the Hugging Face Hub -------------------------------------

export interface PublishBlocker {
  code: string
  message: string
  severity: 'error' | 'warning'
  detail: Record<string, unknown>
}

export interface PublishReadiness {
  can_publish: boolean
  blockers: PublishBlocker[]
  /** Which weights can be uploaded: the adapter always, the others depend on exports. */
  available_sources: string[]
}

// --- Retrieval evaluation (RAG) ---------------------------------------------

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
  /** Text sent to the embedding: context + body. */
  text: string
  /** The added upper context; null if none. */
  context?: string | null
  source_row: number | null
  token_estimate: number | null
}

export interface RagChunkPreview {
  /** Share of the context prefix in the chunk text (0-1). */
  context_ratio: number
  total_rows: number
  sampled_rows: number
  chunks_from_sample: number
  estimated_total_chunks: number
  /** If true, the total is an ESTIMATE extrapolated from a sample. */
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
  /** Device the embedding ran on (cuda | cpu); null = unknown. */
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

/** Dump of a query set built from a dataset (services/rag_query_sets.py). */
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
  /** Inference session that produced the answer in the end-to-end measurement. */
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
  /** Which corpus the breakdown reads the chunk text from. */
  corpus_id: Uuid | null
  per_query_json: Array<{
    query: string
    relevant: number[]
    retrieved: number[]
    scores: number[]
    hit: boolean
    /** End-to-end measurement: the session's answer and (if any) its score vs the reference. */
    answer?: string | null
    reference_answer?: string | null
    answer_rouge_l?: number
    /** Ignoring case and punctuation. */
    answer_rouge_l_normalized?: number
    /** Grounding in the source (services/rag_grounding.py); absent in old measurements. */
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

/** Answer metrics of the end-to-end measurement (`results_json.answers`). */
export interface RagAnswerMetrics {
  queries: number
  answered: number
  failed: number
  scored: number
  answer_rouge_l: number | null
  answer_exact_match: number | null
  /** Ignoring case and punctuation (absent in old measurements). */
  answer_rouge_l_normalized?: number | null
  answer_exact_match_normalized?: number | null
  latency_ms_p50: number | null
  latency_ms_p95: number | null
  completion_tokens_mean: number | null
  model: string
  /** 0: closed-book baseline (no context). */
  context_top_n: number
  closed_book?: boolean
  max_tokens: number
  /** Grounding: share of content words found in the chunks (average). */
  support_mean?: number | null
  answers_with_unsupported_numbers?: number
  unsupported_numbers_rate?: number | null
  /** Number of retrieved chunks the answer was compared against. */
  grounding_sources?: number
}

/** Grounding of a single answer in the source (POST /rag/grounding). */
export interface RagGrounding {
  support: number | null
  content_words: number
  unsupported_numbers: string[]
}

/** Retrieval metrics (`recall@10` ...) and the `answers` block for an end-to-end measurement. */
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

// --- Evaluation history: trend and per-sample difference --------------------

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
  /** If the gap is below the measurement uncertainty, the movement in the chart is not real. */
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
  /** Number of mock evaluations left out of the curve. They are not dropped silently. */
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
  /** Worsened + improved. The model may have changed even if the average stays the same. */
  churn: number
  regressed: DiffExample[]
  improved: DiffExample[]
}

// --- Run report -------------------------------------------------------------

export interface RunReport {
  run_id: Uuid
  generated_at: string
  markdown: string
}

// --- Build/buy --------------------------------------------------------------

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
    /** user: power entered by hand; profile_tdp: the manufacturer TDP from the profile. */
    power_source: 'user' | 'profile_tdp' | string
    power_watts?: number
    power_profile?: string
    base_model_id?: string | null
    gpu_model?: string | null
  }
}

/**
 * A metric's verdict against the reference in a run comparison.
 * A winner is named ONLY when `distinguishable`.
 */
export type CompareVerdict =
  'baseline' | 'distinguishable' | 'indistinguishable' | 'not_comparable' | 'no_interval'

/**
 * Which rule decided a comparison verdict (backend `paired.py`): the interval of
 * the per-sample difference, or, without per-sample scores, interval overlap.
 */
export type CompareMethod = 'paired_bootstrap' | 'interval_overlap'

/** Why no paired (per-sample) test was possible; the overlap rule decided instead. */
export type PairedUnavailableReason =
  | 'unsupported_metric'
  | 'no_sample_ids'
  | 'different_samples'
  | 'missing_values'
  | 'predictions_unavailable'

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
      method?: CompareMethod | null
      /** 95% interval of candidate − baseline over the same samples (paired). */
      difference_ci?: [number, number] | null
      pairs?: number | null
      paired_unavailable?: PairedUnavailableReason | null
    }>
  }>
  summary: Partial<Record<CompareVerdict, number>>
}

/** A named, user-specific filter. */
export interface SavedView {
  id: Uuid
  page: string
  name: string
  params_json: Record<string, unknown>
  created_at: string
}

/* ----------------------------- Enterprise layer ------------------------------ */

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

/** Create response: the `token` arrives ONLY here, once. */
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
  /** The account's global roles. */
  roles: RoleName[]
  /** Role in this project (owner, maintainer, contributor, approver, viewer or custom). */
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

// --- Development inference: sessions and capacity measurements -----------------

export type InferenceEngine = 'vllm' | 'tensorrt-llm' | 'transformers' | 'pooling' | 'llama.cpp'

/** Engine choice when opening a session (server `EngineChoice`). */
export type InferenceEngineChoice = 'auto' | 'vllm' | 'tensorrt-llm' | 'llama.cpp'

export type InferenceStatus = 'queued' | 'starting' | 'ready' | 'stopping' | 'stopped' | 'failed'

/** Engine settings (allow-listed on the server; no free-form flags). */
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
  /** Engines a text-generating session can be opened with (absent on an old server). */
  engines?: InferenceEngine[]
  servable_tasks: string[]
  min_job_fraction: number
  /** Multiple slots: memory reserved by running jobs, share of the pool (null with one slot). */
  jobs_reserved_fraction?: number | null
  /** Multiple slots: budget available to jobs, share of the pool (null with one slot). */
  memory_budget_fraction?: number | null
  /**
   * Cards on a machine with several GPUs; empty with one card (the picker is hidden).
   * The top fields belong to the card of the Automatic choice.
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

/** How the engine was chosen (`source_json.engine_decision`). */
export interface InferenceEngineDecision {
  requested: InferenceEngineChoice
  engine: InferenceEngine
  reason:
    'requested' | 'only_engine' | 'adapter_weights' | 'vllm_settings' | 'measured' | 'not_measured'
  /** Measured throughput per engine (same model, same weights). */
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
  /** Embedding or reranking session (`engine: 'pooling'`). */
  pooling_mode?: 'embed' | 'rerank' | null
  hf_id?: string | null
  /** Served weights: merged export, base + LoRA, or a full checkpoint. */
  weights?: 'merged' | 'lora' | 'full' | null
  weights_requested?: InferenceWeights
  merged_export_id?: Uuid | null
  merged_target?: string | null
  merged_prefix?: string | null
  engine_decision?: InferenceEngineDecision | null
}

/** Weight choice when opening a session (server `SessionWeights`). */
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
  /** Requested card (null = Automatic) and the card the session was placed on. */
  requested_device_index?: number | null
  device_index?: number | null
  load_seconds: number | null
  error_code: string | null
  error_message: string | null
  failure?: JobFailure | null
  created_at: string
  /** Position of a queued session; only while `queued` and if it could be read. */
  queue?: InferenceQueueStanding | null
  /** `base_url` for OpenAI-compatible clients (relative to the API root). */
  base_path: string
}

/** Chat with documents: live search in the index (backend/app/services/rag_search.py). */
export interface RagSearchHit {
  ordinal: number
  score: number
  text: string
  context: string | null
  source_row: number | null
}

export interface RagSearchResult {
  hits: RagSearchHit[]
  /** The prompt in the end-to-end evaluation: default system prompt + question with context. */
  prompt: { system: string; user: string }
  retrieval_mode: string
  reranked: boolean
  embedding_session_id: Uuid | null
  rerank_session_id: Uuid | null
  index_id: Uuid
  corpus_id: Uuid
  latency_ms: number
}

/** Instruction-following probe (backend/app/services/instruction_probes.py). */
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
  /** Number of probes in the set (for progress). */
  probe_count: number
}

export interface InferenceQueueStanding {
  /** 1: next in line; 0: the start job is running. */
  position: number
  ahead: number
  /** Job(s) running at the head of the queue: training, session start... */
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
  /** Only on the transformers engine and if the measurement is fresh. */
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
