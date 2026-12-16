import { useMutation, useQuery, useQueryClient, type UseQueryOptions } from '@tanstack/react-query'
import { useEffect, useRef } from 'react'
import { useInferenceChatStore } from '@/store/inferenceChat'
import { api } from '@/lib/api'
import type { DatasetFormatInfo, FormatDetection } from '@/lib/datasetFormats'
import type {
  GpuDevicesPayload,
  JobEventEntry,
  AuditFacets,
  HubImportPreview,
  LocalModelList,
  LocalModelPreview,
  RemoteInspectResult,
  AuditLogEntry,
  CredentialStatus,
  CredentialTestResult,
  CapacityRequest,
  CapacityResponse,
  CompatibilityMatrix,
  ExportQuantizationSpec,
  HardwareProfile,
  HostMetricsPayload,
  InferenceBenchmark,
  InferenceBenchmarkConfig,
  InferenceOptions,
  InferenceCapacity,
  ProbeRun,
  InferenceSession,
  MfaStatus,
  InferenceSessionLogs,
  TrainingQuantizationSpec,
  BaseModel,
  BaseModelDetail,
  Checkpoint,
  Dataset,
  DatasetVersion,
  DatasetVersionDetail,
  EvaluationRun,
  EvaluationRunDetail,
  EvaluationSuite,
  ExportJob,
  ExportJobDetail,
  FileNode,
  FineTunedModel,
  InfrastructureOverview,
  JobDetail,
  LabelProject,
  LabelProjectDetail,
  LabelTask,
  LogLine,
  MakeOrBuyResult,
  MetricSeries,
  ModelVersion,
  ModelVersionDetail,
  Page,
  PredictionDiff,
  PreflightResult,
  PublishReadiness,
  RagChunk,
  RagChunkPreview,
  InitFromCandidate,
  RagComparison,
  RagCorpus,
  RagEvaluation,
  RagEvaluationDetail,
  RagIndex,
  RagQuerySet,
  RagQuerySetBuild,
  RagGrounding,
  RagSearchResult,
  RunPreview,
  RunComparison,
  RunEvidence,
  SavedView,
  Datasheet,
  Dossier,
  Questionnaire,
  RunReport,
  SuiteTrend,
  Sweep,
  SweepDeleteResult,
  SweepDetail,
  SweepPlan,
  Project,
  ProjectDetail,
  PromoteGateResult,
  TelemetrySample,
  TokenizationPreview,
  TrainingJob,
  TrainingRun,
  TrainingTemplate,
  User,
  Uuid,
} from '@/lib/types'

export const queryKeys = {
  projects: (params?: unknown) => ['projects', params] as const,
  project: (id: Uuid) => ['project', id] as const,
  datasets: (params?: unknown) => ['datasets', params] as const,
  dataset: (id: Uuid) => ['dataset', id] as const,
  datasetVersions: (id: Uuid) => ['dataset', id, 'versions'] as const,
  datasetVersion: (id: Uuid) => ['dataset-version', id] as const,
  datasetCard: (id: Uuid) => ['dataset', id, 'card'] as const,
  templates: () => ['templates'] as const,
  baseModels: (params?: unknown) => ['base-models', params] as const,
  localModels: ['base-models', 'local'] as const,
  baseModel: (id: Uuid) => ['base-model', id] as const,
  jobs: (params?: unknown) => ['jobs', params] as const,
  job: (id: Uuid) => ['job', id] as const,
  runs: (params?: unknown) => ['runs', params] as const,
  run: (id: Uuid) => ['run', id] as const,
  runMetrics: (id: Uuid) => ['run', id, 'metrics'] as const,
  runLogs: (id: Uuid) => ['run', id, 'logs'] as const,
  runCheckpoints: (id: Uuid) => ['run', id, 'checkpoints'] as const,
  runSamples: (id: Uuid) => ['run', id, 'samples'] as const,
  runWarnings: (id: Uuid) => ['run', id, 'warnings'] as const,
  models: (params?: unknown) => ['models', params] as const,
  model: (id: Uuid) => ['model', id] as const,
  modelVersions: (id: Uuid) => ['model', id, 'versions'] as const,
  modelVersion: (id: Uuid) => ['model-version', id] as const,
  registry: (params?: unknown) => ['registry', params] as const,
  modelFiles: (id: Uuid) => ['model-version', id, 'files'] as const,
  modelCard: (id: Uuid) => ['model-version', id, 'card'] as const,
  promoteGate: (id: Uuid) => ['model-version', id, 'gate'] as const,
  dossier: (id: Uuid) => ['model-version', id, 'dossier'] as const,
  declarations: (id: Uuid) => ['model-version', id, 'declarations'] as const,
  datasheet: (id: Uuid) => ['dataset', id, 'datasheet'] as const,
  exports: (params?: unknown) => ['exports', params] as const,
  exportJob: (id: Uuid) => ['export', id] as const,
  exportTargets: () => ['export-targets'] as const,
  publishReadiness: (id: Uuid) => ['publish-readiness', id] as const,
  suites: (projectId: Uuid) => ['suites', projectId] as const,
  evaluationRuns: (params?: unknown) => ['evaluation-runs', params] as const,
  evaluationRun: (id: Uuid) => ['evaluation-run', id] as const,
  labelProjects: (projectId: Uuid) => ['label-projects', projectId] as const,
  labelProject: (id: Uuid) => ['label-project', id] as const,
  nextTask: (id: Uuid, after?: number) => ['label-project', id, 'next', after] as const,
  infrastructure: () => ['infrastructure'] as const,
  gpuDevices: () => ['infrastructure', 'devices'] as const,
  telemetry: (params?: unknown) => ['telemetry', params] as const,
  orphans: () => ['orphans'] as const,
  dashboard: (projectId?: Uuid | null) => ['dashboard', projectId] as const,
  queue: () => ['queue'] as const,
  auditLogs: (params?: unknown) => ['audit-logs', params] as const,
  users: (params?: unknown) => ['users', params] as const,
  credentials: () => ['credentials'] as const,
  ragCorpora: (projectId?: Uuid | null) => ['rag', 'corpora', projectId] as const,
  ragChunks: (corpusId: Uuid) => ['rag', 'chunks', corpusId] as const,
  ragIndexes: (corpusId: Uuid) => ['rag', 'indexes', corpusId] as const,
  ragQuerySets: (corpusId: Uuid) => ['rag', 'query-sets', corpusId] as const,
  ragEvaluations: (projectId?: Uuid | null) => ['rag', 'evaluations', projectId] as const,
  inferenceSessions: (projectId?: Uuid | null) => ['inference', 'sessions', projectId] as const,
  inferenceSession: (id: Uuid) => ['inference', 'session', id] as const,
  inferenceBenchmarks: (projectId?: Uuid | null, sessionId?: Uuid | null) =>
    ['inference', 'benchmarks', projectId, sessionId] as const,
  hardwareProfiles: () => ['hardware', 'profiles'] as const,
  hardwareMetrics: () => ['hardware', 'metrics'] as const,
  hardwareDetected: () => ['hardware', 'detected'] as const,
  trainingQuantizations: (backend?: string) => ['hardware', 'quant', 'training', backend] as const,
  exportQuantizations: (target?: string) => ['hardware', 'quant', 'export', target] as const,
  capacity: (request: unknown) => ['hardware', 'capacity', request] as const,
  compatibility: (request: unknown) => ['hardware', 'compatibility', request] as const,
}

type Options<T> = Omit<UseQueryOptions<T, Error, T>, 'queryKey' | 'queryFn'>

/* -------------------------------- Projeler -------------------------------- */

/** Liste satiri: arsivlenen proje `include_archived` ile gelir ve isaretlidir. */
export type ProjectListItem = Project & { archived_at?: string | null }

/**
 * API belgeleri (`/api/docs`) bu kurulumda acik mi; `/health` soyler. Prod'da
 * varsayilan olarak kapalidir (`API_DOCS_ENABLED`): baglanti 404'e goturmesin
 * diye yalnizca acik oldugu bilinince gosterilir.
 */
export function useApiDocsAvailable(): boolean {
  const { data } = useQuery({
    queryKey: ['health-liveness'],
    queryFn: async () => {
      const response = await fetch('/health')
      return (await response.json()) as { api_docs?: boolean }
    },
    staleTime: 5 * 60_000,
    retry: false,
  })
  return data?.api_docs === true
}

export function useProjects(
  params: { limit?: number; offset?: number; search?: string; include_archived?: boolean } = {},
  options?: Options<Page<ProjectListItem>>,
) {
  return useQuery({
    queryKey: queryKeys.projects(params),
    queryFn: () => api.get<Page<ProjectListItem>>('/v1/projects', params),
    ...options,
  })
}

export function useProject(id: Uuid | undefined) {
  return useQuery({
    queryKey: queryKeys.project(id ?? ''),
    queryFn: () => api.get<ProjectDetail>(`/v1/projects/${id}`),
    enabled: Boolean(id),
  })
}

export function useCreateProject() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: (body: Record<string, unknown>) => api.post<Project>('/v1/projects', body),
    onSuccess: () => client.invalidateQueries({ queryKey: ['projects'] }),
  })
}

/**
 * Arsivleme veri silmez: proje listelerden duser, `include_archived` ile
 * gorunur ve geri alinabilir. Kalici silme bilincli olarak yoktur.
 */
export function useArchiveProject() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: ({ id, confirmName }: { id: Uuid; confirmName: string }) =>
      api.post<{ message: string }>(`/v1/projects/${id}/archive`, { confirm_name: confirmName }),
    onSuccess: (_data, variables) => {
      void client.invalidateQueries({ queryKey: ['projects'] })
      void client.invalidateQueries({ queryKey: queryKeys.project(variables.id) })
      void client.invalidateQueries({ queryKey: ['dashboard'] })
    },
  })
}

export function useUnarchiveProject() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: (id: Uuid) => api.post<ProjectListItem>(`/v1/projects/${id}/unarchive`),
    onSuccess: (_data, id) => {
      void client.invalidateQueries({ queryKey: ['projects'] })
      void client.invalidateQueries({ queryKey: queryKeys.project(id) })
    },
  })
}

/* ------------------------------- Veri setleri ------------------------------ */

/**
 * Liste satiri: sunucu son versiyonun ozetini ve versiyon sayisini da
 * dondurur. Eskiden liste sayfasi her satir icin ayri bir versiyon listesi
 * cekiyordu (25 satirda 26 istek) ve yalnizca ilkini kullaniyordu.
 */
export type DatasetListItem = Dataset & {
  latest_version?: DatasetVersion | null
  version_count?: number
}

export function useDatasets(
  params: Record<string, unknown> = {},
  options?: Options<Page<DatasetListItem>>,
) {
  return useQuery({
    queryKey: queryKeys.datasets(params),
    queryFn: () => api.get<Page<DatasetListItem>>('/v1/datasets', params as never),
    ...options,
  })
}

export function useDataset(id: Uuid | undefined) {
  return useQuery({
    queryKey: queryKeys.dataset(id ?? ''),
    queryFn: () =>
      api.get<Dataset & { latest_version: DatasetVersion | null; version_count: number }>(
        `/v1/datasets/${id}`,
      ),
    enabled: Boolean(id),
  })
}

export function useDatasetVersions(datasetId: Uuid | undefined) {
  return useQuery({
    queryKey: queryKeys.datasetVersions(datasetId ?? ''),
    queryFn: () => api.get<DatasetVersion[]>(`/v1/datasets/${datasetId}/versions`),
    enabled: Boolean(datasetId),
  })
}

export function useDatasetVersion(
  versionId: Uuid | undefined,
  options?: Options<DatasetVersionDetail>,
) {
  return useQuery({
    queryKey: queryKeys.datasetVersion(versionId ?? ''),
    queryFn: () => api.get<DatasetVersionDetail>(`/v1/dataset-versions/${versionId}`),
    enabled: Boolean(versionId),
    ...options,
  })
}

export function useDatasetCard(datasetId: Uuid | undefined) {
  return useQuery({
    queryKey: queryKeys.datasetCard(datasetId ?? ''),
    queryFn: () =>
      api.get<{ generated_markdown: string; edited_markdown: string | null }>(
        `/v1/datasets/${datasetId}/card`,
      ),
    enabled: Boolean(datasetId),
  })
}

/* --------------------------------- Egitim --------------------------------- */

export function useTemplates() {
  return useQuery({
    queryKey: queryKeys.templates(),
    queryFn: () => api.get<TrainingTemplate[]>('/v1/templates'),
    staleTime: 5 * 60 * 1000,
  })
}

export function useBaseModels(params: Record<string, unknown> = {}) {
  return useQuery({
    queryKey: queryKeys.baseModels(params),
    queryFn: () => api.get<Page<BaseModel>>('/v1/base-models', params as never),
    staleTime: 60 * 1000,
  })
}

export function useBaseModel(id: Uuid | undefined) {
  return useQuery({
    queryKey: queryKeys.baseModel(id ?? ''),
    queryFn: () => api.get<BaseModelDetail>(`/v1/base-models/${id}`),
    enabled: Boolean(id),
  })
}

export function useJobs(
  params: Record<string, unknown> = {},
  options?: Options<Page<TrainingJob>>,
) {
  return useQuery({
    queryKey: queryKeys.jobs(params),
    queryFn: () => api.get<Page<TrainingJob>>('/v1/training/jobs', params as never),
    ...options,
  })
}

export function useJob(id: Uuid | undefined, options?: Options<JobDetail>) {
  return useQuery({
    queryKey: queryKeys.job(id ?? ''),
    queryFn: () => api.get<JobDetail>(`/v1/training/jobs/${id}`),
    enabled: Boolean(id),
    ...options,
  })
}

export function useRun(id: Uuid | undefined, options?: Options<TrainingRun>) {
  return useQuery({
    queryKey: queryKeys.run(id ?? ''),
    queryFn: () => api.get<TrainingRun>(`/v1/runs/${id}`),
    enabled: Boolean(id),
    ...options,
  })
}

/**
 * Anahtar basina istenen en fazla metrik noktasi. Sunucu fazlasini min/max
 * kovalariyla seyreltir (tepe/dip ve son nokta korunur); eskiden 20k adimlik
 * bir kosuda 10 anahtar icin 200k nokta (20 MB JSON) geliyordu.
 */
export const RUN_METRIC_POINTS = 800

export function useRunMetrics(id: Uuid | undefined, options?: Options<MetricSeries[]>) {
  return useQuery({
    queryKey: queryKeys.runMetrics(id ?? ''),
    queryFn: () =>
      api.get<MetricSeries[]>(`/v1/runs/${id}/metrics`, { max_points: RUN_METRIC_POINTS }),
    enabled: Boolean(id),
    ...options,
  })
}

export function useRunLogs(id: Uuid | undefined, options?: Options<LogLine[]>) {
  return useQuery({
    queryKey: queryKeys.runLogs(id ?? ''),
    queryFn: () => api.get<LogLine[]>(`/v1/runs/${id}/logs`, { limit: 2000 }),
    enabled: Boolean(id),
    ...options,
  })
}

export function useRunCheckpoints(id: Uuid | undefined, options?: Options<Checkpoint[]>) {
  return useQuery({
    queryKey: queryKeys.runCheckpoints(id ?? ''),
    queryFn: () => api.get<Checkpoint[]>(`/v1/runs/${id}/checkpoints`),
    enabled: Boolean(id),
    ...options,
  })
}

/**
 * Checkpoint'i retention'dan koru / korumayi kaldir.
 *
 * Eskiden dugme dogrudan `api.post` cagiriyordu: sorgu gecersiz
 * kilinmadigi icin rozet sayfa yenilenene kadar degismiyor, hata da
 * yakalanmiyordu. Basarida checkpoint listesi (ve onu kullanan versiyon
 * sayfasinin koken zinciri) tazelenir.
 */
export function useProtectCheckpoint() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: ({ checkpoint, protect }: { checkpoint: Checkpoint; protect: boolean }) =>
      api.post<Checkpoint>(`/v1/checkpoints/${checkpoint.id}/protect`, undefined, { protect }),
    onSuccess: (updated, { checkpoint }) => {
      // Yanit guncel kaydi tasir: rozet yeniden cekmeyi beklemeden degisir.
      client.setQueryData<Checkpoint[]>(queryKeys.runCheckpoints(checkpoint.run_id), (rows) =>
        rows?.map((row) => (row.id === updated.id ? { ...row, ...updated } : row)),
      )
      void client.invalidateQueries({ queryKey: queryKeys.runCheckpoints(checkpoint.run_id) })
    },
  })
}

/**
 * Checkpoint'i sil (ad dogrulamasi: `step-N`). Sunucu korunan, en iyi ve
 * bir model versiyonunun agirligi olan checkpoint'i nedeniyle reddeder.
 * Basarida liste ve disk bilgisi (altyapi, panel, yetim ozeti) tazelenir.
 */
export function useDeleteCheckpoint() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: ({
      checkpoint,
      confirmName,
      reason,
      allowBest = false,
    }: {
      checkpoint: Checkpoint
      confirmName: string
      reason?: string
      /** Kosunun EN IYI checkpoint'ini de sil (sunucu varsayilan olarak reddeder). */
      allowBest?: boolean
    }) =>
      api.post<{ message: string }>(
        `/v1/checkpoints/${checkpoint.id}/delete`,
        { confirm_name: confirmName, reason: reason || null },
        allowBest ? { allow_best: true } : undefined,
      ),
    onSuccess: (_data, { checkpoint }) => {
      void client.invalidateQueries({ queryKey: queryKeys.runCheckpoints(checkpoint.run_id) })
      void client.invalidateQueries({ queryKey: queryKeys.run(checkpoint.run_id) })
      void client.invalidateQueries({ queryKey: queryKeys.infrastructure() })
      void client.invalidateQueries({ queryKey: queryKeys.orphans() })
      void client.invalidateQueries({ queryKey: ['dashboard'] })
    },
  })
}

/**
 * Kosunun zaman cizelgesindeki uyarilar (en yenisi once): sure siniri riski,
 * otomatik devam, disk durdurmasi... Kosu surerken SSE `warning` olayi listeyi
 * tazeler; ayrica seyrek yoklanir (olay kacarsa).
 */
export function useRunWarnings(id: Uuid | undefined, active = false) {
  return useQuery({
    queryKey: queryKeys.runWarnings(id ?? ''),
    queryFn: () => api.get<JobEventEntry[]>(`/v1/runs/${id}/events`, { type: 'warning' }),
    enabled: Boolean(id),
    refetchInterval: active ? POLL_IDLE_MS : false,
  })
}

export function useRunSamples(id: Uuid | undefined) {
  return useQuery({
    queryKey: queryKeys.runSamples(id ?? ''),
    queryFn: () =>
      api.get<{
        run_id: Uuid
        steps: number[]
        samples: Array<{ step: number; prompt: string; output: string }>
      }>(`/v1/runs/${id}/samples`),
    enabled: Boolean(id),
  })
}

export function usePreflight() {
  return useMutation({
    mutationFn: (body: Record<string, unknown>) =>
      api.post<PreflightResult>('/v1/training/preflight', body),
  })
}

/**
 * Konteynere gonderilecek `config.json` onizlemesi.
 *
 * Sunucu bunu GERCEK calistirmayla ayni fonksiyondan uretir; burada
 * gosterilen JSON ornek degil, birebir calistirilacak olandir.
 */
export function useRunPreview() {
  return useMutation({
    mutationFn: (body: Record<string, unknown>) =>
      api.post<RunPreview>('/v1/training/run-preview', body),
  })
}

export function useTokenizationPreview() {
  return useMutation({
    mutationFn: (body: Record<string, unknown>) =>
      api.post<TokenizationPreview>('/v1/training/tokenization-preview', body),
  })
}

export function useCreateJob() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: (body: Record<string, unknown>) => api.post<JobDetail>('/v1/training/jobs', body),
    onSuccess: () => {
      client.invalidateQueries({ queryKey: ['jobs'] })
      client.invalidateQueries({ queryKey: ['dashboard'] })
    },
  })
}

export function useCancelJob() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: ({ jobId, reason }: { jobId: Uuid; reason?: string }) =>
      api.post<TrainingJob>(`/v1/training/jobs/${jobId}/cancel`, { reason }),
    onSuccess: (_data, variables) => {
      client.invalidateQueries({ queryKey: queryKeys.job(variables.jobId) })
      client.invalidateQueries({ queryKey: ['jobs'] })
    },
  })
}

export function useDeleteJob() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: ({
      jobId,
      confirmName,
      reason,
    }: {
      jobId: Uuid
      confirmName: string
      reason?: string
    }) =>
      api.post<{ runs_deleted: number; objects_deleted: number; model_deleted: number }>(
        `/v1/training/jobs/${jobId}/delete`,
        { confirm_name: confirmName, reason },
      ),
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: ['jobs'] })
      void client.invalidateQueries({ queryKey: ['models'] })
      void client.invalidateQueries({ queryKey: ['datasets'] })
    },
  })
}

export function useResumeJob() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: ({ jobId, checkpointId }: { jobId: Uuid; checkpointId?: Uuid }) =>
      api.post<TrainingJob>(`/v1/training/jobs/${jobId}/resume`, { checkpoint_id: checkpointId }),
    onSuccess: () => {
      client.invalidateQueries({ queryKey: ['jobs'] })
      client.invalidateQueries({ queryKey: ['orphans'] })
    },
  })
}

/* --------------------------------- Modeller -------------------------------- */

/**
 * Liste satiri: sunucu son versiyonun ozetini ve versiyon sayisini da
 * dondurur. Eskiden Modeller sayfasi her kart icin ayri versiyon listesi
 * cekiyordu (N+1) ve besten sonrasini sessizce kesiyordu.
 */
export type ModelListItem = FineTunedModel & {
  latest_version?: ModelVersion | null
  version_count?: number
}

export function useModels(params: Record<string, unknown> = {}) {
  return useQuery({
    queryKey: queryKeys.models(params),
    queryFn: () => api.get<Page<ModelListItem>>('/v1/models', params as never),
  })
}

export function useModelVersions(modelId: Uuid | undefined, enabled = true) {
  return useQuery({
    queryKey: queryKeys.modelVersions(modelId ?? ''),
    queryFn: () => api.get<ModelVersion[]>(`/v1/models/${modelId}/versions`),
    enabled: Boolean(modelId) && enabled,
  })
}

export function useRegistry(params: Record<string, unknown> = {}, enabled = true) {
  return useQuery({
    queryKey: queryKeys.registry(params),
    queryFn: () => api.get<Page<ModelVersionDetail>>('/v1/model-versions', params as never),
    enabled: Boolean(params.project_id) && enabled,
  })
}

/**
 * Registry ozet kartlari icin SUNUCU sayilari.
 *
 * Kartlar eskiden yalnizca gorunen 25 satirlik sayfadan sayiliyordu: 26.
 * terfi edilmis versiyon ya da ikinci sayfadaki demo kayitlari hic
 * gorunmuyordu. Her sayi `limit=1` ile toplam (`total`) okunarak alinir.
 * Demo sayisi = (listenin demo dahil toplami) - (demo haric toplam).
 */
export function useRegistryCounts(params: {
  project_id?: Uuid
  status?: string[]
  include_mock: boolean
  /** Ayni suzgecle cizilen listenin toplami (ek istek atilmasin). */
  listTotal: number | undefined
}) {
  const base = { project_id: params.project_id, limit: 1 }
  const promoted = useRegistry({
    ...base,
    status: ['promoted'],
    include_mock: params.include_mock,
  })
  // Demo haric gorunumde demo sayisi tanim geregi 0'dir; istek atilmaz.
  const withoutMock = useRegistry(
    { ...base, status: params.status, include_mock: false },
    params.include_mock,
  )
  let demo: number | undefined = 0
  if (params.include_mock) {
    demo =
      params.listTotal !== undefined && withoutMock.data
        ? params.listTotal - withoutMock.data.total
        : undefined
  }
  return {
    promoted: promoted.data?.total,
    latestPromoted: promoted.data?.items[0],
    demo,
  }
}

export function useModelVersion(id: Uuid | undefined) {
  return useQuery({
    queryKey: queryKeys.modelVersion(id ?? ''),
    queryFn: () => api.get<ModelVersionDetail>(`/v1/model-versions/${id}`),
    enabled: Boolean(id),
  })
}

export function useModelFiles(id: Uuid | undefined) {
  return useQuery({
    queryKey: queryKeys.modelFiles(id ?? ''),
    queryFn: () =>
      api.get<{ model_version_id: Uuid; files: FileNode[]; total_size_bytes: number }>(
        `/v1/model-versions/${id}/files`,
      ),
    enabled: Boolean(id),
  })
}

export function useModelCard(id: Uuid | undefined) {
  return useQuery({
    queryKey: queryKeys.modelCard(id ?? ''),
    queryFn: () =>
      api.get<{
        generated_markdown: string
        edited_markdown: string | null
        effective_markdown: string
      }>(`/v1/model-versions/${id}/card`),
    enabled: Boolean(id),
  })
}

export function usePromoteGate(id: Uuid | undefined, enabled = true) {
  return useQuery({
    queryKey: queryKeys.promoteGate(id ?? ''),
    queryFn: () => api.get<PromoteGateResult>(`/v1/model-versions/${id}/promote-gate`),
    enabled: Boolean(id) && enabled,
  })
}

/**
 * Uyum dosyasi (Ek XI + NIST AI RMF). Olcum ile beyan karistirilmaz;
 * eksik maddeler adiyla gelir.
 */
export function useDossier(id: Uuid | undefined, enabled = true) {
  return useQuery({
    queryKey: queryKeys.dossier(id ?? ''),
    queryFn: () => api.get<Dossier>(`/v1/model-versions/${id}/dossier`),
    enabled: Boolean(id) && enabled,
  })
}

export function useDeclarations(id: Uuid | undefined) {
  return useQuery({
    queryKey: queryKeys.declarations(id ?? ''),
    queryFn: () => api.get<Questionnaire>(`/v1/model-versions/${id}/declarations`),
    enabled: Boolean(id),
  })
}

export type QuestionnaireAnswers = Record<
  string,
  { answer: string; not_applicable?: boolean } | null
>

export function useUpdateDeclarations(id: Uuid) {
  const client = useQueryClient()
  return useMutation({
    mutationFn: (answers: QuestionnaireAnswers) =>
      api.put<Questionnaire>(`/v1/model-versions/${id}/declarations`, { answers }),
    onSuccess: () => {
      // Beyan degisince dosya ve terfi kapisi da degisir.
      client.invalidateQueries({ queryKey: queryKeys.declarations(id) })
      client.invalidateQueries({ queryKey: queryKeys.dossier(id) })
      client.invalidateQueries({ queryKey: queryKeys.promoteGate(id) })
    },
  })
}

export function useDatasheet(datasetId: Uuid | undefined) {
  return useQuery({
    queryKey: queryKeys.datasheet(datasetId ?? ''),
    queryFn: () => api.get<Datasheet>(`/v1/datasets/${datasetId}/datasheet`),
    enabled: Boolean(datasetId),
  })
}

export function useUpdateDatasheet(datasetId: Uuid) {
  const client = useQueryClient()
  return useMutation({
    mutationFn: (answers: QuestionnaireAnswers) =>
      api.put<Datasheet>(`/v1/datasets/${datasetId}/datasheet`, { answers }),
    onSuccess: () => {
      client.invalidateQueries({ queryKey: queryKeys.datasheet(datasetId) })
      // Bu veriyle egitilen her modelin dosyasi degisir.
      client.invalidateQueries({ queryKey: ['model-version'] })
    },
  })
}

export function useChangeModelStatus() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: ({ id, status, reason }: { id: Uuid; status: string; reason?: string }) =>
      api.post<ModelVersion>(`/v1/model-versions/${id}/status`, {
        status,
        override_reason: reason,
      }),
    onSuccess: (_data, variables) => {
      client.invalidateQueries({ queryKey: queryKeys.modelVersion(variables.id) })
      client.invalidateQueries({ queryKey: ['models'] })
    },
  })
}

/* --------------------------------- Exports -------------------------------- */

export function useExports(
  params: Record<string, unknown> = {},
  options?: Options<Page<ExportJob>>,
) {
  return useQuery({
    queryKey: queryKeys.exports(params),
    queryFn: () => api.get<Page<ExportJob>>('/v1/exports', params as never),
    ...options,
  })
}

export function useExportJob(id: Uuid | undefined, options?: Options<ExportJobDetail>) {
  return useQuery({
    queryKey: queryKeys.exportJob(id ?? ''),
    queryFn: () => api.get<ExportJobDetail>(`/v1/exports/${id}`),
    enabled: Boolean(id),
    ...options,
  })
}

export function useExportTargets() {
  return useQuery({
    queryKey: queryKeys.exportTargets(),
    queryFn: () =>
      api.get<
        Array<{
          target: string
          name: string
          description: string
          requires_gpu: boolean
          options: Record<string, unknown>
          /** Bu kurulumda calisir mi; `false` hedef olusturmada reddedilir. */
          available?: boolean
          unavailable_reason?: string | null
        }>
      >('/v1/exports/targets'),
    staleTime: 10 * 60 * 1000,
  })
}

/**
 * Hub'a yayinlama kapisi. Form acilir acilmaz neyin eksik oldugunu gosterir;
 * kullanici depo adini yazip gonderdikten sonra ogrenmemeli.
 */
export function usePublishReadiness(versionId: Uuid | undefined) {
  return useQuery({
    queryKey: queryKeys.publishReadiness(versionId ?? ('none' as Uuid)),
    queryFn: () => api.get<PublishReadiness>(`/v1/exports/publish-readiness/${versionId}`),
    enabled: Boolean(versionId),
  })
}

export function useCreateExport() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: (body: Record<string, unknown>) => api.post<ExportJob>('/v1/exports', body),
    onSuccess: () => client.invalidateQueries({ queryKey: ['exports'] }),
  })
}

/* ------------------------------ Degerlendirme ------------------------------ */

export function useSuites(projectId: Uuid | undefined) {
  return useQuery({
    queryKey: queryKeys.suites(projectId ?? ''),
    queryFn: () => api.get<EvaluationSuite[]>('/v1/evaluation-suites', { project_id: projectId }),
    enabled: Boolean(projectId),
  })
}

export function useEvaluationRuns(params: Record<string, unknown> = {}) {
  return useQuery({
    queryKey: queryKeys.evaluationRuns(params),
    queryFn: () => api.get<Page<EvaluationRun>>('/v1/evaluation-runs', params as never),
  })
}

/** Degerlendirmeyi iptal eder: kuyruktaysa hemen, calisiyorsa konteyner durdurulur. */
export function useCancelEvaluationRun(id: Uuid) {
  const client = useQueryClient()
  return useMutation({
    mutationFn: () => api.post<{ message: string }>(`/v1/evaluation-runs/${id}/cancel`),
    onSuccess: () => {
      client.invalidateQueries({ queryKey: queryKeys.evaluationRun(id) })
      client.invalidateQueries({ queryKey: ['evaluation-runs'] })
    },
  })
}

export function useEvaluationRun(id: Uuid | undefined, options?: Options<EvaluationRunDetail>) {
  return useQuery({
    queryKey: queryKeys.evaluationRun(id ?? ''),
    queryFn: () => api.get<EvaluationRunDetail>(`/v1/evaluation-runs/${id}`),
    enabled: Boolean(id),
    ...options,
  })
}

/** Bir setin versiyonlar boyunca puanı. Regresyon ancak sırayla görülür. */
export function useSuiteTrend(suiteId: Uuid | undefined, metric?: string | null) {
  return useQuery({
    queryKey: ['evaluation-suite-trend', suiteId ?? '', metric ?? ''],
    queryFn: () =>
      api.get<SuiteTrend>(`/v1/evaluation-suites/${suiteId}/trend`, {
        metric: metric ?? undefined,
      }),
    enabled: Boolean(suiteId),
  })
}

/** "Hangi örnekler kötüleşti" — ortalamanın gizlediği şey. */
export function usePredictionDiff(evalRunId: Uuid | undefined, against: Uuid | null) {
  return useQuery({
    queryKey: ['evaluation-diff', evalRunId ?? '', against ?? ''],
    queryFn: () => api.get<PredictionDiff>(`/v1/evaluation-runs/${evalRunId}/diff`, { against }),
    enabled: Boolean(evalRunId && against),
    retry: false,
  })
}

/**
 * Kosunun kaniti: ortam parmak izi ve on-ucus kalibrasyonu.
 *
 * Iki soruya yanit verir - "bunu yeniden uretebilir miyim" ve
 * "on-ucus tahmini tuttu mu". Ikisi de kayitliydi ama farkli
 * yerlerdeydi ve kimse yan yana koymuyordu.
 */
export function useRunEvidence(runId: Uuid | undefined, enabled = true) {
  return useQuery({
    queryKey: ['run-evidence', runId ?? ''],
    queryFn: () => api.get<RunEvidence>(`/v1/runs/${runId}/evidence`),
    enabled: Boolean(runId) && enabled,
  })
}

/** Tek koşunun tek parça raporu. */
export function useRunReport(runId: Uuid | undefined, enabled = true) {
  return useQuery({
    queryKey: ['run-report', runId ?? ''],
    queryFn: () => api.get<RunReport>(`/v1/runs/${runId}/report`),
    enabled: Boolean(runId) && enabled,
  })
}

/* -------------------------------- Etiketleme ------------------------------- */

export function useLabelProjects(projectId: Uuid | undefined) {
  return useQuery({
    queryKey: queryKeys.labelProjects(projectId ?? ''),
    queryFn: () => api.get<LabelProject[]>('/v1/labeling/projects', { project_id: projectId }),
    enabled: Boolean(projectId),
  })
}

export function useLabelProject(id: Uuid | undefined) {
  return useQuery({
    queryKey: queryKeys.labelProject(id ?? ''),
    queryFn: () => api.get<LabelProjectDetail>(`/v1/labeling/projects/${id}`),
    enabled: Boolean(id),
  })
}

export function useNextLabelTask(projectId: Uuid | undefined, afterIndex?: number, enabled = true) {
  return useQuery({
    queryKey: queryKeys.nextTask(projectId ?? '', afterIndex),
    queryFn: () =>
      api.get<LabelTask | null>(`/v1/labeling/projects/${projectId}/next-task`, {
        after_index: afterIndex,
      }),
    // Etiketleme yetkisi (`labeling:annotate`) yoksa istek gonderilmez: 403 hem
    // "hepsi bitti" gibi gorunurdu hem de denetime ret olarak yazilirdi.
    enabled: Boolean(projectId) && enabled,
  })
}

/* --------------------------------- Sistem --------------------------------- */

/**
 * Yoklama araliklari DURUMA baglidir: is yuruyorken sik, bos bir
 * laboratuvarda seyrek. Eskiden her acik sekme sabit araliklarla (8-15 sn)
 * yokluyordu; bekleyen hicbir sey yokken de.
 */
export const POLL_ACTIVE_MS = 10_000
export const POLL_IDLE_MS = 60_000

/** Altyapi ozetinde calisan/bekleyen bir sey var mi? */
export function infrastructureIsBusy(data: InfrastructureOverview | undefined): boolean {
  if (!data) return false
  // Eski bir sunucu alanlardan birini dondurmeyebilir: yoklama bozulmasin.
  return (
    Boolean(data.active_job) ||
    (data.queue?.length ?? 0) > 0 ||
    (data.running_exports?.length ?? 0) > 0
  )
}

export function useInfrastructure(options?: Options<InfrastructureOverview>) {
  return useQuery({
    queryKey: queryKeys.infrastructure(),
    queryFn: () => api.get<InfrastructureOverview>('/v1/infrastructure'),
    refetchInterval: (query) =>
      infrastructureIsBusy(query.state.data) ? POLL_ACTIVE_MS : POLL_IDLE_MS / 2,
    ...options,
  })
}

/**
 * Isi alacak makinenin GPU kartlari. Kart secici yalnizca birden fazla kart
 * varsa gorunur (`multi_gpu`); envanter nabizla (15 sn) tazelenir.
 */
export function useGpuDevices() {
  return useQuery({
    queryKey: queryKeys.gpuDevices(),
    queryFn: () => api.get<GpuDevicesPayload>('/v1/infrastructure/devices'),
    staleTime: 30_000,
  })
}

export function useTelemetry(
  params: Record<string, unknown> = {},
  options?: Options<TelemetrySample[]>,
) {
  return useQuery({
    queryKey: queryKeys.telemetry(params),
    queryFn: () => api.get<TelemetrySample[]>('/v1/infrastructure/telemetry', params as never),
    ...options,
  })
}

/** Iki ornek dizisini zamana gore birlestirir; pencere disinda kalanlari atar. */
export function mergeTelemetryWindow(
  previous: readonly TelemetrySample[],
  added: readonly TelemetrySample[],
  windowStartMs: number,
): TelemetrySample[] {
  const seen = new Set(previous.map((sample) => sample.ts))
  const merged = previous.concat(added.filter((sample) => !seen.has(sample.ts)))
  const kept = merged.filter((sample) => Date.parse(sample.ts) >= windowStartMs)
  return kept.sort((a, b) => Date.parse(a.ts) - Date.parse(b.ts))
}

export function useOrphans() {
  return useQuery({
    queryKey: queryKeys.orphans(),
    queryFn: () =>
      api.get<
        Array<{
          job_id: Uuid
          name: string
          project_id: Uuid
          last_heartbeat_at: string | null
          last_step: number | null
          can_resume: boolean
          message: string | null
        }>
      >('/v1/infrastructure/orphans'),
    // Kopan is nadirdir ve "devam ettir" mutasyonu listeyi zaten tazeler.
    refetchInterval: POLL_IDLE_MS,
  })
}

/** Devam eden disa aktarim varken sik, yokken seyrek (ExportsPage ile ayni kural). */
export function activeExportsInterval(query: { state: { data?: Page<ExportJob> } }): number {
  const active = new Set(['queued', 'preparing', 'running'])
  return query.state.data?.items.some((item) => active.has(item.status)) ? 8000 : POLL_IDLE_MS
}

export function useAuditLogs(params: Record<string, unknown> = {}, enabled = true) {
  return useQuery({
    queryKey: queryKeys.auditLogs(params),
    queryFn: () => api.get<Page<AuditLogEntry>>('/v1/audit-logs', params as never),
    // Yetkisiz kullanicida sorgu atilmaz: 403 ve gereksiz ret kaydi uretirdi.
    enabled,
  })
}

/**
 * Filtre kutularini dolduran degerler ve sayilari.
 *
 * Liste SUNUCUDAN gelir: arayuzde elle tutulan bir kopya vardi ve
 * islemlerin yarisini iceriyordu, kalanlar hic filtrelenemiyordu.
 */
/**
 * Bir Hugging Face reposunu inceler; kataloga YAZMAZ.
 *
 * Agirlik indirilmez, yalnizca `config.json` okunur. Kullanici gorduguni
 * onaylayana kadar hicbir kayit olusmaz.
 */
/** Uzak veri setini inceler; hicbir sey kaydetmez. */
export function useInspectRemoteDataset() {
  return useMutation({
    mutationFn: (body: Record<string, unknown>) =>
      api.post<RemoteInspectResult>('/v1/datasets/import/inspect', body),
  })
}

export function useImportRemoteDataset() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: (body: Record<string, unknown>) => api.post<Dataset>('/v1/datasets/import', body),
    onSuccess: () => client.invalidateQueries({ queryKey: ['datasets'] }),
  })
}

export function useInspectHubModel() {
  return useMutation({
    mutationFn: (repoId: string) =>
      api.post<HubImportPreview>('/v1/base-models/inspect', { repo_id: repoId }),
  })
}

export function useImportHubModel() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: (body: {
      repo_id: string
      display_name?: string
      notes?: string
      overwrite?: boolean
    }) => api.post<BaseModelDetail>('/v1/base-models', body),
    onSuccess: () => {
      client.invalidateQueries({ queryKey: ['base-models'] })
    },
  })
}

// --- Yerel modeller (GitHub #4) ------------------------------------------------

export function useLocalModels(enabled = true) {
  return useQuery({
    queryKey: queryKeys.localModels,
    queryFn: () => api.get<LocalModelList>('/v1/base-models/local'),
    enabled,
  })
}

export function useInspectLocalModel() {
  return useMutation({
    mutationFn: (path: string) =>
      api.post<LocalModelPreview>('/v1/base-models/local/inspect', { path }),
  })
}

export function useImportLocalModel() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: (body: {
      path: string
      display_name?: string
      notes?: string
      overwrite?: boolean
    }) => api.post<BaseModelDetail>('/v1/base-models/local', body),
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: ['base-models'] })
      void client.invalidateQueries({ queryKey: queryKeys.localModels })
    },
  })
}

export function useDeleteBaseModel() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: ({
      id,
      deleteFiles,
      confirmName,
    }: {
      id: Uuid
      deleteFiles: boolean
      confirmName: string
    }) =>
      api.delete<{ deleted: boolean; disabled: boolean; files_deleted: boolean }>(
        `/v1/base-models/${id}${deleteFiles ? '?delete_files=true' : ''}`,
        { confirm_name: confirmName },
      ),
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: ['base-models'] })
      void client.invalidateQueries({ queryKey: queryKeys.localModels })
    },
  })
}

export function useAuditFacets(enabled = true) {
  return useQuery({
    queryKey: ['audit-logs', 'facets'],
    queryFn: () => api.get<AuditFacets>('/v1/audit-logs/facets'),
    enabled,
    staleTime: 60_000,
  })
}

const USER_PAGE = { limit: 10, offset: 0 }

/**
 * Kullanici listesi SUNUCUDA sayfalanir. Eskiden parametresiz cagriliyordu:
 * sunucu varsayilani 50 kayit donduruyor, 51. kullanici hic gorunmuyordu.
 */
/** Oturumdaki kullanicinin iki adimli dogrulama durumu. */
export function useMfaStatus(enabled = true) {
  return useQuery({
    queryKey: ['auth', 'mfa'],
    queryFn: () => api.get<MfaStatus>('/v1/auth/mfa'),
    enabled,
  })
}

export function useUsers(enabled = true, params: { limit: number; offset: number } = USER_PAGE) {
  return useQuery({
    queryKey: queryKeys.users(params),
    queryFn: () => api.get<Page<User>>('/v1/users', params),
    enabled,
    placeholderData: (previous) => previous,
  })
}

/* -------------------------------- Donanim --------------------------------- */

export function useHardwareProfiles() {
  return useQuery({
    queryKey: queryKeys.hardwareProfiles(),
    queryFn: () => api.get<HardwareProfile[]>('/v1/hardware/profiles'),
    // Profil listesi repoda sabittir; oturum boyunca yeniden cekmeye gerek yok.
    staleTime: Infinity,
  })
}

export function useTrainingQuantizations(backend?: string) {
  return useQuery({
    queryKey: queryKeys.trainingQuantizations(backend),
    queryFn: () =>
      api.get<TrainingQuantizationSpec[]>('/v1/hardware/quantizations/training', {
        backend: backend ?? undefined,
      }),
    staleTime: Infinity,
  })
}

export function useExportQuantizations(target?: string) {
  return useQuery({
    queryKey: queryKeys.exportQuantizations(target),
    queryFn: () =>
      api.get<ExportQuantizationSpec[]>('/v1/hardware/quantizations/export', {
        target: target ?? undefined,
      }),
    staleTime: Infinity,
  })
}

/** Gercek donanim olcumu. Kaynagi degisebilecegi icin periyodik yenilenir. */
export function useHostMetrics(options?: Options<HostMetricsPayload>) {
  return useQuery({
    queryKey: queryKeys.hardwareMetrics(),
    queryFn: () => api.get<HostMetricsPayload>('/v1/hardware/metrics'),
    refetchInterval: 15_000,
    ...options,
  })
}

/** Olculen donanimdan turetilen profil; guvenilir olcum yoksa null doner. */
export function useDetectedHardware() {
  return useQuery({
    queryKey: queryKeys.hardwareDetected(),
    queryFn: () => api.get<HardwareProfile | null>('/v1/hardware/detected'),
    staleTime: 60_000,
  })
}

export function useCapacity(request: CapacityRequest, enabled = true) {
  return useQuery({
    queryKey: queryKeys.capacity(request),
    queryFn: () => api.post<CapacityResponse>('/v1/hardware/capacity', request),
    enabled,
    // Ayni girdi ayni cikti: hesap deterministiktir.
    staleTime: Infinity,
  })
}

export function useCompatibilityMatrix(request: CapacityRequest, enabled = true) {
  return useQuery({
    queryKey: queryKeys.compatibility(request),
    queryFn: () => api.post<CompatibilityMatrix>('/v1/hardware/compatibility', request),
    enabled,
    staleTime: 60_000,
  })
}

/* ---------------------------- Kimlik bilgileri ---------------------------- */

export function useCredentials() {
  return useQuery({
    queryKey: queryKeys.credentials(),
    queryFn: () => api.get<CredentialStatus[]>('/v1/credentials'),
  })
}

export function useSetCredential() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: ({ name, token }: { name: string; token: string }) =>
      api.put<CredentialStatus>(`/v1/credentials/${name}`, { token }),
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: queryKeys.credentials() })
      // Token degisince kapali modellerin on-ucus sonucu da degisir.
      void client.invalidateQueries({ queryKey: ['base-models'] })
    },
  })
}

/** Kayitli token'i servise sorar; yetki rozeti de tazelenir. */
export function useTestCredential() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: (name: string) => api.post<CredentialTestResult>(`/v1/credentials/${name}/test`),
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: queryKeys.credentials() })
    },
  })
}

export function useClearCredential() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: (name: string) => api.delete<CredentialStatus>(`/v1/credentials/${name}`),
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: queryKeys.credentials() })
      void client.invalidateQueries({ queryKey: ['base-models'] })
    },
  })
}

/* ------------------------- Retrieval degerlendirmesi ----------------------- */

export function useRagCorpora(projectId: Uuid | null | undefined) {
  return useQuery({
    queryKey: queryKeys.ragCorpora(projectId),
    queryFn: () => api.get<Page<RagCorpus>>('/v1/rag/corpora', { project_id: projectId }),
    enabled: Boolean(projectId),
  })
}

/**
 * Belirli siralardaki parcalar. Degerlendirme kirilimi, bir sorgunun
 * GETIRDIGI ve ILGILI olan parcalarin metnini yan yana gosterir; aksi
 * halde elde yalnizca sira numaralari kalir ve neden isabet etmedigi
 * gorulemez.
 */
export function useRagChunksByOrdinal(corpusId: Uuid | undefined, ordinals: number[]) {
  const key = ordinals.join(',')
  return useQuery({
    queryKey: ['rag', 'chunks-by-ordinal', corpusId, key],
    queryFn: () => api.get<RagChunk[]>(`/v1/rag/corpora/${corpusId}/chunks`, { ordinals } as never),
    enabled: Boolean(corpusId) && ordinals.length > 0,
  })
}

/**
 * Parcalama ayarlarinin canli onizlemesi.
 *
 * `useRagChunksByOrdinal`'dan farki: o, KURULMUS bir korpusun parcalarini
 * okur ve formdaki ayarlardan etkilenmez. Bu ise ayarlari sunucuda ayni parcalama
 * fonksiyonundan gecirir ve hicbir sey kaydetmez.
 */
export function useRagChunkPreview(body: {
  project_id: Uuid | null
  dataset_version_id: string
  text_field: string
  chunk_size: number
  chunk_overlap: number
  context_fields: string[]
  context_from_heading: boolean
}) {
  const enabled = Boolean(body.project_id && body.dataset_version_id && body.text_field)
  return useQuery({
    queryKey: ['rag', 'chunk-preview', body],
    queryFn: () =>
      api.post<RagChunkPreview>('/v1/rag/chunk-preview', {
        ...body,
        sample_rows: 200,
        preview_chunks: 8,
      }),
    enabled,
    // Ayar kutulari hizli degisir; her tusa basista istek atilmaz.
    staleTime: 30_000,
    placeholderData: (previous) => previous,
  })
}

export function useRagIndexes(corpusId: Uuid | undefined) {
  return useQuery({
    queryKey: queryKeys.ragIndexes(corpusId ?? ('none' as Uuid)),
    queryFn: () => api.get<RagIndex[]>(`/v1/rag/corpora/${corpusId}/indexes`),
    enabled: Boolean(corpusId),
    // Indeksleme dakikalar surebilir; durum canli izlenir.
    refetchInterval: (query) =>
      (query.state.data ?? []).some((index) => ['pending', 'running'].includes(index.status))
        ? 4000
        : false,
  })
}

export function useRagQuerySets(corpusId: Uuid | undefined) {
  return useQuery({
    queryKey: queryKeys.ragQuerySets(corpusId ?? ('none' as Uuid)),
    queryFn: () => api.get<RagQuerySet[]>(`/v1/rag/corpora/${corpusId}/query-sets`),
    enabled: Boolean(corpusId),
  })
}

export function useRagEvaluations(projectId: Uuid | null | undefined) {
  return useQuery({
    queryKey: queryKeys.ragEvaluations(projectId),
    queryFn: () => api.get<RagEvaluation[]>('/v1/rag/evaluations', { project_id: projectId }),
    enabled: Boolean(projectId),
    refetchInterval: (query) =>
      (query.state.data ?? []).some((run) => ['queued', 'running'].includes(run.status))
        ? 4000
        : false,
  })
}

export function useRagEvaluation(evaluationId: Uuid | undefined) {
  return useQuery({
    queryKey: ['rag', 'evaluation', evaluationId],
    queryFn: () => api.get<RagEvaluationDetail>(`/v1/rag/evaluations/${evaluationId}`),
    enabled: Boolean(evaluationId),
  })
}

export function useCreateRagCorpus() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: (body: Record<string, unknown>) => api.post<RagCorpus>('/v1/rag/corpora', body),
    onSuccess: () => client.invalidateQueries({ queryKey: ['rag'] }),
  })
}

export function useCreateRagIndex(corpusId: Uuid | undefined) {
  const client = useQueryClient()
  return useMutation({
    mutationFn: (body: Record<string, unknown>) =>
      api.post<RagIndex>(`/v1/rag/corpora/${corpusId}/indexes`, body),
    onSuccess: () => client.invalidateQueries({ queryKey: ['rag'] }),
  })
}

export function useCreateRagQuerySet(corpusId: Uuid | undefined) {
  const client = useQueryClient()
  return useMutation({
    mutationFn: (body: Record<string, unknown>) =>
      api.post<RagQuerySet>(`/v1/rag/corpora/${corpusId}/query-sets`, body),
    onSuccess: () => client.invalidateQueries({ queryKey: ['rag'] }),
  })
}

/** Belgelerle sohbet: indekste canli arama (gomme oturumu sorguyu gomer). */
export function useRagSearch() {
  return useMutation({
    mutationFn: ({ indexId, ...body }: { indexId: Uuid } & Record<string, unknown>) =>
      api.post<RagSearchResult>(`/v1/rag/indexes/${indexId}/search`, body),
  })
}

/** Cevap getirilen parcalara dayaniyor mu (uctan uca olcumle ayni kural). */
export function useRagGrounding() {
  return useMutation({
    mutationFn: (body: { answer: string; contexts: string[] }) =>
      api.post<RagGrounding>('/v1/rag/grounding', body),
  })
}

export function useCreateRagQuerySetFromDataset(corpusId: Uuid | undefined) {
  const client = useQueryClient()
  return useMutation({
    mutationFn: (body: Record<string, unknown>) =>
      api.post<RagQuerySetBuild>(`/v1/rag/corpora/${corpusId}/query-sets/from-dataset`, body),
    onSuccess: () => client.invalidateQueries({ queryKey: ['rag'] }),
  })
}

export function useCreateRagEvaluation() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: (body: Record<string, unknown>) =>
      api.post<RagEvaluation>('/v1/rag/evaluations', body),
    onSuccess: () => client.invalidateQueries({ queryKey: ['rag'] }),
  })
}

/** Kuyruktaki RAG isi hemen, calisani birkac saniye icinde durur. */
export function useCancelRagJob() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: ({ kind, id }: { kind: 'index' | 'evaluation'; id: Uuid }) =>
      api.post<{ message: string }>(
        `/v1/rag/${kind === 'index' ? 'indexes' : 'evaluations'}/${id}/cancel`,
      ),
    onSuccess: () => client.invalidateQueries({ queryKey: ['rag'] }),
  })
}

/* ------------------------------ Yap/satin al ------------------------------- */

export function useMakeOrBuy() {
  return useMutation({
    mutationFn: (body: Record<string, unknown>) =>
      api.post<MakeOrBuyResult>('/v1/hardware/make-or-buy', body),
  })
}

export function useInitFromCandidates(params: {
  projectId: Uuid | null | undefined
  templateKey: string | undefined
  baseModelId: string | undefined
  enabled: boolean
}) {
  return useQuery({
    queryKey: ['init-from-candidates', params.projectId, params.templateKey, params.baseModelId],
    queryFn: () =>
      api.get<InitFromCandidate[]>('/v1/training/init-from-candidates', {
        project_id: params.projectId!,
        template_key: params.templateKey!,
        ...(params.baseModelId ? { base_model_id: params.baseModelId } : {}),
      }),
    // Uygunluk kurali SUNUCUDA; arayuz yalnizca sorar.
    enabled: params.enabled && Boolean(params.projectId && params.templateKey),
  })
}

export function useSweeps(projectId: Uuid | null | undefined) {
  return useQuery({
    queryKey: ['sweeps', projectId],
    queryFn: () => api.get<Sweep[]>('/v1/training/sweeps', { project_id: projectId! }),
    enabled: Boolean(projectId),
  })
}

export function useSweep(sweepId: Uuid | undefined) {
  return useQuery({
    queryKey: ['sweep', sweepId],
    queryFn: () => api.get<SweepDetail>(`/v1/training/sweeps/${sweepId}`),
    enabled: Boolean(sweepId),
    // Denemeler sirayla kosar; tarama bitene kadar tablo canli kalmali.
    refetchInterval: (query) => {
      const summary = query.state.data?.summary
      if (!summary) return 10_000
      const pending = Object.entries(summary.statuses ?? {}).some(
        ([status, count]) => count > 0 && ['queued', 'preparing', 'running'].includes(status),
      )
      return pending ? 5_000 : false
    },
  })
}

/** Taramayi olusturmadan her denemenin on-ucusu; form degistikce cagrilir. */
export function useSweepPlan() {
  return useMutation({
    mutationFn: (body: Record<string, unknown>) =>
      api.post<SweepPlan>('/v1/training/sweeps/plan', body),
  })
}

/** Siralama metrigini degistir; denemeler yeniden kosmaz. */
export function useUpdateSweep(sweepId: Uuid) {
  const client = useQueryClient()
  return useMutation({
    mutationFn: (body: { metric_key: string }) =>
      api.patch<SweepDetail>(`/v1/training/sweeps/${sweepId}`, body),
    onSuccess: (detail) => {
      client.setQueryData(['sweep', sweepId], detail)
      void client.invalidateQueries({ queryKey: ['sweeps'] })
    },
  })
}

/** Taramanin bekleyen ve kosan butun denemelerini tek adimda iptal eder. */
export function useCancelSweep(sweepId: Uuid) {
  const client = useQueryClient()
  return useMutation({
    mutationFn: (body: { reason?: string }) =>
      api.post<SweepDetail>(`/v1/training/sweeps/${sweepId}/cancel`, body),
    onSuccess: (detail) => {
      client.setQueryData(['sweep', sweepId], detail)
      void client.invalidateQueries({ queryKey: ['sweeps'] })
      void client.invalidateQueries({ queryKey: ['jobs'] })
    },
  })
}

/**
 * Taramayi siler (ad onayi). Hic kosmamis denemeler silinir; kosmus
 * denemeler Egitimler'de siradan egitim olarak kalir.
 */
/**
 * `onDeleted` onbellek temizliginden ONCE cagrilir: secim (adresteki
 * `?sweep=`) once kalkmazsa, kaldirilan ayrinti sorgusu bir sonraki
 * cizimde silinmis taramayi yeniden ister (404).
 */
export function useDeleteSweep(sweepId: Uuid, { onDeleted }: { onDeleted?: () => void } = {}) {
  const client = useQueryClient()
  return useMutation({
    mutationFn: (body: { confirm_name: string; reason?: string }) =>
      api.post<SweepDeleteResult>(`/v1/training/sweeps/${sweepId}/delete`, body),
    onSuccess: () => {
      onDeleted?.()
      client.removeQueries({ queryKey: ['sweep', sweepId] })
      // Liste tazelenene kadar onbellekteki eski liste silinen taramayi
      // yeniden sectirmesin.
      client.setQueriesData<Sweep[]>({ queryKey: ['sweeps'] }, (previous) =>
        previous?.filter((sweep) => sweep.id !== sweepId),
      )
      void client.invalidateQueries({ queryKey: ['sweeps'] })
      void client.invalidateQueries({ queryKey: ['jobs'] })
      void client.invalidateQueries({ queryKey: ['models'] })
    },
  })
}

export function useCreateSweep() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: (body: Record<string, unknown>) => api.post<Sweep>('/v1/training/sweeps', body),
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: ['sweeps'] })
      // Denemeler sIRADAN egitim isleridir; is listesi de tazelenmeli.
      void client.invalidateQueries({ queryKey: ['jobs'] })
    },
  })
}

export function useCompareRagEvaluations() {
  return useMutation({
    mutationFn: (body: { baseline_evaluation_id: Uuid; candidate_evaluation_id: Uuid }) =>
      api.post<RagComparison>('/v1/rag/evaluations/compare', body),
  })
}

/* --------------------------- Karar arayuzu (Faz 4) -------------------------- */

/**
 * Kosu karsilastirmasi: her metrik icin referansa gore hukum. Kazanan
 * yalnizca guven araliklari ortusmediginde soylenir.
 */
export function useRunComparison(jobIds: Uuid[], baseline: Uuid | null) {
  return useQuery({
    queryKey: ['run-comparison', jobIds.join(','), baseline ?? ''],
    queryFn: () =>
      api.get<RunComparison>('/v1/runs/compare', {
        jobs: jobIds.join(','),
        ...(baseline ? { baseline } : {}),
      }),
    enabled: jobIds.length >= 2,
  })
}

export function useSavedViews(page: string) {
  return useQuery({
    queryKey: ['saved-views', page],
    queryFn: () => api.get<SavedView[]>('/v1/saved-views', { page }),
  })
}

export function useSaveView(page: string) {
  const client = useQueryClient()
  return useMutation({
    mutationFn: ({ name, params }: { name: string; params: Record<string, unknown> }) =>
      api.post<SavedView>('/v1/saved-views', { page, name, params }),
    onSuccess: () => client.invalidateQueries({ queryKey: ['saved-views', page] }),
  })
}

export function useDeleteView(page: string) {
  const client = useQueryClient()
  return useMutation({
    mutationFn: (id: Uuid) => api.delete<void>(`/v1/saved-views/${id}`),
    onSuccess: () => client.invalidateQueries({ queryKey: ['saved-views', page] }),
  })
}

/* ------------------------- Yasam dongusu akislari -------------------------- */
// Kosu -> versiyon -> degerlendirme -> terfi zincirinin eksik halkalari.
// Anahtarlar mevcut onbellek anahtarlariyla ayni oneki kullanir; boylece
// bir versiyon ya da degerlendirme olusunca ilgili listeler tazelenir.

/** Liste satirinda sunucunun ekledigi alanlar (baslik metrigi, versiyon adi). */
export interface EvaluationRunSummary extends EvaluationRun {
  model_name?: string | null
  headline_metric?: { key: string; value: number; lower_is_better: boolean } | null
}

export interface StartEvaluationBody {
  suite_id: Uuid
  model_version_id?: Uuid | null
  checkpoint_id?: Uuid | null
  /** Hedef bir cikarim oturumu (tahminler oturumun ucundan). */
  inference_session_id?: Uuid | null
  /** Yargic bu oturumda calisir (setin yargic modelini sunan, hazir oturum). */
  judge_session_id?: Uuid | null
  baseline: 'majority' | 'random' | 'previous_version' | 'none'
}

export function useStartEvaluation() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: (body: StartEvaluationBody) => api.post<EvaluationRun>('/v1/evaluation-runs', body),
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: ['evaluation-runs'] })
      // Terfi kapisi degerlendirmeye bakar.
      void client.invalidateQueries({ queryKey: ['model-version'] })
    },
  })
}

export interface CreateModelVersionBody {
  source_run_id: Uuid
  source_checkpoint_id?: Uuid | null
  /** Mevcut model; ya da `model_name` (yoksa sunucu olusturur). */
  fine_tuned_model_id?: Uuid | null
  model_name?: string | null
  notes?: string | null
}

export function useCreateModelVersion() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: (body: CreateModelVersionBody) =>
      api.post<ModelVersion>('/v1/model-versions', body),
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: ['models'] })
      void client.invalidateQueries({ queryKey: ['model'] })
      void client.invalidateQueries({ queryKey: ['registry'] })
      void client.invalidateQueries({ queryKey: ['run-versions'] })
    },
  })
}

/** Bir kosudan uretilen versiyonlar (sunucu `source_run_id` ile suzer). */
export function useRunVersions(projectId: Uuid | undefined, runId: Uuid | undefined) {
  return useQuery({
    queryKey: ['run-versions', runId ?? '', projectId ?? ''],
    queryFn: () =>
      api.get<Page<ModelVersionDetail>>('/v1/model-versions', {
        project_id: projectId,
        source_run_id: runId,
        limit: 50,
      }),
    enabled: Boolean(projectId && runId),
  })
}

/**
 * Kosunun HATA satirlari. Log ucu varsayilan olarak ilk 500 satiri doner;
 * uzun bir kosuda hatanin kendisi o pencerenin disinda kalir. Seviye
 * suzgeciyle yalnizca hata satirlari istenir.
 */
export function useRunErrorLogs(runId: Uuid | undefined, enabled = true) {
  return useQuery({
    queryKey: ['run', runId ?? '', 'logs', 'error'],
    queryFn: () => api.get<LogLine[]>(`/v1/runs/${runId}/logs`, { level: 'ERROR', limit: 5000 }),
    enabled: Boolean(runId) && enabled,
  })
}

/* ------------------- Yeni egitim formu ve veri seti formati ------------------ */

/** Tum veri seti formatlari: imza, ornek satir, kabul eden sablonlar. */
export function useDatasetFormats() {
  return useQuery({
    queryKey: ['dataset-formats'],
    queryFn: () => api.get<DatasetFormatInfo[]>('/v1/dataset-formats'),
    staleTime: 5 * 60 * 1000,
  })
}

/** Dosyanin ilk satirlarindan format tespiti; sunucu hicbir sey kaydetmez. */
export function useDetectDatasetFormat() {
  return useMutation({
    mutationFn: (sample: string) =>
      api.post<FormatDetection>('/v1/dataset-formats/detect', {
        sample,
      }),
  })
}

/* ------------------------- Gelistirme amacli cikarim ------------------------- */

export function useInferenceOptions() {
  return useQuery({
    queryKey: ['inference', 'options'],
    queryFn: () => api.get<InferenceOptions>('/v1/inference/options'),
    staleTime: 15_000,
  })
}

/** Gecis durumundaki (kuyruk, yukleniyor, duruyor) oturum varken sik yenilenir. */
function sessionRefetch(sessions: InferenceSession[]): number | false {
  if (sessions.some((row) => ['queued', 'starting', 'stopping'].includes(row.status))) return 3000
  // Hazir oturumun kalan suresi ve canlilik denetimi icin seyrek.
  if (sessions.some((row) => row.status === 'ready')) return 15_000
  return false
}

export function useInferenceSessions(projectId: Uuid | null | undefined) {
  return useQuery({
    queryKey: queryKeys.inferenceSessions(projectId),
    queryFn: () =>
      api.get<Page<InferenceSession>>('/v1/inference/sessions', {
        project_id: projectId,
        limit: 100,
      }),
    enabled: Boolean(projectId),
    refetchInterval: (query) => sessionRefetch(query.state.data?.items ?? []),
  })
}

export function useInferenceSession(id: Uuid | undefined) {
  return useQuery({
    queryKey: queryKeys.inferenceSession(id ?? ''),
    queryFn: () => api.get<InferenceSession>(`/v1/inference/sessions/${id}`),
    enabled: Boolean(id),
    refetchInterval: (query) => (query.state.data ? sessionRefetch([query.state.data]) : false),
  })
}

export function useInferenceLogs(id: Uuid | undefined, live: boolean) {
  return useQuery({
    queryKey: ['inference', 'session', id ?? '', 'logs'],
    queryFn: () => api.get<InferenceSessionLogs>(`/v1/inference/sessions/${id}/logs`),
    enabled: Boolean(id),
    refetchInterval: live ? 5000 : false,
  })
}

function invalidateInference(client: ReturnType<typeof useQueryClient>) {
  void client.invalidateQueries({ queryKey: ['inference'] })
}

export function useCreateInferenceSession() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: (body: Record<string, unknown>) =>
      api.post<InferenceSession>('/v1/inference/sessions', body),
    onSuccess: () => invalidateInference(client),
  })
}

/** Oturumlarin tuttugu bellek; gecis durumunda oturum varken sik yenilenir. */
export function useInferenceCapacity(enabled = true) {
  return useQuery({
    queryKey: ['inference', 'capacity'],
    queryFn: () => api.get<InferenceCapacity>('/v1/inference/capacity'),
    enabled,
    refetchInterval: 15_000,
  })
}

/** Durmus ya da basarisiz oturumu ayni ayarlarla YENI bir oturum olarak hazirlar. */
export function useRelaunchInferenceSession() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: (id: Uuid) => api.post<InferenceSession>(`/v1/inference/sessions/${id}/relaunch`),
    onSuccess: () => invalidateInference(client),
  })
}

export function useStopInferenceSession() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: (id: Uuid) => api.post<InferenceSession>(`/v1/inference/sessions/${id}/stop`),
    onSuccess: (row) => {
      client.setQueryData(queryKeys.inferenceSession(row.id), row)
      invalidateInference(client)
    },
  })
}

/**
 * Oturumu siler. Silen sayfa yonlendirme bitene dek aciktir: oturumun ayrinti
 * ve gunluk sorgulari o arada birakilir ya da tazelenirse 404'le yeniden
 * cekilir. Bu yuzden yalnizca durdurulur; sayfa kapanirken birakilir.
 */
export function useDeleteInferenceSession() {
  const client = useQueryClient()
  const deleted = useRef<Uuid[]>([])
  useEffect(
    () => () => {
      for (const id of deleted.current) {
        client.removeQueries({ queryKey: queryKeys.inferenceSession(id) })
      }
    },
    [client],
  )
  return useMutation({
    mutationFn: ({ id, ...body }: { id: Uuid; confirm_name: string; reason?: string }) =>
      api.delete<{ message: string }>(`/v1/inference/sessions/${id}`, body),
    onSuccess: (_result, { id }) => {
      deleted.current.push(id)
      // Silinen oturumun sekmede saklanan sohbeti de gider.
      useInferenceChatStore.getState().forgetSession(id)
      const own = queryKeys.inferenceSession(id)
      const isOwn = (key: readonly unknown[]) => own.every((part, index) => key[index] === part)
      void client.cancelQueries({ queryKey: own })
      // Liste tazelenene kadar silinen oturum gorunmesin.
      client.setQueriesData<Page<InferenceSession>>(
        { queryKey: ['inference', 'sessions'] },
        (page) =>
          page?.items.some((row) => row.id === id)
            ? { ...page, items: page.items.filter((row) => row.id !== id), total: page.total - 1 }
            : page,
      )
      void client.invalidateQueries({
        queryKey: ['inference'],
        predicate: (query) => !isOwn(query.queryKey),
      })
    },
  })
}

export function useInferenceBenchmarks(
  projectId: Uuid | null | undefined,
  sessionId?: Uuid | null,
) {
  return useQuery({
    queryKey: queryKeys.inferenceBenchmarks(projectId, sessionId),
    queryFn: () =>
      api.get<InferenceBenchmark[]>('/v1/inference/benchmarks', {
        project_id: projectId,
        session_id: sessionId,
      }),
    enabled: Boolean(projectId),
    refetchInterval: (query) =>
      (query.state.data ?? []).some((row) => ['queued', 'running'].includes(row.status))
        ? 3000
        : false,
  })
}

/** Projedeki talimat sinamalari (istenirse tek oturum); suren varken sik yenilenir. */
export function useInstructionProbes(projectId: Uuid | null | undefined, sessionId?: Uuid | null) {
  return useQuery({
    queryKey: ['inference', 'probes', projectId ?? '', sessionId ?? ''],
    queryFn: () =>
      api.get<ProbeRun[]>('/v1/inference/instruction-probes', {
        project_id: projectId,
        session_id: sessionId,
      }),
    enabled: Boolean(projectId),
    refetchInterval: (query) =>
      (query.state.data ?? []).some((row) => ['queued', 'running'].includes(row.status))
        ? 3000
        : false,
  })
}

export function useCreateInstructionProbe(sessionId: Uuid) {
  const client = useQueryClient()
  return useMutation({
    mutationFn: () => api.post<ProbeRun>(`/v1/inference/sessions/${sessionId}/instruction-probes`),
    onSuccess: () => invalidateInference(client),
  })
}

export function useCreateInferenceBenchmark(sessionId: Uuid) {
  const client = useQueryClient()
  return useMutation({
    mutationFn: (body: InferenceBenchmarkConfig) =>
      api.post<InferenceBenchmark>(`/v1/inference/sessions/${sessionId}/benchmarks`, body),
    onSuccess: () => invalidateInference(client),
  })
}
