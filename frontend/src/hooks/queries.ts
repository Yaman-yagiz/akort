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
  ActiveHardware,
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
  hardwareActive: () => ['hardware', 'active'] as const,
  trainingQuantizations: (backend?: string) => ['hardware', 'quant', 'training', backend] as const,
  exportQuantizations: (target?: string) => ['hardware', 'quant', 'export', target] as const,
  capacity: (request: unknown) => ['hardware', 'capacity', request] as const,
  compatibility: (request: unknown) => ['hardware', 'compatibility', request] as const,
}

type Options<T> = Omit<UseQueryOptions<T, Error, T>, 'queryKey' | 'queryFn'>

/* -------------------------------- Projects -------------------------------- */

/** List row: an archived project comes with `include_archived` and is marked. */
export type ProjectListItem = Project & { archived_at?: string | null }

/**
 * Whether the API docs (`/api/docs`) are enabled in this install; `/health` says.
 * Off by default in prod (`API_DOCS_ENABLED`): the link is shown only when it is
 * known to be enabled, so that it does not lead to a 404.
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
 * Archiving does not delete data: the project drops out of lists, is visible
 * with `include_archived` and can be restored. There is deliberately no hard delete.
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

/* ------------------------------- Datasets ---------------------------------- */

/**
 * List row: the server also returns the latest version's summary and the
 * version count. The list page used to fetch a separate version list for
 * every row (26 requests for 25 rows) and used only the first one.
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

/* --------------------------------- Training -------------------------------- */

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
 * Maximum metric points requested per key. The server thins the rest with
 * min/max buckets (peaks/troughs and the last point are kept); a 20k-step
 * run used to return 200k points (20 MB JSON) for 10 keys.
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
 * Protect a checkpoint from retention / remove the protection.
 *
 * The button used to call `api.post` directly: the query was not
 * invalidated, so the badge did not change until a page reload, and errors
 * were not caught. On success the checkpoint list (and the lineage chain of
 * the version page that uses it) is refreshed.
 */
export function useProtectCheckpoint() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: ({ checkpoint, protect }: { checkpoint: Checkpoint; protect: boolean }) =>
      api.post<Checkpoint>(`/v1/checkpoints/${checkpoint.id}/protect`, undefined, { protect }),
    onSuccess: (updated, { checkpoint }) => {
      // The response carries the updated record: the badge changes without waiting for a refetch.
      client.setQueryData<Checkpoint[]>(queryKeys.runCheckpoints(checkpoint.run_id), (rows) =>
        rows?.map((row) => (row.id === updated.id ? { ...row, ...updated } : row)),
      )
      void client.invalidateQueries({ queryKey: queryKeys.runCheckpoints(checkpoint.run_id) })
    },
  })
}

/**
 * Delete a checkpoint (name confirmation: `step-N`). The server rejects, with a
 * reason, a protected checkpoint, the best one, and one that holds the weights of
 * a model version. On success the list and disk info (infra, dashboard, orphan
 * summary) are refreshed.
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
      /** Delete the run's BEST checkpoint too (the server rejects this by default). */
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
 * Warnings on the run's timeline (newest first): time limit risk,
 * auto-resume, disk stop... While the run is going, the SSE `warning` event
 * refreshes the list; it is also polled rarely (in case an event is missed).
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
 * Preview of the `config.json` to be sent to the container.
 *
 * The server builds it with the same function as the REAL run; the JSON
 * shown here is not a sample, it is exactly what will run.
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

/* --------------------------------- Models ---------------------------------- */

/**
 * List row: the server also returns the latest version's summary and the
 * version count. The Models page used to fetch a separate version list for
 * every card (N+1) and silently cut off everything after five.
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
 * SERVER counts for the registry summary cards.
 *
 * The cards used to be counted from the visible 25-row page only: the 26th
 * promoted version or the demo records on the second page never showed up.
 * Each number is taken by reading the total (`total`) with `limit=1`.
 * Demo count = (list total including demo) - (total excluding demo).
 */
export function useRegistryCounts(params: {
  project_id?: Uuid
  status?: string[]
  include_mock: boolean
  /** Total of the list drawn with the same filter (so no extra request is sent). */
  listTotal: number | undefined
}) {
  const base = { project_id: params.project_id, limit: 1 }
  const promoted = useRegistry({
    ...base,
    status: ['promoted'],
    include_mock: params.include_mock,
  })
  // In the view excluding demo, the demo count is 0 by definition; no request is sent.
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
 * Compliance dossier (Annex XI + NIST AI RMF). Measurement and declaration
 * are not mixed; missing items come with their names.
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
      // When the declaration changes, the dossier and the promotion gate change too.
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
      // The dossier of every model trained on this data changes.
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

/** Deletes a version that nothing depends on; the weights stay with the training. */
export function useDeleteModelVersion() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: ({ id, confirmName, reason }: { id: Uuid; confirmName: string; reason?: string }) =>
      api.post<{ model_id: Uuid; version_no: number }>(`/v1/model-versions/${id}/delete`, {
        confirm_name: confirmName,
        reason,
      }),
    onSuccess: (_data, variables) => {
      client.removeQueries({ queryKey: queryKeys.modelVersion(variables.id) })
      void client.invalidateQueries({ queryKey: ['models'] })
      void client.invalidateQueries({ queryKey: ['model'] })
      void client.invalidateQueries({ queryKey: ['registry'] })
      void client.invalidateQueries({ queryKey: ['jobs'] })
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
          /** Whether it works in this install; `false` is rejected when creating a target. */
          available?: boolean
          unavailable_reason?: string | null
        }>
      >('/v1/exports/targets'),
    staleTime: 10 * 60 * 1000,
  })
}

/**
 * Gate for publishing to the Hub. Shows what is missing as soon as the form
 * opens; the user should not find out after typing the repo name and submitting.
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

/* ------------------------------ Evaluation -------------------------------- */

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

/** Cancels the evaluation: at once if queued; if running, the container is stopped. */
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

/** A set's score across versions. A regression is only visible in sequence. */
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

/** "Which examples got worse" — what the average hides. */
export function usePredictionDiff(evalRunId: Uuid | undefined, against: Uuid | null) {
  return useQuery({
    queryKey: ['evaluation-diff', evalRunId ?? '', against ?? ''],
    queryFn: () => api.get<PredictionDiff>(`/v1/evaluation-runs/${evalRunId}/diff`, { against }),
    enabled: Boolean(evalRunId && against),
    retry: false,
  })
}

/**
 * The run's evidence: environment fingerprint and preflight calibration.
 *
 * Answers two questions - "can I reproduce this" and "did the preflight
 * estimate hold". Both were recorded, but in different places, and nobody
 * put them side by side.
 */
export function useRunEvidence(runId: Uuid | undefined, enabled = true) {
  return useQuery({
    queryKey: ['run-evidence', runId ?? ''],
    queryFn: () => api.get<RunEvidence>(`/v1/runs/${runId}/evidence`),
    enabled: Boolean(runId) && enabled,
  })
}

/** One-piece report of a single run. */
export function useRunReport(runId: Uuid | undefined, enabled = true) {
  return useQuery({
    queryKey: ['run-report', runId ?? ''],
    queryFn: () => api.get<RunReport>(`/v1/runs/${runId}/report`),
    enabled: Boolean(runId) && enabled,
  })
}

/* -------------------------------- Labeling --------------------------------- */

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
    // Without the labeling permission (`labeling:annotate`) no request is sent: a 403
    // would both look like "all done" and be written to the audit log as a denial.
    enabled: Boolean(projectId) && enabled,
  })
}

/* --------------------------------- System --------------------------------- */

/**
 * Polling intervals depend on STATE: frequent while jobs run, rare in an
 * idle lab. Every open tab used to poll at fixed intervals (8-15 s), even
 * when nothing was pending.
 */
export const POLL_ACTIVE_MS = 10_000
export const POLL_IDLE_MS = 60_000

/** Is anything running/pending in the infrastructure summary? */
export function infrastructureIsBusy(data: InfrastructureOverview | undefined): boolean {
  if (!data) return false
  // An old server may not return one of the fields: polling must not break.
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
 * GPU cards of the machine that will take the job. The card picker is shown only
 * when there is more than one card (`multi_gpu`); the inventory refreshes with the
 * pulse (15 s).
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

/** Merges two sample arrays by time; drops those outside the window. */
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
    // A dropped job is rare, and the "resume" mutation refreshes the list anyway.
    refetchInterval: POLL_IDLE_MS,
  })
}

/** Frequent while an export is in progress, rare otherwise (same rule as ExportsPage). */
export function activeExportsInterval(query: { state: { data?: Page<ExportJob> } }): number {
  const active = new Set(['queued', 'preparing', 'running'])
  return query.state.data?.items.some((item) => active.has(item.status)) ? 8000 : POLL_IDLE_MS
}

export function useAuditLogs(params: Record<string, unknown> = {}, enabled = true) {
  return useQuery({
    queryKey: queryKeys.auditLogs(params),
    queryFn: () => api.get<Page<AuditLogEntry>>('/v1/audit-logs', params as never),
    // No query for an unauthorized user: it would produce a 403 and a needless denial record.
    enabled,
  })
}

/**
 * Values and counts that fill the filter boxes.
 *
 * The list comes FROM THE SERVER: the UI kept a hand-maintained copy that
 * held half of the actions, and the rest could not be filtered at all.
 */
/**
 * Inspects a Hugging Face repo; does NOT WRITE to the catalog.
 *
 * No weights are downloaded, only `config.json` is read. No record is
 * created until the user approves what they see.
 */
/** Inspects a remote dataset; saves nothing. */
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

// --- Local models (GitHub #4) --------------------------------------------------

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
 * The user list is paginated ON THE SERVER. It used to be called without
 * parameters: the server default returned 50 records, and the 51st user never
 * showed up.
 */
/** Two-factor authentication status of the signed-in user. */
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

/* -------------------------------- Hardware -------------------------------- */

export function useHardwareProfiles() {
  return useQuery({
    queryKey: queryKeys.hardwareProfiles(),
    queryFn: () => api.get<HardwareProfile[]>('/v1/hardware/profiles'),
    // The profile list is fixed in the repo; no need to refetch it during the session.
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

/** Real hardware measurement. Refreshed periodically because its source can change. */
export function useHostMetrics(options?: Options<HostMetricsPayload>) {
  return useQuery({
    queryKey: queryKeys.hardwareMetrics(),
    queryFn: () => api.get<HostMetricsPayload>('/v1/hardware/metrics'),
    refetchInterval: 15_000,
    ...options,
  })
}

/** Profile derived from the measured hardware; returns null without a reliable measurement. */
export function useDetectedHardware() {
  return useQuery({
    queryKey: queryKeys.hardwareDetected(),
    queryFn: () => api.get<HardwareProfile | null>('/v1/hardware/detected'),
    staleTime: 60_000,
  })
}

/**
 * The profile the platform plans jobs with: the measurement, else the installation's
 * configured profile (DEFAULT_HARDWARE_PROFILE), else the fallback assumption.
 */
export function useActiveHardware() {
  return useQuery({
    queryKey: queryKeys.hardwareActive(),
    queryFn: () => api.get<ActiveHardware>('/v1/hardware/active'),
    staleTime: 60_000,
  })
}

export function useCapacity(request: CapacityRequest, enabled = true) {
  return useQuery({
    queryKey: queryKeys.capacity(request),
    queryFn: () => api.post<CapacityResponse>('/v1/hardware/capacity', request),
    enabled,
    // Same input, same output: the calculation is deterministic.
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

/* ---------------------------- Credentials --------------------------------- */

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
      // When the token changes, the preflight result of gated models changes too.
      void client.invalidateQueries({ queryKey: ['base-models'] })
    },
  })
}

/** Asks the service about the saved token; the permission badge is refreshed too. */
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

/* ------------------------- Retrieval evaluation ---------------------------- */

export function useRagCorpora(projectId: Uuid | null | undefined) {
  return useQuery({
    queryKey: queryKeys.ragCorpora(projectId),
    queryFn: () => api.get<Page<RagCorpus>>('/v1/rag/corpora', { project_id: projectId }),
    enabled: Boolean(projectId),
  })
}

/**
 * Chunks at given ranks. The evaluation breakdown shows the text of the chunks
 * a query RETRIEVED and those that are RELEVANT side by side; otherwise only
 * rank numbers remain, and why it missed cannot be seen.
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
 * Live preview of the chunking settings.
 *
 * Difference from `useRagChunksByOrdinal`: that one reads the chunks of a BUILT
 * corpus and is not affected by the form settings. This one runs the settings
 * through the same chunking function on the server and saves nothing.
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
    // The setting boxes change quickly; no request on every keystroke.
    staleTime: 30_000,
    placeholderData: (previous) => previous,
  })
}

export function useRagIndexes(corpusId: Uuid | undefined) {
  return useQuery({
    queryKey: queryKeys.ragIndexes(corpusId ?? ('none' as Uuid)),
    queryFn: () => api.get<RagIndex[]>(`/v1/rag/corpora/${corpusId}/indexes`),
    enabled: Boolean(corpusId),
    // Indexing can take minutes; the status is followed live.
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

/** Chat with documents: live search in the index (the embedding session embeds the query). */
export function useRagSearch() {
  return useMutation({
    mutationFn: ({ indexId, ...body }: { indexId: Uuid } & Record<string, unknown>) =>
      api.post<RagSearchResult>(`/v1/rag/indexes/${indexId}/search`, body),
  })
}

/** Is the answer grounded in the retrieved chunks (same rule as the end-to-end measurement). */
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

/** A queued RAG job stops at once, a running one within a few seconds. */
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

/* ------------------------------ Build/buy ---------------------------------- */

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
    // The eligibility rule is ON THE SERVER; the UI only asks.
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
    // Trials run in order; the table must stay live until the sweep ends.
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

/** Preflight of each trial without creating the sweep; called as the form changes. */
export function useSweepPlan() {
  return useMutation({
    mutationFn: (body: Record<string, unknown>) =>
      api.post<SweepPlan>('/v1/training/sweeps/plan', body),
  })
}

/** Change the ranking metric; trials do not run again. */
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

/** Cancels all pending and running trials of the sweep in one step. */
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
 * Deletes the sweep (name confirmation). Trials that never ran are deleted;
 * trials that ran stay in Trainings as ordinary trainings.
 */
/**
 * `onDeleted` is called BEFORE the cache cleanup: if the selection (`?sweep=`
 * in the address) is not removed first, the removed detail query asks for the
 * deleted sweep again on the next render (404).
 */
export function useDeleteSweep(sweepId: Uuid, { onDeleted }: { onDeleted?: () => void } = {}) {
  const client = useQueryClient()
  return useMutation({
    mutationFn: (body: { confirm_name: string; reason?: string }) =>
      api.post<SweepDeleteResult>(`/v1/training/sweeps/${sweepId}/delete`, body),
    onSuccess: () => {
      onDeleted?.()
      client.removeQueries({ queryKey: ['sweep', sweepId] })
      // Until the list refreshes, the old cached list must not select the deleted
      // sweep again.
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
      // Trials are ORDINARY training jobs; the job list must be refreshed too.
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

/* --------------------------- Decision UI (Phase 4) -------------------------- */

/**
 * Run comparison: a verdict for each metric against the reference. A winner
 * is named only when the interval of the paired (per-sample) difference excludes
 * zero, or, for a metric without per-sample scores, when the confidence
 * intervals do not overlap.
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

/* ------------------------- Lifecycle flows --------------------------------- */
// Missing links of the run -> version -> evaluation -> promotion chain.
// Keys use the same prefix as the existing cache keys, so the related lists
// refresh when a version or an evaluation is created.

/** Fields the server adds to a list row (headline metric, version name). */
export interface EvaluationRunSummary extends EvaluationRun {
  model_name?: string | null
  headline_metric?: { key: string; value: number; lower_is_better: boolean } | null
}

export interface StartEvaluationBody {
  suite_id: Uuid
  model_version_id?: Uuid | null
  checkpoint_id?: Uuid | null
  /** Target an inference session (predictions from the session's endpoint). */
  inference_session_id?: Uuid | null
  /** The judge runs in this session (a ready session serving the set's judge model). */
  judge_session_id?: Uuid | null
  baseline: 'majority' | 'random' | 'previous_version' | 'none'
}

export function useStartEvaluation() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: (body: StartEvaluationBody) => api.post<EvaluationRun>('/v1/evaluation-runs', body),
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: ['evaluation-runs'] })
      // The promotion gate looks at the evaluation.
      void client.invalidateQueries({ queryKey: ['model-version'] })
    },
  })
}

export interface CreateModelVersionBody {
  source_run_id: Uuid
  source_checkpoint_id?: Uuid | null
  /** An existing model; or `model_name` (the server creates it if missing). */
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

/** Versions produced from a run (the server filters by `source_run_id`). */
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
 * The run's ERROR lines. The log endpoint returns the first 500 lines by default;
 * in a long run the error itself falls outside that window. With the level
 * filter, only error lines are requested.
 */
export function useRunErrorLogs(runId: Uuid | undefined, enabled = true) {
  return useQuery({
    queryKey: ['run', runId ?? '', 'logs', 'error'],
    queryFn: () => api.get<LogLine[]>(`/v1/runs/${runId}/logs`, { level: 'ERROR', limit: 5000 }),
    enabled: Boolean(runId) && enabled,
  })
}

/* ------------------- New training form and dataset format ------------------- */

/** All dataset formats: signature, sample row, templates that accept them. */
export function useDatasetFormats() {
  return useQuery({
    queryKey: ['dataset-formats'],
    queryFn: () => api.get<DatasetFormatInfo[]>('/v1/dataset-formats'),
    staleTime: 5 * 60 * 1000,
  })
}

/** Format detection from the first lines of a file; the server saves nothing. */
export function useDetectDatasetFormat() {
  return useMutation({
    mutationFn: (sample: string) =>
      api.post<FormatDetection>('/v1/dataset-formats/detect', {
        sample,
      }),
  })
}

/* ------------------------- Development inference ----------------------------- */

export function useInferenceOptions() {
  return useQuery({
    queryKey: ['inference', 'options'],
    queryFn: () => api.get<InferenceOptions>('/v1/inference/options'),
    staleTime: 15_000,
  })
}

/** Refreshed often while a session is in transition (queued, loading, stopping). */
function sessionRefetch(sessions: InferenceSession[]): number | false {
  if (sessions.some((row) => ['queued', 'starting', 'stopping'].includes(row.status))) return 3000
  // Rarely, for the ready session's remaining time and the liveness check.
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

/** Memory held by sessions; refreshed often while a session is in transition. */
export function useInferenceCapacity(enabled = true) {
  return useQuery({
    queryKey: ['inference', 'capacity'],
    queryFn: () => api.get<InferenceCapacity>('/v1/inference/capacity'),
    enabled,
    refetchInterval: 15_000,
  })
}

/** Prepares a stopped or failed session as a NEW session with the same settings. */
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
 * Deletes the session. The deleting page stays open until the redirect ends:
 * in the meantime the session's detail and log queries are released, or if
 * refreshed they are refetched with a 404. So they are only stopped; they are
 * released when the page closes.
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
      // The chat of the deleted session stored in the tab goes too.
      useInferenceChatStore.getState().forgetSession(id)
      const own = queryKeys.inferenceSession(id)
      const isOwn = (key: readonly unknown[]) => own.every((part, index) => key[index] === part)
      void client.cancelQueries({ queryKey: own })
      // Until the list refreshes, the deleted session must not show.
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

/** Instruction probes in the project (one session if asked); refreshed often while one runs. */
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
