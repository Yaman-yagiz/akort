/**
 * Model yasam dongusu akislarinin saf yardimcilari.
 *
 * Kosu -> versiyon -> degerlendirme -> terfi zincirindeki bilesenlerin
 * (asama rayi, hata karti, diyaloglar, hazirlik listesi) karar mantigi
 * burada durur; bilesenler yalnizca cizer. Boylece kurallar render
 * etmeden test edilir.
 */
import type { TFunction } from 'i18next'
import type { ChartSeries } from '@/components/charts/MetricChart'
import type { EvaluationRunSummary } from '@/hooks/queries'
import { formatDecimal, formatRelative } from '@/lib/format'
import {
  isSystemMetric,
  metricGroup,
  metricLabel,
  stripPrefix,
  type MetricGroup,
} from '@/lib/metrics'
import { gateReasonText } from '@/lib/serverText'
import type {
  Checkpoint,
  EvaluationSuite,
  JobStatus,
  LogLine,
  ModelVersionDetail,
  PromoteGateResult,
} from '@/lib/types'

/* ------------------------------- Asama rayi -------------------------------- */

/**
 * Degerler backend'deki `TrainingStage` enum'undan gelir
 * (`backend/app/models/enums.py`). Iki kardes deger rayda ayri adim
 * degildir: `preparing` (bazi sablonlar model yuklemeden once yayar) model
 * yukleme adimina, `preprocessing` tokenize adimina katlanir.
 */
export const RAIL_STAGES = [
  'queued',
  'loading_model',
  'tokenizing',
  'training',
  'evaluating',
  'saving',
  'done',
] as const

export type RailStage = (typeof RAIL_STAGES)[number]

const STAGE_ALIASES: Record<string, RailStage> = {
  preparing: 'loading_model',
  preprocessing: 'tokenizing',
  // Coklu yuvada bellek defterinde yer bekleyen is henuz model yuklemedi.
  waiting_for_memory: 'queued',
}

export type StepState = 'complete' | 'active' | 'failed' | 'stopped' | 'pending'

export function normalizeStage(stage: string | null | undefined): RailStage | null {
  if (!stage) return null
  if ((RAIL_STAGES as readonly string[]).includes(stage)) return stage as RailStage
  return STAGE_ALIASES[stage] ?? null
}

/** Her adimin durumu: gecildi / etkin / dustu / durdu / bekliyor. */
export function stageStates(stage: string | null | undefined, status: JobStatus): StepState[] {
  if (status === 'completed') return RAIL_STAGES.map(() => 'complete')

  let current = normalizeStage(stage)
  // Is kuyruktan cikti ama konteyner henuz asama yaymadi: hazirlaniyor.
  if (
    status === 'preparing' &&
    (current === null || (current === 'queued' && stage !== 'waiting_for_memory'))
  ) {
    current = 'loading_model'
  }
  if (status === 'queued') current = 'queued'
  // Asama bilinmiyorsa durumdan cikarim: calisiyorsa egitimdedir.
  if (current === null) current = status === 'running' ? 'training' : 'queued'

  const index = RAIL_STAGES.indexOf(current)
  const here: StepState =
    status === 'failed'
      ? 'failed'
      : status === 'cancelled' || status === 'orphaned'
        ? 'stopped'
        : 'active'
  return RAIL_STAGES.map((_, position) =>
    position < index ? 'complete' : position === index ? here : 'pending',
  )
}

/* ------------------------------ Basarisiz kosu ------------------------------ */

/** Rehberi olan hata kodlari; digerleri genel metne duser. */
export const GUIDED_ERROR_CODES = [
  'oom',
  'host_oom',
  'data_error',
  'non_finite_loss',
  'post_processing',
  'runtime',
  'orphaned',
  'infrastructure',
  'validation',
  'disk_full',
] as const

/**
 * Basarisiz olup checkpoint'ten devam edilebilen hata kodlari. Sunucunun
 * mesaji bunlarda "Son checkpoint'ten devam edebilirsiniz" der (zaman asimi,
 * yurutucu hatasi, kosu sirasinda dolan disk); eskiden dugme yalnizca
 * `orphaned` ve `cancelled` islerde vardi.
 */
const RESUMABLE_FAILURES = new Set(['infrastructure', 'disk_full'])

export function canResume(status: string, errorCode: string | null): boolean {
  if (status === 'orphaned' || status === 'cancelled') return true
  return status === 'failed' && errorCode !== null && RESUMABLE_FAILURES.has(errorCode)
}

export function errorGuideKey(errorCode: string | null, status: string): string {
  const code = errorCode ?? (status === 'orphaned' ? 'orphaned' : null)
  return code && (GUIDED_ERROR_CODES as readonly string[]).includes(code) ? code : 'unknown'
}

// Satir basi ve imlec hareketi (ilerleme cubugu bir satiri yeniden cizer);
// bunlardan sonra gelen metin asil satirdir. Renk kodlari yalnizca silinir.
// eslint-disable-next-line no-control-regex
const LINE_BREAKS = /\r|\u001b\[[0-9;]*[A-HJK]/
// eslint-disable-next-line no-control-regex
const ANSI = /\u001b\[[0-9;?]*[A-Za-z]/g

/**
 * Log satirini okunur hale getirir. tqdm ilerleme cubugu ile asil mesaj
 * ayni kayda dusebiliyor (`\r100%|###| 4/4\u001b[A[ERROR] ...`); son bos
 * olmayan parca alinir, ANSI kodlari atilir.
 */
export function cleanLogMessage(message: string): string {
  const parts = message.split(LINE_BREAKS).map((part) => part.replace(ANSI, '').trim())
  return parts.filter(Boolean).pop() ?? ''
}

/**
 * Hata alintisi: hata satirlarinin sonunculari. Hata satiri yoksa
 * (kosturucu seviyeyi yazmadiysa) log ucunun son satirlari. Bos satirlar
 * atilir.
 */
export function errorExcerpt(errorLines: LogLine[], tail: LogLine[], max = 8): LogLine[] {
  const clean = (lines: LogLine[]) =>
    lines
      .map((line) => ({ ...line, message: cleanLogMessage(line.message) }))
      .filter((line) => line.message.length > 0)
  const errors = clean(errorLines)
  if (errors.length > 0) return errors.slice(-max)
  return clean(tail).slice(-max)
}

/* ------------------------------ Degerlendirme ------------------------------- */

export type Baseline = 'majority' | 'random' | 'previous_version' | 'none'

export const BASELINES: Baseline[] = ['majority', 'random', 'previous_version', 'none']

/** Cogunluk/rastgele baseline yalnizca siniflandirmada hesaplanir (sunucu kurali). */
export function supportsClassBaselines(taskType: string | null | undefined): boolean {
  return !taskType || taskType === 'text-classification'
}

/**
 * Onerilen set: modelin gorev tipine uyan gold set, yoksa uyan ilk set.
 * Uyan set yoksa gold set (ya da ilk set) secilir ve uyumsuzluk soylenir.
 */
export function recommendSuite(
  suites: EvaluationSuite[],
  taskType: string | null | undefined,
): EvaluationSuite | undefined {
  const matching = taskType ? suites.filter((suite) => suite.task_type === taskType) : suites
  return (
    matching.find((suite) => suite.is_gold) ??
    matching[0] ??
    suites.find((suite) => suite.is_gold) ??
    suites[0]
  )
}

/** Alan bilincli varsayilan: siniflandirmada cogunluk sinifi, digerlerinde onceki versiyon. */
export function defaultBaseline(suite: EvaluationSuite | undefined): Baseline {
  if (!suite) return 'majority'
  if (!supportsClassBaselines(suite.task_type)) return 'previous_version'
  const configured = suite.metric_config_json?.baseline
  return BASELINES.includes(configured as Baseline) ? (configured as Baseline) : 'majority'
}

/* ------------------------------ Checkpoint --------------------------------- */

/** Silinmemis checkpoint'ler; en iyi basta, sonra adima gore yeniden eskiye. */
export function orderCheckpoints(checkpoints: Checkpoint[]): Checkpoint[] {
  return checkpoints
    .filter((checkpoint) => !checkpoint.deleted_at)
    .sort((a, b) => Number(b.is_best) - Number(a.is_best) || b.step - a.step)
}

/** Konfigurasyondaki erken durdurma sabri; kapaliysa 0. */
export function earlyStoppingPatience(config: Record<string, unknown> | undefined): number {
  const value = Number(config?.early_stopping_patience ?? 0)
  return Number.isFinite(value) && value > 0 ? value : 0
}

/**
 * Tamamlanmis kosu planlanan adimdan once mi bitti (erken durdurma).
 * Eskiden "4 / 30" yaziyor ve nedenini soylemiyordu.
 */
export function stoppedEarly(
  status: string | undefined,
  patience: number,
  currentStep: number,
  totalSteps: number | null,
): boolean {
  return status === 'completed' && patience > 0 && !!totalSteps && currentStep < totalSteps
}

/**
 * Ozetteki deger KAYDEDILEN modelden mi (en iyi checkpoint geri yuklendi) ve
 * hangi adimdan. Erken durdurma acikken egitim sonunda en iyi checkpoint
 * yuklenir; ozet onun olcumudur, grafigin son noktasi ise son adimin.
 * Yalnizca en iyi checkpoint'in kendi olcumu ozetle AYNIYSA soylenir.
 */
export function savedModelStep(
  primary: { key: string; value: number } | null,
  checkpoints: Checkpoint[],
  lastStep: number,
  patience: number,
): number | null {
  if (!primary || patience <= 0) return null
  const best = checkpoints.find((checkpoint) => checkpoint.is_best && !checkpoint.deleted_at)
  if (!best || best.step === lastStep || best.metric_value == null) return null
  const key = (best.metric_key ?? '').replace(/^eval_/, 'eval/')
  if (key !== primary.key) return null
  const tolerance = 1e-4 * Math.max(1, Math.abs(primary.value))
  return Math.abs(best.metric_value - primary.value) <= tolerance ? best.step : null
}

/* -------------------------------- Metrikler -------------------------------- */

export const GROUP_ORDER: MetricGroup[] = ['evaluation', 'training', 'system']

export interface RunSeriesSplit {
  primary: ChartSeries | null
  /** Kalite loss serileri (train/loss, eval/loss); birincil haric. */
  loss: ChartSeries[]
  groups: Record<MetricGroup, ChartSeries[]>
}

export function isLossKey(key: string): boolean {
  return stripPrefix(key)
    .split(/[/_@.-]+/)
    .includes('loss')
}

/**
 * Kosunun serilerini panellere boler (R8a).
 *
 * Eskiden loss ve ogrenme orani disindaki HER sey tek eksende ciziliyordu:
 * `total_flos` (1e12) ile `f1` (0..1) yan yana olunca kalite cizgileri duz
 * gorunuyordu. Birincil metrik (sunucuda belirlenir) ayrilir; sistem
 * sayilari (runtime, *_per_second, flos, epoch, lr) kendi grubuna gider.
 */
export function splitRunSeries(
  series: ChartSeries[],
  primaryKey: string | null | undefined,
): RunSeriesSplit {
  const split: RunSeriesSplit = {
    primary: null,
    loss: [],
    groups: { evaluation: [], training: [], system: [] },
  }
  for (const item of series) {
    if (primaryKey && item.key === primaryKey) {
      split.primary = item
    } else if (isSystemMetric(item.key)) {
      split.groups.system.push(item)
    } else if (isLossKey(item.key)) {
      split.loss.push(item)
    } else {
      split.groups[metricGroup(item.key)].push(item)
    }
  }
  return split
}

/**
 * `eval_loss` ile `eval/loss` AYNI degeri tasiyorsa tek satir kalir.
 * Degerler farkliysa ikisi de kalir: `train_loss` (ozet) ile `train/loss`
 * (son adim) ayni sey degildir ve birini silmek bilgi kaybidir.
 */
export function dedupeMetrics(metrics: Record<string, number>): Array<[string, number]> {
  const seen = new Map<string, number>()
  const out: Array<[string, number]> = []
  for (const [key, value] of Object.entries(metrics)) {
    if (typeof value !== 'number' || Number.isNaN(value)) continue
    const canonical = key.toLowerCase().replace(/^(eval|train|test)_/, '$1/')
    const previous = seen.get(canonical)
    if (previous !== undefined && Math.abs(previous - value) < 1e-12) continue
    seen.set(canonical, value)
    out.push([key, value])
  }
  return out
}

/* --------------------------- Yayina hazirlik (R12) --------------------------- */

/**
 * ok: tamam · todo: yapilmasi gereken · warn: gerekceyle gecilebilir ·
 * blocked: engel · info: bilgi (sayilmaz) · loading: henuz bilinmiyor.
 */
export type ReadinessState = 'ok' | 'todo' | 'warn' | 'blocked' | 'info' | 'loading'

export interface ReadinessItem {
  key: string
  state: ReadinessState
  label: string
  detail?: string
  /** Varsayilan: zorunlu. Istege bagli maddeler sayaca girmez. */
  optional?: boolean
  action?: { label: string; onClick?: () => void; to?: string }
}

/** Sayac: zorunlu maddelerden kac tanesi tamam. */
export function readinessScore(items: ReadinessItem[]): { passed: number; total: number } {
  const counted = items.filter((item) => !item.optional && item.state !== 'info')
  return {
    passed: counted.filter((item) => item.state === 'ok').length,
    total: counted.length,
  }
}

export type VersionAction = 'evaluate' | 'validate' | 'promote' | 'export'

/**
 * Versiyon eylemlerinin yetkisi (RBAC, versiyonun projesinde). `promote`: kural
 * kapaliyken `model:promote`, iki kisi kurali aciksa istek acmak (`model:write`).
 */
export type VersionPermissions = Record<VersionAction, boolean>

/** Hicbir eylem yetkisi yok (izleyici, DEMO versiyon). */
export const NO_VERSION_PERMISSIONS: VersionPermissions = {
  evaluate: false,
  validate: false,
  promote: false,
  export: false,
}

/**
 * Sayfanin TEK birincil eylemi, versiyonun durumuna gore (R12):
 * degerlendirilmemis -> Degerlendir; degerlendirilmis taslak -> Dogrula;
 * dogrulanmis -> Promote; yayinda -> Disa aktar. Eskiden uc esit dugme vardi
 * ve taslakta "Promote et" sunucunun durum makinesine takiliyordu
 * (draft -> promoted gecisi yok).
 */
export function primaryActionFor(
  version: Pick<ModelVersionDetail, 'status' | 'is_mock'>,
  evaluated: boolean,
  can: VersionPermissions,
): VersionAction | null {
  if (version.is_mock || version.status === 'archived') return null
  const action: VersionAction =
    version.status === 'promoted'
      ? 'export'
      : !evaluated
        ? 'evaluate'
        : version.status === 'draft'
          ? 'validate'
          : 'promote'
  // Yetkisi olmayana birincil eylem sunulmaz (sunucu zaten reddederdi).
  return can[action] ? action : null
}

/** Hazirlik listesinin maddeleri: degerlendirme, kapi, dosya, durum, lisans. */
export function readinessItems({
  t,
  version,
  gate,
  gateLoading,
  goldSuiteId,
  evaluations,
  suiteName,
  twoPerson,
  can,
  onEvaluate,
  onValidate,
  onDossier,
  onExport,
}: {
  t: TFunction
  version: ModelVersionDetail
  gate: PromoteGateResult | undefined
  gateLoading: boolean
  goldSuiteId: string | null
  evaluations: EvaluationRunSummary[]
  suiteName: (id: string) => string
  twoPerson: boolean
  can: VersionPermissions
  onEvaluate: () => void
  onValidate: () => void
  onDossier: () => void
  onExport: () => void
}): ReadinessItem[] {
  const items: ReadinessItem[] = []
  const completed = evaluations.filter((item) => item.status === 'completed')
  const gold = goldSuiteId ? completed.find((item) => item.suite_id === goldSuiteId) : undefined
  const pending = evaluations.find((item) => item.status === 'queued' || item.status === 'running')

  // 1) Gold set degerlendirmesi
  if (gold) {
    const headline = gold.headline_metric
      ? `${metricLabel(gold.headline_metric.key)} ${formatDecimal(gold.headline_metric.value, 4)} · `
      : ''
    items.push({
      key: 'evaluation',
      state: 'ok',
      label: t('flows.readiness.goldEvaluated'),
      detail: `${suiteName(gold.suite_id)} · ${headline}${formatRelative(
        gold.finished_at ?? gold.created_at,
      )}`,
    })
  } else if (pending) {
    items.push({
      key: 'evaluation',
      state: 'loading',
      label: t('flows.readiness.evaluationRunning'),
      detail: suiteName(pending.suite_id),
      action: { label: t('flows.readiness.open'), to: `/app/evaluations/${pending.id}` },
    })
  } else if (!gateLoading && !goldSuiteId) {
    items.push({
      key: 'evaluation',
      state: 'warn',
      label: t('flows.readiness.noGold'),
      detail: t('flows.readiness.noGoldHint'),
      action: can.evaluate
        ? { label: t('evaluations.createSuite'), to: '/app/evaluations?newSuite=1' }
        : undefined,
    })
  } else {
    items.push({
      key: 'evaluation',
      state: gateLoading ? 'loading' : 'todo',
      label: t('flows.readiness.goldMissing'),
      detail:
        completed.length > 0
          ? t('flows.readiness.otherEvaluations', { count: completed.length })
          : undefined,
      action:
        can.evaluate && !version.is_mock
          ? { label: t('flows.nextSteps.evaluate'), onClick: onEvaluate }
          : undefined,
    })
  }

  // 2) Terfi kapisi (gold set + kanit birlikte). Yayindaki versiyon kapiyi
  // zaten gecmistir; kapi onu kendisiyle karsilastirir, anlamsizdir.
  if (version.status !== 'promoted') {
    items.push({
      key: 'gate',
      state: !gate ? 'loading' : gate.allowed ? 'ok' : gate.requires_override ? 'warn' : 'blocked',
      label: !gate
        ? t('models.promoteGate')
        : gate.allowed
          ? t('flows.readiness.gateOpen')
          : gate.requires_override
            ? t('flows.readiness.gateOverride')
            : t('flows.readiness.gateBlocked'),
      detail: gate ? gateReasonText(gate) : undefined,
    })
  }

  // 3) Uyum dosyasi (kapinin kanit bolumu)
  const dossier = gate?.dossier
  if (dossier && typeof dossier.complete === 'boolean') {
    items.push({
      key: 'dossier',
      state: dossier.complete ? 'ok' : 'todo',
      label: dossier.complete
        ? t('flows.readiness.dossierComplete')
        : t('flows.readiness.dossierMissing', { count: dossier.missing_items?.length ?? 0 }),
      detail: dossier.complete ? undefined : (dossier.missing_items ?? []).join(', '),
      action: dossier.complete ? undefined : { label: t('dossier.tab'), onClick: onDossier },
    })
  } else if (!version.is_mock) {
    items.push({
      key: 'dossier',
      state: gate ? 'info' : 'loading',
      label: t('dossier.tab'),
      detail: gate ? t('runDetail.notMeasured') : undefined,
    })
  }

  // 4) Durum: terfi yalnizca dogrulanmis versiyondan (sunucu durum makinesi).
  items.push({
    key: 'status',
    state:
      version.status === 'validated' || version.status === 'promoted'
        ? 'ok'
        : version.status === 'archived'
          ? 'blocked'
          : 'todo',
    label:
      version.status === 'draft'
        ? t('flows.readiness.draft')
        : t('flows.readiness.status', {
            status: t(`models.statuses.${version.status}` as never),
          }),
    detail: version.status === 'draft' ? t('flows.version.draftHint') : undefined,
    action:
      version.status === 'draft' && can.validate
        ? { label: t('flows.version.validate'), onClick: onValidate }
        : undefined,
  })

  // 5) Lisans
  items.push({
    key: 'license',
    state: version.base_model_license ? 'ok' : 'warn',
    label: version.base_model_license
      ? t('flows.readiness.license', { license: version.base_model_license })
      : t('models.licenseMissing'),
  })

  // 6) Disa aktarim (istege bagli)
  items.push({
    key: 'exports',
    optional: true,
    state: version.export_count > 0 ? 'ok' : 'todo',
    label:
      version.export_count > 0
        ? t('flows.readiness.exports', { count: version.export_count })
        : t('flows.readiness.noExports'),
    action:
      version.export_count === 0 && can.export
        ? { label: t('exports.create'), onClick: onExport }
        : undefined,
  })

  // 7) Iki kisi kurali (bilgi)
  if (twoPerson) {
    items.push({
      key: 'approval',
      state: 'info',
      label: t('enterprise.approvals.ruleTitle'),
      detail: t('flows.readiness.twoPerson'),
    })
  }
  return items
}
