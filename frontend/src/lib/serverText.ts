/**
 * Builds the EXPLANATION sentences produced by the server in the UI language.
 *
 * Why it exists: error codes were translated into both languages via
 * `errors.*`, but the server's preflight issues, judge validity checks,
 * hardware profile notes and capacity blockers arrived as ASCII Turkish
 * sentences. They showed up in Turkish in the English UI and without
 * diacritics in the Turkish UI; the numbers they contained ("%87.5", "0.5714")
 * were also written regardless of language.
 *
 * Contract: next to each sentence the server puts a stable `code` and the
 * numbers/names needed to build the sentence (`detail` or `params`); the old
 * `message` field STAYS as the ASCII Turkish fallback. The UI builds the text
 * from the `<namespace>.<code>` key. If the key is missing or one of the
 * translation's placeholders cannot be filled, the server's text is shown:
 * an untranslated but correct sentence is better than a half sentence.
 *
 * Numbers are formatted by the SUFFIX of the parameter name (one rule, the
 * same for every namespace):
 *   - `*_mb`       -> memory (`formatVram`: "7,5 GB" / "850 MB")
 *   - `*_percent`  -> percentage in the 0-100 range ("%87,5" / "87.5%")
 *   - `*_fraction` -> ratio in the 0-1 range, shown as a percentage
 *   - `*_delta`    -> signed number ("+0,12")
 *   - `*_seconds`  -> duration (`formatDuration`: "51 sn" / "51 sec")
 *   - `*_flops`    -> scientific notation ("3.289e+13", the server's `:.3e`)
 *   - `*_date`     -> ISO date string, by language (`formatDate`)
 *   - other numbers -> `formatNumber` (at most 3 decimals)
 * `variant` is not a placeholder: as the i18next `context` it selects a
 * different sentence for the same code (`<code>_<variant>`).
 */
import i18n from '@/i18n'
import {
  formatDate,
  formatDuration,
  formatNumber,
  formatPercent,
  formatPercentPoints,
  formatVram,
} from '@/lib/format'
import type { CodedPart, JobFailure } from '@/lib/types'

/** A coded explanation from the server. */
export interface ServerMessage {
  code?: string | null
  /** The server's ASCII Turkish text; shown if the translation cannot be built. */
  message?: string | null
  /** Numbers and names needed to build the sentence. */
  detail?: Record<string, unknown> | null
}

/** i18next's own options; server fields must not clash with them. */
const RESERVED_OPTIONS = new Set([
  'count',
  'context',
  'defaultValue',
  'lng',
  'lngs',
  'ns',
  'ordinal',
  'replace',
  'returnObjects',
  'interpolation',
  'variant',
])

const PLACEHOLDER = /\{\{\s*[\w.]+\s*\}\}/

/** No decimals for an integer, otherwise one decimal (%38 / %37,5). */
function percentDigits(points: number): number {
  return Math.abs(points - Math.round(points)) < 1e-9 ? 0 : 1
}

function formatParam(name: string, value: unknown): string | null {
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) return null
    if (name.endsWith('_mb')) return formatVram(value)
    if (name.endsWith('_percent')) return formatPercentPoints(value, percentDigits(value))
    if (name.endsWith('_fraction')) return formatPercent(value, percentDigits(value * 100))
    if (name.endsWith('_delta')) return `${value > 0 ? '+' : ''}${formatNumber(value)}`
    if (name.endsWith('_seconds')) return formatDuration(value)
    if (name.endsWith('_flops')) return value.toExponential(3)
    return formatNumber(value)
  }
  if (typeof value === 'string') return name.endsWith('_date') ? formatDate(value) : value
  if (
    Array.isArray(value) &&
    value.every((item) => typeof item === 'string' || typeof item === 'number')
  ) {
    return value
      .map((item) => (typeof item === 'number' ? formatNumber(item) : String(item)))
      .join(', ')
  }
  return null
}

/** Formatted values from `detail` that fill the translation's placeholders. */
export function serverParams(detail: Record<string, unknown> | null | undefined) {
  const values: Record<string, string> = {}
  for (const [name, value] of Object.entries(detail ?? {})) {
    if (RESERVED_OPTIONS.has(name)) continue
    const formatted = formatParam(name, value)
    if (formatted !== null) values[name] = formatted
  }
  return values
}

/**
 * The `<namespace>.<code>` translation; null if it cannot be built.
 *
 * Several namespaces are tried in order (preflight: `preflight`, then the API
 * error translation of the same code, `errors`).
 */
export function translateCode(
  namespaces: string[],
  code: string | null | undefined,
  detail?: Record<string, unknown> | null,
  overrides: Record<string, string> = {},
): string | null {
  if (!code) return null
  const variant = typeof detail?.variant === 'string' ? detail.variant : undefined
  for (const namespace of namespaces) {
    const key = `${namespace}.${code}`
    if (!i18n.exists(key)) continue
    const text = String(
      i18n.t(key as never, { ...serverParams(detail), ...overrides, context: variant } as never),
    )
    return PLACEHOLDER.test(text) ? null : text
  }
  return null
}

/** Coded server text in the UI language; the server's own text if it cannot be built. */
export function serverText(namespaces: string[], item: ServerMessage): string {
  return translateCode(namespaces, item.code, item.detail) ?? item.message ?? item.code ?? ''
}

/* ------------------------------- Preflight -------------------------------- */

/**
 * Preflight issue. Quota and "start from the previous version" issues carry
 * API error codes; their translations are in `errors.*`.
 */
export function issueText(issue: ServerMessage): string {
  return serverText(['preflight', 'errors'], issue)
}

/** Concrete suggestion of the VRAM estimate (`{code, message, value}`). */
export function vramSuggestionText(suggestion: {
  code: string
  message: string
  value?: unknown
}): string {
  return serverText(['vramSuggestion'], {
    code: suggestion.code,
    message: suggestion.message,
    detail: { value: suggestion.value },
  })
}

/**
 * Comparison of the preflight VRAM estimate with the measurement
 * (`vram.calibration_report`).
 *
 * The server writes `reason` and `note` as uncoded ASCII Turkish sentences;
 * but the fields that SELECT the sentence are structured (`estimated_mb`,
 * `within_tolerance`, `direction`). The code is derived from the same fields;
 * if none match, the server's sentence is shown. The number of branches on the
 * server is pinned in `test_server_text_contract.py`.
 */
export function calibrationReason(vram: {
  estimated_mb: number | null
  reason?: string
}): string | undefined {
  if (!vram.reason) return undefined
  const code = vram.estimated_mb === null ? 'no_estimate' : 'peak_unmeasured'
  return translateCode(['vramCalibration'], code) ?? vram.reason
}

export function calibrationNote(vram: {
  within_tolerance?: boolean
  direction?: string
  note?: string
}): string | undefined {
  if (!vram.note) return undefined
  const code = vram.within_tolerance ? 'within_tolerance' : vram.direction
  return translateCode(['vramCalibration'], code) ?? vram.note
}

/* ---------------------------------- Judge ---------------------------------- */

/** Coded judge note: `{code, params}`. */
export interface JudgeNote {
  code: string
  params?: Record<string, unknown>
}

/**
 * Verbal meaning of kappa. The server (`agreement.interpret`) sends an ASCII
 * Turkish label ("iyi", "yok denecek kadar az"); the label set is fixed and
 * translated under `judgeCheck.kappa.*`.
 */
export function kappaLabel(interpretation: string | null | undefined): string {
  if (!interpretation) return '—'
  const key = `judgeCheck.kappa.${interpretation.trim().replace(/\s+/g, '_')}`
  return i18n.exists(key) ? String(i18n.t(key as never)) : interpretation
}

function judgeParams(params: Record<string, unknown> | undefined): Record<string, string> {
  const interpretation = params?.interpretation
  return typeof interpretation === 'string' ? { interpretation: kappaLabel(interpretation) } : {}
}

/** A single judge note (position warning, check rationale); null if it cannot be built. */
export function judgeNoteText(note: JudgeNote | null | undefined): string | null {
  if (!note) return null
  return translateCode(['judgeCheck'], note.code, note.params, judgeParams(note.params))
}

/**
 * Rationale of a judge validity check.
 *
 * A check with several rationales (`parts`) builds each rationale separately;
 * if even one cannot be built, the server's whole sentence is shown - a half
 * rationale is no better than a verdict without a rationale.
 */
export function judgeCheckText(check: {
  detail: string
  code?: string | null
  params?: Record<string, unknown>
  parts?: JudgeNote[]
}): string {
  if (check.parts?.length) {
    const texts = check.parts.map((part) => judgeNoteText(part))
    return texts.every((text): text is string => text !== null) ? texts.join(' ') : check.detail
  }
  if (!check.code) return check.detail
  return judgeNoteText({ code: check.code, params: check.params }) ?? check.detail
}

/* -------------------------------- Hardware -------------------------------- */

/** Hardware profile notes. Without `note_items` (old server), plain texts. */
export function hardwareNotes(profile: {
  notes?: string[] | null
  note_items?: ServerMessage[] | null
}): string[] {
  if (profile.note_items?.length) {
    return profile.note_items.map((note) => {
      // A note may carry a catalogue card's name; the name is built in the UI language.
      const key = typeof note.detail?.profile === 'string' ? note.detail.profile : null
      const overrides: Record<string, string> = key
        ? {
            profile_name: hardwareProfileName({
              key,
              name: String(note.detail?.profile_name ?? key),
            }),
          }
        : {}
      return (
        translateCode(['hardwareNote'], note.code, note.detail, overrides) ??
        note.message ??
        note.code ??
        ''
      )
    })
  }
  return profile.notes ?? []
}

/**
 * The hardware profile's name in the UI language. Server names are ASCII
 * Turkish ("Yalnizca CPU", "128 GB birlesik"); without a translation, the
 * server's name.
 */
export function hardwareProfileName(profile: { key?: string | null; name: string }): string {
  const key = profile.key ? `hardware.profileNames.${profile.key}` : null
  return key && i18n.exists(key) ? String(i18n.t(key as never)) : profile.name
}

/**
 * Name or description of a quantization catalogue row in the UI language
 * (`hardware.quantization.catalog.<catalog>.<key>.<field>`); without a
 * translation, the server's ASCII Turkish text.
 */
export function quantizationText(
  catalog: 'training' | 'export',
  spec: { key: string; name: string; description: string },
  field: 'name' | 'description',
): string {
  const key = `hardware.quantization.catalog.${catalog}.${spec.key}.${field}`
  return i18n.exists(key) ? String(i18n.t(key as never)) : spec[field]
}

/** Quality LOSS on a training row, QUALITY level on an export row. */
export function quantizationLevel(kind: 'loss' | 'quality', level: string | null | undefined) {
  if (!level) return '—'
  const key = `hardware.quantization.${kind === 'loss' ? 'lossLevels' : 'qualityLevels'}.${level}`
  return i18n.exists(key) ? String(i18n.t(key as never)) : level
}

/** Blocker or warning of the capacity calculation. */
export function capacityBlockerText(blocker: ServerMessage): string {
  return serverText(['capacityBlocker'], blocker)
}

/* -------------------------------- Evidence -------------------------------- */

/**
 * Metric definition code. The evidence block is STORED when the evaluation
 * finishes; for old blocks without the code, the server's rule
 * (`evidence.spec_code`) is repeated here: the full key, or `recall@5` ->
 * `recall_at_k`.
 */
export function evidenceSpecCode(line: { key: string; denominator_code?: string | null }) {
  if (line.denominator_code) return line.denominator_code
  const prefix = line.key.match(/^([a-z_]+)@/)
  return prefix ? `${prefix[1]}_at_k` : line.key
}

/** The metric's denominator / definition, in the UI language. */
export function evidenceDenominator(line: {
  key: string
  denominator: string | null
  denominator_code?: string | null
}): string | null {
  if (!line.denominator) return null
  return translateCode(['evidenceSpec'], evidenceSpecCode(line)) ?? line.denominator
}

/* ----------------------------- Coded sentences ----------------------------- */

/**
 * Builds a list of coded sentences (`[{code, params}]`) in the UI language.
 *
 * If even one sentence cannot be built (missing key, missing number), the
 * server's whole text is shown: a half rationale is worse than an untranslated
 * but complete one. Also the server text if the list is empty: e.g. a person's
 * declaration in the compliance dossier (not translated).
 */
export function codedPartsText(
  namespace: string,
  parts: CodedPart[] | null | undefined,
  fallback: string,
): string {
  if (!parts?.length) return fallback
  const texts = parts.map((part) => translateCode([namespace], part.code, part.params))
  return texts.every((text): text is string => text !== null) ? texts.join(' ') : fallback
}

/* ------------------------------ Job failures ------------------------------- */

/**
 * Summary sentence of a failed job (training, evaluation, export,
 * retrieval). The server gives the summary in `failure.code` and the container
 * output SEPARATELY in `failure.output`; the summary is built here, the output
 * is not translated. Without `failure` (old server), `error_message` is shown
 * as is.
 */
export function failureSummary(
  failure: JobFailure | null | undefined,
  errorMessage?: string | null,
): string {
  if (!failure) return errorMessage ?? ''
  return serverText(['jobFailure'], failure)
}

/** Raw output to show SEPARATELY from the summary; absent on an old server. */
export function failureOutput(failure: JobFailure | null | undefined): string | null {
  return failure?.output?.trim() || null
}

/* --------------------------- Compliance dossier ---------------------------- */

/**
 * Item id or NIST subcategory -> i18n key part:
 * `2c-bias` -> `2c_bias`, `MEASURE 2.11` -> `measure_2_11`.
 * The rule is repeated in `test_server_text_contract.py`.
 */
export function dossierKey(id: string): string {
  return id.replace(/[^A-Za-z0-9]+/g, '_').toLowerCase()
}

function dossierText(key: string, fallback: string): string {
  const full = `dossierText.${key}`
  return i18n.exists(full) ? String(i18n.t(full as never)) : fallback
}

/** Title and requirement of an Annex XI item, in the UI language. */
export function dossierItemTitle(item: { id: string; title: string }): string {
  return dossierText(`title_${dossierKey(item.id)}`, item.title)
}

export function dossierRequirement(item: { id: string; requirement: string }): string {
  return dossierText(`requirement_${dossierKey(item.id)}`, item.requirement)
}

/** The item's summary: from coded sentences; if empty (a person's declaration), the server text. */
export function dossierSummaryText(item: { summary: string; summary_parts?: CodedPart[] }) {
  return codedPartsText('dossierSummary', item.summary_parts, item.summary)
}

/** Topic and out-of-scope note of a NIST AI RMF row. */
export function nistTopic(entry: { subcategory: string; topic: string }): string {
  return dossierText(`topic_${dossierKey(entry.subcategory)}`, entry.topic)
}

export function nistNote(entry: { subcategory: string; note: string | null }): string | null {
  if (!entry.note) return null
  return dossierText(`note_${dossierKey(entry.subcategory)}`, entry.note)
}

/** The dossier's legal notice; the server text is fixed, the translation is in i18n. */
export function dossierDisclaimer(serverDisclaimer: string): string {
  return dossierText('disclaimer', serverDisclaimer)
}

/** Rationale of the promotion gate (`reason_parts`); `reason` on an old server. */
export function gateReasonText(gate: { reason: string; reason_parts?: CodedPart[] }): string {
  return codedPartsText('promoteGate', gate.reason_parts, gate.reason)
}

/* ---------------------------- Declaration form ----------------------------- */

/** Type of the declaration form: question texts are `questionText.<form>.<key>`. */
export type QuestionnaireKind = 'datasheet' | 'declarations'

/** The question's text in the UI language; the server's text if there is no key. */
export function questionText(
  kind: QuestionnaireKind,
  question: { key: string; question: string },
): string {
  const key = `questionText.${kind}.${question.key}`
  return i18n.exists(key) ? String(i18n.t(key as never)) : question.question
}

/** Title of the question section (`section_key`); `section` on an old server. */
export function sectionText(question: { section: string; section_key?: string }): string {
  if (!question.section_key) return question.section
  const key = `questionText.sections.${question.section_key}`
  return i18n.exists(key) ? String(i18n.t(key as never)) : question.section
}

/* ------------------------ Other fixed server texts ------------------------- */

/** Blocker or warning for publishing to the Hub (`{code, message, detail}`). */
export function hubBlockerText(blocker: ServerMessage): string {
  return serverText(['hubBlocker'], blocker)
}

/**
 * Description of an API token scope. The scope key is stable
 * (`datasets:write`); since i18next treats `:` as the namespace separator, the
 * key is looked up as `datasets_write`.
 */
export function tokenScopeText(scope: { key: string; description: string }): string {
  return (
    translateCode(['tokenScope'], scope.key.replace(/[^A-Za-z0-9]+/g, '_')) ?? scope.description
  )
}

/**
 * The project domain's evaluation display note (accuracy is not emphasised in
 * cybersecurity...). The note is STORED when the evaluation finishes; for old
 * results without a `code`, the code is derived from the primary metric with
 * the server's rule (`test_server_text_contract.py` pins both branches).
 */
export function displayPolicyNote(policy: {
  code?: string
  primary_metric?: string
  note?: string
}): string | undefined {
  if (!policy.note) return undefined
  const legacy: Record<string, string> = { pr_auc: 'cybersecurity', recall: 'health' }
  const code = policy.code ?? (policy.primary_metric ? legacy[policy.primary_metric] : undefined)
  return translateCode(['displayPolicy'], code) ?? policy.note
}

/* ---------------------------- Training preview ---------------------------- */

/**
 * The preview's network rule, environment variable note and general notes
 * (`runPreviewText.<code>`). The server text for an old response without the code.
 */
export function runPreviewText(item: ServerMessage): string {
  return serverText(['runPreviewText'], item)
}

/** Meaning of the container exit code (`runPreviewText.exit_<code>`). */
export function exitCodeText(code: string, fallback: string): string {
  return translateCode(['runPreviewText'], `exit_${code}`) ?? fallback
}
