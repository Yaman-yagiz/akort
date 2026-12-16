/**
 * Sunucunun urettigi ACIKLAMA cumlelerini arayuz dilinde kurar.
 *
 * Neden var: hata kodlari `errors.*` ile iki dile cevriliyordu ama
 * sunucunun on-ucus sorunlari, yargic gecerlilik kontrolleri, donanim
 * profili notlari ve kapasite engelleri ASCII Turkce cumle olarak
 * geliyordu. Ingilizce arayuzde Turkce, Turkce arayuzde aksansiz
 * gorunuyorlardi; icerdikleri sayilar da ("%87.5", "0.5714") dilden
 * bagimsiz yaziliyordu.
 *
 * Sozlesme: sunucu her cumlenin yanina kararli bir `code` ve cumleyi
 * kurmaya yeten sayilari/adlari (`detail` ya da `params`) koyar; eski
 * `message` alani ASCII Turkce yedek olarak KALIR. Arayuz metni
 * `<ad alani>.<kod>` anahtarindan kurar. Anahtar yoksa ya da cevirinin
 * bir yer tutucusu doldurulamadiysa sunucunun metni gosterilir: yarim
 * cumle gostermektense cevrilmemis ama dogru cumle gostermek iyidir.
 *
 * Sayilar parametre ADININ sonekine gore bicimlenir (tek kural, her ad
 * alani icin ayni):
 *   - `*_mb`       -> bellek (`formatVram`: "7,5 GB" / "850 MB")
 *   - `*_percent`  -> 0-100 araligindaki yuzde ("%87,5" / "87.5%")
 *   - `*_fraction` -> 0-1 araligindaki oran, yuzde olarak
 *   - `*_delta`    -> isaretli sayi ("+0,12")
 *   - `*_seconds`  -> sure (`formatDuration`: "51 sn" / "51 sec")
 *   - `*_flops`    -> bilimsel gosterim ("3.289e+13", sunucudaki `:.3e`)
 *   - `*_date`     -> ISO tarih dizesi, dile gore (`formatDate`)
 *   - diger sayilar -> `formatNumber` (en fazla 3 ondalik)
 * `variant` bir yer tutucu degildir: i18next `context`i olarak ayni kodun
 * farkli cumlesini secer (`<kod>_<variant>`).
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

/** Sunucudan gelen, kodlu bir aciklama. */
export interface ServerMessage {
  code?: string | null
  /** Sunucunun ASCII Turkce metni; ceviri kurulamazsa gosterilir. */
  message?: string | null
  /** Cumleyi kurmaya yeten sayilar ve adlar. */
  detail?: Record<string, unknown> | null
}

/** i18next'in kendi secenekleri; sunucu alanlari bunlarla carpismasin. */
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

/** Tam sayiysa ondaliksiz, degilse tek ondalikla (%38 / %37,5). */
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

/** `detail` icinden cevirinin yer tutucularini dolduracak, bicimlenmis degerler. */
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
 * `<ad alani>.<kod>` cevirisi; kurulamazsa null.
 *
 * Birden fazla ad alani sirayla denenir (on-ucus: `preflight`, sonra ayni
 * kodun API hatasi cevirisi `errors`).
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

/** Kodlu sunucu metni arayuz dilinde; kurulamazsa sunucunun kendi metni. */
export function serverText(namespaces: string[], item: ServerMessage): string {
  return translateCode(namespaces, item.code, item.detail) ?? item.message ?? item.code ?? ''
}

/* --------------------------------- On-ucus -------------------------------- */

/**
 * On-ucus sorunu. Kota ve "onceki versiyondan basla" sorunlari API
 * hatalarinin kodunu tasir; onlarin cevirisi `errors.*`'tadir.
 */
export function issueText(issue: ServerMessage): string {
  return serverText(['preflight', 'errors'], issue)
}

/** VRAM tahmininin somut onerisi (`{code, message, value}`). */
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
 * On-ucus VRAM tahmininin olcumle karsilastirmasi (`vram.calibration_report`).
 *
 * Sunucu `reason` ve `note`u kodsuz ASCII Turkce cumle olarak yazar; ama
 * cumleyi SECEN alanlar yapisaldir (`estimated_mb`, `within_tolerance`,
 * `direction`). Kod ayni alanlardan cikarilir; hicbiri eslesmezse sunucunun
 * cumlesi gosterilir. Sunucudaki dal sayisi
 * `test_server_text_contract.py`'de sabitlenir.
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

/* ------------------------------ Yargic (judge) ----------------------------- */

/** Kodlu yargic notu: `{code, params}`. */
export interface JudgeNote {
  code: string
  params?: Record<string, unknown>
}

/**
 * Kappa'nin sozel karsiligi. Sunucu (`agreement.interpret`) ASCII Turkce
 * bir etiket gonderir ("iyi", "yok denecek kadar az"); etiket kumesi
 * sabittir ve `judgeCheck.kappa.*` altinda cevrilir.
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

/** Tek bir yargic notu (pozisyon uyarisi, kontrol gerekcesi); kurulamazsa null. */
export function judgeNoteText(note: JudgeNote | null | undefined): string | null {
  if (!note) return null
  return translateCode(['judgeCheck'], note.code, note.params, judgeParams(note.params))
}

/**
 * Yargic gecerlilik kontrolunun gerekcesi.
 *
 * Birden fazla gerekceli kontrol (`parts`) her gerekceyi ayri kurar;
 * biri bile kurulamazsa sunucunun butun cumlesi gosterilir - yarim
 * gerekce, gerekcesiz hukumden iyi degildir.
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

/* --------------------------------- Donanim -------------------------------- */

/** Donanim profili notlari. `note_items` yoksa (eski sunucu) duz metinler. */
export function hardwareNotes(profile: {
  notes?: string[] | null
  note_items?: ServerMessage[] | null
}): string[] {
  if (profile.note_items?.length) {
    return profile.note_items.map((note) => {
      // Not, katalogdaki kartin adini tasiyabilir; ad arayuz dilinde kurulur.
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
 * Donanim profilinin adi arayuz dilinde. Sunucu adlari ASCII Turkcedir
 * ("Yalnizca CPU", "128 GB birlesik"); karsiligi yoksa sunucunun adi.
 */
export function hardwareProfileName(profile: { key?: string | null; name: string }): string {
  const key = profile.key ? `hardware.profileNames.${profile.key}` : null
  return key && i18n.exists(key) ? String(i18n.t(key as never)) : profile.name
}

/**
 * Quantization katalogu satirinin adi ya da aciklamasi arayuz dilinde
 * (`hardware.quantization.catalog.<katalog>.<anahtar>.<alan>`); karsiligi
 * yoksa sunucunun ASCII Turkce metni.
 */
export function quantizationText(
  catalog: 'training' | 'export',
  spec: { key: string; name: string; description: string },
  field: 'name' | 'description',
): string {
  const key = `hardware.quantization.catalog.${catalog}.${spec.key}.${field}`
  return i18n.exists(key) ? String(i18n.t(key as never)) : spec[field]
}

/** Egitim satirinda kalite KAYBI, disa aktarim satirinda KALITE duzeyi. */
export function quantizationLevel(kind: 'loss' | 'quality', level: string | null | undefined) {
  if (!level) return '—'
  const key = `hardware.quantization.${kind === 'loss' ? 'lossLevels' : 'qualityLevels'}.${level}`
  return i18n.exists(key) ? String(i18n.t(key as never)) : level
}

/** Kapasite hesabinin engeli ya da uyarisi. */
export function capacityBlockerText(blocker: ServerMessage): string {
  return serverText(['capacityBlocker'], blocker)
}

/* ---------------------------------- Kanit --------------------------------- */

/**
 * Metrik tanimi kodu. Kanit blogu degerlendirme bitince SAKLANIR; kodu
 * tasimayan eski bloklarda sunucudaki kural (`evidence.spec_code`) burada
 * tekrarlanir: tam anahtar ya da `recall@5` -> `recall_at_k`.
 */
export function evidenceSpecCode(line: { key: string; denominator_code?: string | null }) {
  if (line.denominator_code) return line.denominator_code
  const prefix = line.key.match(/^([a-z_]+)@/)
  return prefix ? `${prefix[1]}_at_k` : line.key
}

/** Metrigin paydasi / tanimi, arayuz dilinde. */
export function evidenceDenominator(line: {
  key: string
  denominator: string | null
  denominator_code?: string | null
}): string | null {
  if (!line.denominator) return null
  return translateCode(['evidenceSpec'], evidenceSpecCode(line)) ?? line.denominator
}

/* ------------------------------ Kodlu cumleler ----------------------------- */

/**
 * Kodlu cumle listesini (`[{code, params}]`) arayuz dilinde kurar.
 *
 * Cumlelerden biri bile kurulamazsa (anahtar yok, sayi eksik) sunucunun
 * butun metni gosterilir: yarim gerekce, cevrilmemis ama tam gerekceden
 * kotudur. Liste bossa da sunucu metni: ornegin uyum dosyasinda bir
 * insanin beyani (cevrilmez).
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

/* ------------------------------- Is hatalari ------------------------------- */

/**
 * Basarisiz isin ozet cumlesi (egitim, degerlendirme, disa aktarim,
 * retrieval). Sunucu ozeti `failure.code`la, konteyner ciktisini
 * `failure.output`ta AYRI verir; ozet burada kurulur, cikti cevrilmez.
 * `failure` yoksa (eski sunucu) `error_message` oldugu gibi gosterilir.
 */
export function failureSummary(
  failure: JobFailure | null | undefined,
  errorMessage?: string | null,
): string {
  if (!failure) return errorMessage ?? ''
  return serverText(['jobFailure'], failure)
}

/** Ozetten AYRI gosterilecek ham cikti; eski sunucuda yok. */
export function failureOutput(failure: JobFailure | null | undefined): string | null {
  return failure?.output?.trim() || null
}

/* ------------------------------ Uyum dosyasi ------------------------------- */

/**
 * Madde kimligi ya da NIST alt kategorisi -> i18n anahtari parcasi:
 * `2c-bias` -> `2c_bias`, `MEASURE 2.11` -> `measure_2_11`.
 * Kural `test_server_text_contract.py`'de tekrarlanir.
 */
export function dossierKey(id: string): string {
  return id.replace(/[^A-Za-z0-9]+/g, '_').toLowerCase()
}

function dossierText(key: string, fallback: string): string {
  const full = `dossierText.${key}`
  return i18n.exists(full) ? String(i18n.t(full as never)) : fallback
}

/** Ek XI maddesinin basligi ve gerekliligi, arayuz dilinde. */
export function dossierItemTitle(item: { id: string; title: string }): string {
  return dossierText(`title_${dossierKey(item.id)}`, item.title)
}

export function dossierRequirement(item: { id: string; requirement: string }): string {
  return dossierText(`requirement_${dossierKey(item.id)}`, item.requirement)
}

/** Maddenin ozeti: kodlu cumlelerden; bos ise (insan beyani) sunucunun metni. */
export function dossierSummaryText(item: { summary: string; summary_parts?: CodedPart[] }) {
  return codedPartsText('dossierSummary', item.summary_parts, item.summary)
}

/** NIST AI RMF satirinin konusu ve kapsam disi notu. */
export function nistTopic(entry: { subcategory: string; topic: string }): string {
  return dossierText(`topic_${dossierKey(entry.subcategory)}`, entry.topic)
}

export function nistNote(entry: { subcategory: string; note: string | null }): string | null {
  if (!entry.note) return null
  return dossierText(`note_${dossierKey(entry.subcategory)}`, entry.note)
}

/** Dosyanin hukuki uyarisi; sunucu metni sabittir, ceviri i18n'de. */
export function dossierDisclaimer(serverDisclaimer: string): string {
  return dossierText('disclaimer', serverDisclaimer)
}

/** Terfi kapisinin gerekcesi (`reason_parts`); eski sunucuda `reason`. */
export function gateReasonText(gate: { reason: string; reason_parts?: CodedPart[] }): string {
  return codedPartsText('promoteGate', gate.reason_parts, gate.reason)
}

/* ------------------------------- Beyan formu ------------------------------- */

/** Beyan formunun turu: soru metinleri `questionText.<form>.<anahtar>`. */
export type QuestionnaireKind = 'datasheet' | 'declarations'

/** Sorunun metni, arayuz dilinde; anahtar yoksa sunucunun metni. */
export function questionText(
  kind: QuestionnaireKind,
  question: { key: string; question: string },
): string {
  const key = `questionText.${kind}.${question.key}`
  return i18n.exists(key) ? String(i18n.t(key as never)) : question.question
}

/** Soru bolumunun basligi (`section_key`); eski sunucuda `section`. */
export function sectionText(question: { section: string; section_key?: string }): string {
  if (!question.section_key) return question.section
  const key = `questionText.sections.${question.section_key}`
  return i18n.exists(key) ? String(i18n.t(key as never)) : question.section
}

/* ------------------------- Diger sabit sunucu metinleri -------------------- */

/** Hub'a yayin engeli ya da uyarisi (`{code, message, detail}`). */
export function hubBlockerText(blocker: ServerMessage): string {
  return serverText(['hubBlocker'], blocker)
}

/**
 * API token kapsaminin aciklamasi. Kapsam anahtari kararlidir
 * (`datasets:write`); i18next `:`i ad alani ayiricisi saydigi icin anahtar
 * `datasets_write` olarak aranir.
 */
export function tokenScopeText(scope: { key: string; description: string }): string {
  return (
    translateCode(['tokenScope'], scope.key.replace(/[^A-Za-z0-9]+/g, '_')) ?? scope.description
  )
}

/**
 * Proje alaninin degerlendirme gosterim notu (siber guvenlikte accuracy
 * vurgulanmaz...). Not degerlendirme bitince SAKLANIR; `code` tasimayan eski
 * sonuclarda kod, sunucudaki kuralla birincil metrikten cikarilir
 * (`test_server_text_contract.py` iki dali sabitler).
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

/* --------------------------- Egitim onizlemesi ---------------------------- */

/**
 * Onizlemenin ag kurali, ortam degiskeni notu ve genel notlari
 * (`runPreviewText.<kod>`). Kodu tasimayan eski yanitta sunucu metni.
 */
export function runPreviewText(item: ServerMessage): string {
  return serverText(['runPreviewText'], item)
}

/** Konteyner cikis kodunun anlami (`runPreviewText.exit_<kod>`). */
export function exitCodeText(code: string, fallback: string): string {
  return translateCode(['runPreviewText'], `exit_${code}`) ?? fallback
}
