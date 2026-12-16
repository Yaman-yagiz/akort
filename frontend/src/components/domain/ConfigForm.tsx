import { Info } from 'lucide-react'
import { useState, type ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import { Checkbox, Field, Input, Select, Textarea } from '@/components/ui'
import { paramDoc } from '@/lib/hyperparameters'
import { HIDDEN_FIELDS, fieldApplies, resolveType } from '@/lib/configSchema'
import type { JsonSchema, JsonSchemaProperty } from '@/lib/types'

/**
 * Bir hiperparametrenin teknik aciklamasi.
 *
 * Varsayilan olarak kapali: 30 parametrenin hepsini bir anda acmak formu
 * okunmaz yapar. Acildiginda ne KONTROL ettigi, degistiginde NE olacagi ve
 * varsa tuzagi gosterilir.
 */
function ParamHelp({ paramKey }: { paramKey: string }) {
  const { i18n, t } = useTranslation()
  const [open, setOpen] = useState(false)
  const doc = paramDoc(paramKey, i18n.resolvedLanguage ?? i18n.language)
  if (!doc) return null

  return (
    <>
      <button
        type="button"
        onClick={() => setOpen((previous) => !previous)}
        aria-expanded={open}
        aria-label={`${paramKey}: ${t('training.paramHelp.toggle')}`}
        className="ml-1 inline-flex h-4 w-4 items-center justify-center rounded-full align-middle text-ink-faint transition-colors hover:bg-surface-raised hover:text-signal"
      >
        <Info className="h-3 w-3" aria-hidden />
      </button>
      {open && (
        <div className="mt-1.5 space-y-1.5 rounded-panel border border-line bg-surface-sunken px-2.5 py-2">
          <p className="text-2xs leading-relaxed text-ink">{doc.what}</p>
          <p className="text-2xs leading-relaxed text-ink-muted">
            <span className="font-medium text-ink-faint">{t('training.paramHelp.effect')}: </span>
            {doc.effect}
          </p>
          {doc.note && (
            <p className="border-l-2 border-signal/40 pl-2 text-2xs leading-relaxed text-ink-muted">
              {doc.note}
            </p>
          )}
        </div>
      )}
    </>
  )
}

/**
 * Sablonun JSON Schema'sindan form uretir. Kullanici yeni sablon yazamaz;
 * yalnizca dogrulanmis parametreleri doldurur (Bolum 7).
 *
 * Etiketler cevrilir: "Per Device Batch Size" gibi Pydantic'in urettigi
 * Title Case basliklar yerine "Cihaz basina batch" ve altinda mono teknik
 * ad (`per_device_batch_size`) gosterilir; API ve dokumanla eslestirmek
 * icin teknik ad kaybolmaz.
 */

const BASIC_FIELDS = [
  'dataset_format',
  'max_seq_length',
  'num_epochs',
  'max_steps',
  'learning_rate',
  'per_device_batch_size',
  'gradient_accumulation_steps',
  'quantization',
  'optim',
  'lora_r',
  'lora_alpha',
  'method',
  'beta',
  'algorithm',
  'n_estimators',
  'image_size',
  'problem_type',
  'seed',
]

function visibleEntries(
  schema: JsonSchema,
  hidden: Set<string>,
  values: Record<string, unknown> = {},
) {
  return Object.entries(schema.properties ?? {}).filter(
    ([key]) => !HIDDEN_FIELDS.has(key) && !hidden.has(key) && fieldApplies(key, values),
  )
}

/** Temel ve gelismis alan sayilari ("Gelismis ayarlar (12)" icin). */
export function fieldCounts(
  schema: JsonSchema,
  hiddenFields: string[] = [],
  values: Record<string, unknown> = {},
) {
  const entries = visibleEntries(schema, new Set(hiddenFields), values)
  const basic = entries.filter(([key]) => BASIC_FIELDS.includes(key)).length
  return { basic, advanced: entries.length - basic }
}

/** Ilk cumle: satir alti aciklama kisa kalir; ayrinti (i) dugmesinde. */
function firstSentence(text: string): string {
  const match = text.match(/^(.+?[.!?])(\s|$)/)
  return match ? match[1]! : text
}

function parseList(raw: string): string[] {
  return raw
    .split('\n')
    .map((line) => line.trim())
    .filter(Boolean)
}

/**
 * Metin listesi: satir basina bir deger. Yazilan metin yerelde tutulur;
 * her tusta bos satirlar atilsaydi yeni satir acilamazdi. Deger disaridan
 * degisirse (sablon degisimi, klon) metin yenilenir.
 */
function ListInput({
  value,
  onChange,
  placeholder,
}: {
  value: unknown
  onChange: (items: string[]) => void
  placeholder: string
}) {
  const joined = (Array.isArray(value) ? value.map(String) : []).join('\n')
  const [draft, setDraft] = useState({ text: joined, source: joined })
  if (draft.source !== joined) {
    setDraft({
      text: parseList(draft.text).join('\n') === joined ? draft.text : joined,
      source: joined,
    })
  }
  return (
    <Textarea
      rows={Math.min(8, Math.max(3, joined.split('\n').length + 1))}
      value={draft.source === joined ? draft.text : joined}
      onChange={(event) => {
        const items = parseList(event.target.value)
        setDraft({ text: event.target.value, source: items.join('\n') })
        onChange(items)
      }}
      placeholder={placeholder}
    />
  )
}

function ParamLabel({ paramKey, label }: { paramKey: string; label: string }) {
  return (
    <span className="inline-flex flex-wrap items-baseline gap-x-1.5">
      <span>{label}</span>
      {label.toLowerCase() !== paramKey.toLowerCase() && (
        <code className="font-mono text-2xs font-normal text-ink-faint">{paramKey}</code>
      )}
      <ParamHelp paramKey={paramKey} />
    </span>
  )
}

export function ConfigForm({
  schema,
  values,
  onChange,
  showAdvanced,
  hiddenFields = [],
}: {
  schema: JsonSchema
  values: Record<string, unknown>
  onChange: (key: string, value: unknown) => void
  showAdvanced: boolean
  /** Sayfanin kendisinin yonettigi alanlar (or. veri setinden gelen format). */
  hiddenFields?: string[]
}) {
  const { t, i18n } = useTranslation()
  const language = i18n.resolvedLanguage ?? i18n.language

  const visible = visibleEntries(schema, new Set(hiddenFields), values).filter(
    ([key]) => showAdvanced || BASIC_FIELDS.includes(key),
  )

  function labelFor(key: string): string {
    const labelKey = `trainingForm.params.${key}`
    return i18n.exists(labelKey) ? t(labelKey as never) : key
  }

  /**
   * Sabit enum degerinin gosterimi. Deger ASCII bir kimliktir ("none",
   * "4bit-nf4"); Turkce arayuzde "none" cevrilmemis bir kelime gibi
   * okunuyordu. Etiket `configValue.<alan>.<deger>`den gelir; eslemesi
   * olmayan degerler (optimizer adlari gibi teknik kimlikler) oldugu gibi
   * kalir. Gonderilen deger DEGISMEZ.
   */
  function enumOptionLabel(field: string, option: string): string {
    const optionKey = `configValue.${field}.${option}`
    return i18n.exists(optionKey) ? t(optionKey as never) : option
  }

  /** Bos alanin anlami: cogu alanda "istege bagli", bazilarinda sunucunun secimi. */
  function placeholderFor(key: string): string {
    const autoKey = `trainingForm.autoPlaceholders.${key}`
    return i18n.exists(autoKey) ? t(autoKey as never) : t('app.optional')
  }

  function hintFor(key: string, property: JsonSchemaProperty, range: string | null): ReactNode {
    const doc = paramDoc(key, language)
    const text = doc ? firstSentence(doc.what) : property.description
    const parts = [text, range].filter(Boolean)
    return parts.length ? parts.join(' · ') : undefined
  }

  return (
    <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
      {visible.map(([key, property]) => {
        const info = resolveType(property)
        const value = values[key]
        const label = <ParamLabel paramKey={key} label={labelFor(key)} />
        const range =
          info.kind === 'list'
            ? info.max !== undefined
              ? t('trainingForm.listMax', { max: info.max })
              : null
            : info.min !== undefined || info.max !== undefined
              ? `${info.min ?? ''}${info.min !== undefined && info.max !== undefined ? ' – ' : ''}${info.max ?? ''}`
              : null
        const hint = hintFor(key, property, range)

        if (info.kind === 'boolean') {
          return (
            <div key={key} className="space-y-1">
              <Checkbox
                checked={Boolean(value)}
                onChange={(event) => onChange(key, event.target.checked)}
                label={<span className="text-xs font-medium text-ink">{label}</span>}
              />
              {hint && <p className="text-xs text-ink-faint">{hint}</p>}
            </div>
          )
        }

        if (info.kind === 'list') {
          return (
            <Field key={key} label={label} hint={hint} className="sm:col-span-2 lg:col-span-3">
              <ListInput
                value={value}
                onChange={(items) => onChange(key, items)}
                placeholder={t('trainingForm.listPlaceholder')}
              />
            </Field>
          )
        }

        if (info.kind === 'enum') {
          return (
            <Field key={key} label={label} hint={hint}>
              <Select
                value={String(value ?? '')}
                onChange={(event) => onChange(key, event.target.value)}
              >
                {info.options?.map((option) => (
                  <option key={option} value={option}>
                    {enumOptionLabel(key, option)}
                  </option>
                ))}
              </Select>
            </Field>
          )
        }

        const isNumeric = info.kind === 'number' || info.kind === 'integer'
        return (
          <Field key={key} label={label} hint={hint}>
            <Input
              type={isNumeric ? 'number' : 'text'}
              step={info.kind === 'number' ? 'any' : 1}
              min={info.min}
              max={info.max}
              value={value === null || value === undefined ? '' : String(value)}
              onChange={(event) => {
                const raw = event.target.value
                if (raw === '') {
                  onChange(key, null)
                } else {
                  onChange(key, isNumeric ? Number(raw) : raw)
                }
              }}
              placeholder={placeholderFor(key)}
            />
          </Field>
        )
      })}
    </div>
  )
}

export function defaultsFromSchema(schema: JsonSchema): Record<string, unknown> {
  const values: Record<string, unknown> = {}
  for (const [key, property] of Object.entries(schema.properties ?? {})) {
    if (property.default !== undefined) values[key] = property.default
  }
  return values
}
