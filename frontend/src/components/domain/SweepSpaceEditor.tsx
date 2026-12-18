import { Plus, Trash2 } from 'lucide-react'
import { useId } from 'react'
import { useTranslation } from 'react-i18next'
import { Button, Checkbox, Input, Select } from '@/components/ui'
import { newRow, type SweepField, type SweepRow, type SweepRowError } from '@/lib/sweepSpace'
import { cn } from '@/lib/utils'

/**
 * Search space: each row is a field and the values to try for that field.
 *
 * Numeric fields take a list ("2e-5, 5e-5") or a range (min, max, count;
 * optionally logarithmic). For choice and boolean fields the options are
 * ticked one by one; the user does not write JSON.
 */
export function SweepSpaceEditor({
  fields,
  rows,
  errors,
  onChange,
}: {
  fields: SweepField[]
  rows: SweepRow[]
  errors: Record<string, SweepRowError>
  onChange: (rows: SweepRow[]) => void
}) {
  const { t, i18n } = useTranslation()
  const byKey = new Map(fields.map((field) => [field.key, field]))
  const used = new Set(rows.map((row) => row.field))

  function labelFor(key: string): string {
    const labelKey = `trainingForm.params.${key}`
    if (!i18n.exists(labelKey)) return key
    const label = String(t(labelKey as never))
    // Avoid repeats like "Seed · seed".
    return label.toLowerCase() === key.toLowerCase() ? key : `${label} · ${key}`
  }

  function update(id: string, patch: Partial<SweepRow>) {
    onChange(rows.map((row) => (row.id === id ? { ...row, ...patch } : row)))
  }

  function changeField(id: string, key: string) {
    // When the field changes, values are suggested again for that field's type.
    const fresh = newRow(byKey.get(key))
    onChange(rows.map((row) => (row.id === id ? { ...fresh, id } : row)))
  }

  const nextField = fields.find((field) => !used.has(field.key))

  return (
    <div className="space-y-2" data-testid="sweep-space-editor">
      {rows.map((row, index) => (
        <SpaceRow
          key={row.id}
          index={index}
          row={row}
          field={byKey.get(row.field)}
          fields={fields}
          used={used}
          error={errors[row.id]}
          labelFor={labelFor}
          onField={(key) => changeField(row.id, key)}
          onChange={(patch) => update(row.id, patch)}
          onRemove={() => onChange(rows.filter((item) => item.id !== row.id))}
        />
      ))}
      <Button
        size="sm"
        variant="ghost"
        onClick={() => onChange([...rows, newRow(nextField)])}
        disabled={!nextField}
      >
        <Plus className="h-3.5 w-3.5" />
        {t('sweeps.form.addRow')}
      </Button>
    </div>
  )
}

function SpaceRow({
  index,
  row,
  field,
  fields,
  used,
  error,
  labelFor,
  onField,
  onChange,
  onRemove,
}: {
  index: number
  row: SweepRow
  field: SweepField | undefined
  fields: SweepField[]
  used: Set<string>
  error: SweepRowError | undefined
  labelFor: (key: string) => string
  onField: (key: string) => void
  onChange: (patch: Partial<SweepRow>) => void
  onRemove: () => void
}) {
  const { t } = useTranslation()
  const errorId = useId()
  const numeric = field?.kind === 'number' || field?.kind === 'integer'
  const describedBy = error ? errorId : undefined

  return (
    <div
      className={cn(
        'rounded-panel border px-3 py-2.5',
        error ? 'border-danger/50 bg-danger/5' : 'border-line',
      )}
      data-testid="sweep-row"
    >
      <div className="grid items-start gap-2 sm:grid-cols-[minmax(0,16rem)_minmax(0,1fr)_auto]">
        <Select
          aria-label={t('sweeps.form.fieldLabel', { n: index + 1 })}
          value={row.field}
          onChange={(event) => onField(event.target.value)}
        >
          <option value="">{t('sweeps.form.choose')}</option>
          {fields.map((option) => (
            <option
              key={option.key}
              value={option.key}
              disabled={option.key !== row.field && used.has(option.key)}
            >
              {labelFor(option.key)}
            </option>
          ))}
        </Select>

        <div className="min-w-0 space-y-2">
          {numeric && (
            <div
              role="radiogroup"
              aria-label={t('sweeps.form.mode')}
              className="inline-flex rounded-panel border border-line p-0.5 text-2xs"
            >
              {(['list', 'range'] as const).map((mode) => (
                <button
                  key={mode}
                  type="button"
                  role="radio"
                  aria-checked={row.mode === mode}
                  onClick={() => onChange({ mode })}
                  className={cn(
                    'rounded-[5px] px-2 py-0.5 transition-colors',
                    row.mode === mode
                      ? 'bg-surface-raised text-ink'
                      : 'text-ink-muted hover:text-ink',
                  )}
                >
                  {t(`sweeps.form.${mode}`)}
                </button>
              ))}
            </div>
          )}

          {numeric && row.mode === 'list' && (
            <Input
              aria-label={t('sweeps.form.values')}
              aria-invalid={Boolean(error)}
              aria-describedby={describedBy}
              className="font-mono text-xs"
              value={row.list}
              placeholder={field?.kind === 'integer' ? '8, 16, 32' : '2e-5, 5e-5, 1e-4'}
              onChange={(event) => onChange({ list: event.target.value })}
            />
          )}

          {numeric && row.mode === 'range' && (
            <div className="flex flex-wrap items-center gap-2">
              {(['min', 'max', 'count'] as const).map((part) => (
                <Input
                  key={part}
                  aria-label={t(`sweeps.form.${part}`)}
                  aria-invalid={Boolean(error)}
                  aria-describedby={describedBy}
                  placeholder={t(`sweeps.form.${part}`)}
                  className="w-28 font-mono text-xs"
                  value={row[part]}
                  onChange={(event) => onChange({ [part]: event.target.value })}
                />
              ))}
              <Checkbox
                checked={row.log}
                onChange={(event) => onChange({ log: event.target.checked })}
                label={t('sweeps.form.log')}
              />
            </div>
          )}

          {(field?.kind === 'enum' || field?.kind === 'boolean') && (
            <div className="flex flex-wrap gap-x-4 gap-y-1.5">
              {(field.kind === 'boolean' ? ['true', 'false'] : (field.options ?? [])).map(
                (option) => (
                  <Checkbox
                    key={option}
                    checked={row.choices.includes(option)}
                    onChange={(event) =>
                      onChange({
                        choices: event.target.checked
                          ? [...row.choices, option]
                          : row.choices.filter((choice) => choice !== option),
                      })
                    }
                    label={<span className="font-mono text-2xs">{option}</span>}
                  />
                ),
              )}
            </div>
          )}

          {row.mode === 'range' && numeric && row.log && (
            <p className="text-2xs text-ink-faint">{t('sweeps.form.logHint')}</p>
          )}
          {error && (
            <p id={errorId} className="text-2xs text-danger" role="alert">
              {t(`sweeps.form.rowErrors.${error}`)}
            </p>
          )}
        </div>

        <Button
          size="icon"
          variant="ghost"
          onClick={onRemove}
          aria-label={t('sweeps.form.removeRow', { field: row.field || index + 1 })}
          title={t('sweeps.form.removeRow', { field: row.field || index + 1 })}
        >
          <Trash2 className="h-3.5 w-3.5" />
        </Button>
      </div>
    </div>
  )
}
