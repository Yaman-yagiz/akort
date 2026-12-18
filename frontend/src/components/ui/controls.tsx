/**
 * Modern form components.
 *
 * The native `<select>` and `<input type=checkbox>` look different on every
 * operating system, do not follow the theme and cannot be searched in long lists.
 * Here they are replaced by accessible, keyboard-usable components.
 *
 * No new dependency was added: the behaviour (role, keyboard, focus trap) is
 * written by hand. That means more code than adding a package; in return we get
 * components that do not break on version upgrades and fit the design system
 * exactly.
 */

import { Check, ChevronDown, Minus, Plus, Search, X } from 'lucide-react'
import { createPortal } from 'react-dom'
import {
  Children,
  isValidElement,
  useCallback,
  useEffect,
  useId,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type ChangeEvent,
  type InputHTMLAttributes,
  type KeyboardEvent,
  type ReactNode,
  type SelectHTMLAttributes,
} from 'react'
import { useTranslation } from 'react-i18next'
import { cn } from '@/lib/utils'

export const controlClass =
  'w-full rounded-panel border border-line bg-surface-sunken px-3 py-2 text-sm text-ink ' +
  'placeholder:text-ink-faint transition-colors hover:border-line-strong ' +
  'focus-visible:border-signal focus-visible:outline-hidden focus-visible:ring-2 ' +
  'focus-visible:ring-signal/30 disabled:cursor-not-allowed disabled:opacity-50'

/* ---------------------------------- Select -------------------------------- */

export interface SelectItem {
  value: string
  label: ReactNode
  /** Plain-text equivalent for search and type-to-select. */
  text: string
  description?: ReactNode
  disabled?: boolean
  group?: string
}

/** Turns `<option>` children into an item list. */
function itemsFromChildren(children: ReactNode): SelectItem[] {
  const items: SelectItem[] = []

  const walk = (nodes: ReactNode, group?: string) => {
    Children.forEach(nodes, (child) => {
      if (!isValidElement(child)) return
      const props = child.props as {
        value?: string | number
        children?: ReactNode
        disabled?: boolean
        label?: string
      }
      if (child.type === 'optgroup') {
        walk(props.children, props.label)
        return
      }
      if (child.type !== 'option') return
      const label = props.children
      items.push({
        value: String(props.value ?? ''),
        label,
        text: flattenText(label),
        disabled: props.disabled,
        group,
      })
    })
  }

  walk(children)
  return items
}

function flattenText(node: ReactNode): string {
  if (node === null || node === undefined || typeof node === 'boolean') return ''
  if (typeof node === 'string' || typeof node === 'number') return String(node)
  if (Array.isArray(node)) return node.map(flattenText).join('')
  if (isValidElement(node)) return flattenText((node.props as { children?: ReactNode }).children)
  return ''
}

/** Long lists get a search box; on short lists it would be needless noise. */
const SEARCH_THRESHOLD = 8

/** List height (px). Whether it opens up or down is chosen based on this. */
const LIST_MAX_HEIGHT = 288

export interface SelectProps extends Omit<
  SelectHTMLAttributes<HTMLSelectElement>,
  'onChange' | 'children' | 'value'
> {
  value?: string | number
  /**
   * Keeps the same signature as the native `<select>`: the caller reads
   * `event.target.value`. This way existing pages switch to this
   * modern component unchanged.
   */
  onChange?: (event: ChangeEvent<HTMLSelectElement>) => void
  children?: ReactNode
  items?: SelectItem[]
  placeholder?: string
  searchable?: boolean
}

export function Select({
  value,
  onChange,
  children,
  items: itemsProp,
  placeholder,
  searchable,
  className,
  disabled,
  id,
  name,
  required,
  'aria-label': ariaLabel,
  'aria-labelledby': ariaLabelledBy,
  'aria-describedby': ariaDescribedBy,
}: SelectProps) {
  const { t } = useTranslation()
  const generatedId = useId()
  const controlId = id ?? generatedId
  const listId = `${controlId}-listbox`

  const items = useMemo(() => itemsProp ?? itemsFromChildren(children), [children, itemsProp])
  const selected = items.find((item) => item.value === String(value ?? ''))

  const [open, setOpen] = useState(false)
  const [query, setQuery] = useState('')
  const [activeIndex, setActiveIndex] = useState(-1)
  const [openUpward, setOpenUpward] = useState(false)
  // The list is drawn under `document.body` with `position: fixed`; so the
  // trigger's on-screen position is measured and stored.
  const [anchor, setAnchor] = useState<{
    top: number
    bottom: number
    left: number
    width: number
  }>({ top: 0, bottom: 0, left: 0, width: 0 })

  const rootRef = useRef<HTMLDivElement>(null)
  const buttonRef = useRef<HTMLButtonElement>(null)
  const searchRef = useRef<HTMLInputElement>(null)
  const listRef = useRef<HTMLUListElement>(null)
  const listBoxRef = useRef<HTMLDivElement>(null)

  const withSearch = searchable ?? items.length >= SEARCH_THRESHOLD

  const visible = useMemo(() => {
    if (!query.trim()) return items
    const needle = query.trim().toLocaleLowerCase()
    return items.filter(
      (item) =>
        item.text.toLocaleLowerCase().includes(needle) ||
        item.value.toLocaleLowerCase().includes(needle),
    )
  }, [items, query])

  const emit = useCallback(
    (next: string) => {
      // An event object is created to keep the native `<select>` signature.
      // Callers read `event.target.value`; since there is no real DOM event,
      // only this field is meaningful.
      onChange?.({
        target: { value: next, name: name ?? '' },
        currentTarget: { value: next, name: name ?? '' },
      } as unknown as ChangeEvent<HTMLSelectElement>)
    },
    [name, onChange],
  )

  const close = useCallback(() => {
    setOpen(false)
    setQuery('')
    setActiveIndex(-1)
  }, [])

  const choose = useCallback(
    (item: SelectItem) => {
      if (item.disabled) return
      emit(item.value)
      close()
      buttonRef.current?.focus()
    },
    [close, emit],
  )

  // Closes on an outside click and on Escape.
  useEffect(() => {
    if (!open) return
    const onPointerDown = (event: PointerEvent) => {
      const target = event.target as Node
      // Because the list is drawn into `document.body` with a portal, `rootRef`
      // does NOT CONTAIN it; if both were not checked it would close on the first click.
      if (rootRef.current?.contains(target) || listBoxRef.current?.contains(target)) return
      close()
    }
    document.addEventListener('pointerdown', onPointerDown)
    return () => document.removeEventListener('pointerdown', onPointerDown)
  }, [close, open])

  // The trigger's on-screen position. Since the list is `fixed`, it must be
  // remeasured when the page scrolls or the window resizes.
  const measure = useCallback(() => {
    const button = buttonRef.current
    if (!button) return
    const rect = button.getBoundingClientRect()
    setAnchor({
      top: rect.top,
      bottom: rect.bottom,
      left: rect.left,
      width: rect.width,
    })
    // Near the bottom of the screen the list opens upwards.
    setOpenUpward(window.innerHeight - rect.bottom < LIST_MAX_HEIGHT && rect.top > LIST_MAX_HEIGHT)
  }, [])

  useLayoutEffect(() => {
    if (!open) return
    measure()
    // `capture`: the list may be inside nested scroll boxes (modal body, PageBody);
    // a window event alone is not enough.
    window.addEventListener('scroll', measure, true)
    window.addEventListener('resize', measure)
    return () => {
      window.removeEventListener('scroll', measure, true)
      window.removeEventListener('resize', measure)
    }
  }, [measure, open])

  useEffect(() => {
    if (!open) return
    if (withSearch) searchRef.current?.focus()
    const index = visible.findIndex((item) => item.value === String(value ?? ''))
    setActiveIndex(index >= 0 ? index : 0)
    // `visible` is fixed on open; we do not want to reset it on every keystroke.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, withSearch])

  useEffect(() => {
    if (!open || activeIndex < 0) return
    const node = listRef.current?.querySelector(`[data-index="${activeIndex}"]`)
    // `scrollIntoView` is not available everywhere (jsdom, some embedded browsers).
    // Not being able to scroll is not an error; the component must keep working.
    if (node && typeof node.scrollIntoView === 'function') {
      node.scrollIntoView({ block: 'nearest' })
    }
  }, [activeIndex, open])

  function onKeyDown(event: KeyboardEvent) {
    if (disabled) return
    if (!open) {
      if (['ArrowDown', 'ArrowUp', 'Enter', ' '].includes(event.key)) {
        event.preventDefault()
        setOpen(true)
      }
      return
    }
    switch (event.key) {
      case 'Escape':
        event.preventDefault()
        close()
        buttonRef.current?.focus()
        break
      case 'ArrowDown':
        event.preventDefault()
        setActiveIndex((index) => Math.min(index + 1, visible.length - 1))
        break
      case 'ArrowUp':
        event.preventDefault()
        setActiveIndex((index) => Math.max(index - 1, 0))
        break
      case 'Home':
        event.preventDefault()
        setActiveIndex(0)
        break
      case 'End':
        event.preventDefault()
        setActiveIndex(visible.length - 1)
        break
      case 'Enter':
      case ' ':
        if (event.key === ' ' && withSearch) break // a space must be typeable in the search box
        event.preventDefault()
        if (visible[activeIndex]) choose(visible[activeIndex])
        break
      case 'Tab':
        close()
        break
    }
  }

  let lastGroup: string | undefined

  return (
    <div ref={rootRef} className={cn('relative', className)}>
      <button
        ref={buttonRef}
        type="button"
        id={controlId}
        disabled={disabled}
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-controls={open ? listId : undefined}
        aria-label={ariaLabel}
        // `<label for>` is not attached to a button by every tool; the label id
        // produced by Field is passed explicitly.
        aria-labelledby={ariaLabelledBy ?? (ariaLabel ? undefined : `${controlId}-label`)}
        aria-required={required}
        onClick={() => setOpen((previous) => !previous)}
        onKeyDown={onKeyDown}
        aria-describedby={ariaDescribedBy}
        className={cn(controlClass, 'flex items-center justify-between gap-2 text-left')}
      >
        <span className={cn('min-w-0 truncate', !selected && 'text-ink-faint')}>
          {selected ? selected.label : (placeholder ?? '—')}
        </span>
        <ChevronDown
          className={cn(
            'h-4 w-4 shrink-0 text-ink-faint transition-transform',
            open && 'rotate-180',
          )}
          aria-hidden
        />
      </button>

      {open &&
        createPortal(
          <div
            ref={listBoxRef}
            style={{
              position: 'fixed',
              left: anchor.left,
              width: Math.max(anchor.width, 192),
              ...(openUpward
                ? { bottom: window.innerHeight - anchor.top + 4 }
                : { top: anchor.bottom + 4 }),
            }}
            className={cn(
              'z-60 overflow-hidden rounded-panel border',
              'border-line-strong bg-surface-raised shadow-lg',
            )}
          >
            {withSearch && (
              <div className="flex items-center gap-2 border-b border-line px-2.5 py-2">
                <Search className="h-3.5 w-3.5 shrink-0 text-ink-faint" aria-hidden />
                <input
                  ref={searchRef}
                  value={query}
                  onChange={(event) => {
                    setQuery(event.target.value)
                    setActiveIndex(0)
                  }}
                  onKeyDown={onKeyDown}
                  placeholder="…"
                  className="w-full bg-transparent text-sm text-ink outline-hidden placeholder:text-ink-faint"
                  aria-label={t('app.filterOptions')}
                />
                {query && (
                  <button
                    type="button"
                    onClick={() => setQuery('')}
                    className="text-ink-faint hover:text-ink"
                    aria-label={t('app.clear')}
                  >
                    <X className="h-3.5 w-3.5" aria-hidden />
                  </button>
                )}
              </div>
            )}

            <ul
              ref={listRef}
              id={listId}
              role="listbox"
              tabIndex={-1}
              className="overflow-y-auto py-1"
              style={{ maxHeight: LIST_MAX_HEIGHT }}
            >
              {visible.length === 0 && <li className="px-3 py-2 text-xs text-ink-faint">—</li>}
              {visible.map((item, index) => {
                const groupChanged = item.group && item.group !== lastGroup
                lastGroup = item.group
                const isSelected = item.value === String(value ?? '')
                return (
                  <li key={`${item.value}-${index}`}>
                    {groupChanged && <p className="label-caps px-3 pb-1 pt-2">{item.group}</p>}
                    <div
                      role="option"
                      aria-selected={isSelected}
                      aria-disabled={item.disabled}
                      data-index={index}
                      onClick={() => choose(item)}
                      onMouseEnter={() => setActiveIndex(index)}
                      className={cn(
                        'flex cursor-pointer items-start gap-2 px-3 py-1.5 text-sm',
                        index === activeIndex && 'bg-signal/10',
                        isSelected && 'font-medium text-ink',
                        item.disabled && 'cursor-not-allowed opacity-40',
                      )}
                    >
                      <Check
                        className={cn(
                          'mt-0.5 h-3.5 w-3.5 shrink-0',
                          isSelected ? 'text-signal' : 'opacity-0',
                        )}
                        aria-hidden
                      />
                      <span className="min-w-0 flex-1">
                        <span className="block truncate">{item.label}</span>
                        {item.description && (
                          <span className="block text-2xs leading-snug text-ink-faint">
                            {item.description}
                          </span>
                        )}
                      </span>
                    </div>
                  </li>
                )
              })}
            </ul>
          </div>,
          document.body,
        )}
    </div>
  )
}

/* ---------------------------------- Switch -------------------------------- */

export interface SwitchProps extends Omit<InputHTMLAttributes<HTMLInputElement>, 'type' | 'size'> {
  label?: ReactNode
  description?: ReactNode
}

/**
 * For on/off settings. Unlike a checkbox: it shows a state that takes effect
 * immediately, not the confirmation of a form.
 */
export function Switch({
  label,
  description,
  className,
  checked,
  disabled,
  onChange,
  id,
  name,
  'aria-label': ariaLabel,
  'aria-describedby': ariaDescribedBy,
}: SwitchProps) {
  const generatedId = useId()
  const controlId = id ?? generatedId
  return (
    <div className={cn('flex items-start gap-3', className)}>
      <button
        type="button"
        role="switch"
        id={controlId}
        aria-checked={Boolean(checked)}
        disabled={disabled}
        onClick={() =>
          onChange?.({
            target: { checked: !checked, type: 'checkbox' },
          } as unknown as ChangeEvent<HTMLInputElement>)
        }
        className={cn(
          'relative mt-0.5 inline-flex h-5 w-9 shrink-0 items-center rounded-full',
          'transition-colors focus-visible:outline-hidden focus-visible:ring-2',
          'focus-visible:ring-signal/40 disabled:cursor-not-allowed disabled:opacity-50',
          checked ? 'bg-signal' : 'bg-line-strong',
        )}
        name={name}
        aria-label={ariaLabel}
        aria-describedby={ariaDescribedBy}
      >
        <span
          className={cn(
            'inline-block h-3.5 w-3.5 transform rounded-full bg-white shadow-sm transition-transform',
            checked ? 'translate-x-4.5' : 'translate-x-0.75',
          )}
        />
      </button>
      {(label || description) && (
        <label htmlFor={controlId} className="min-w-0 cursor-pointer select-none">
          {label && <span className="block text-xs font-medium text-ink">{label}</span>}
          {description && (
            <span className="mt-0.5 block text-2xs leading-relaxed text-ink-faint">
              {description}
            </span>
          )}
        </label>
      )}
    </div>
  )
}

/* ------------------------------ SelectCheckbox ----------------------------- */

/**
 * A REAL checkbox for selection (not an on/off switch).
 *
 * `Switch` describes a setting that takes effect immediately; selecting a table row
 * adds it to a set. A screen reader should hear "checkbox, checked",
 * not "switch, on". The look uses the theme's tokens.
 */
export function SelectCheckbox({
  checked,
  onCheckedChange,
  disabled,
  className,
  title,
  'aria-label': ariaLabel,
}: {
  checked: boolean
  onCheckedChange: (checked: boolean) => void
  disabled?: boolean
  className?: string
  title?: string
  'aria-label': string
}) {
  return (
    <button
      type="button"
      role="checkbox"
      aria-checked={checked}
      aria-label={ariaLabel}
      title={title}
      disabled={disabled}
      onClick={(event) => {
        // The row click (go to details) is not triggered.
        event.stopPropagation()
        onCheckedChange(!checked)
      }}
      onKeyDown={(event) => event.stopPropagation()}
      className={cn(
        'inline-flex h-4 w-4 shrink-0 items-center justify-center rounded-[4px] border transition-colors',
        'focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-signal/40',
        'disabled:cursor-not-allowed disabled:opacity-40',
        checked
          ? 'border-signal bg-signal text-signal-ink'
          : 'border-line-strong bg-surface-sunken hover:border-ink-faint',
        className,
      )}
    >
      {checked && <Check className="h-3 w-3" strokeWidth={3} aria-hidden />}
    </button>
  )
}

/* ------------------------------ SegmentedControl --------------------------- */

export function SegmentedControl<T extends string>({
  value,
  onValueChange,
  options,
  className,
  size = 'md',
  'aria-label': ariaLabel,
}: {
  value: T
  onValueChange: (value: T) => void
  options: Array<{ value: T; label: ReactNode; icon?: ReactNode; disabled?: boolean }>
  className?: string
  size?: 'sm' | 'md'
  'aria-label'?: string
}) {
  return (
    <div
      role="radiogroup"
      aria-label={ariaLabel}
      className={cn(
        'inline-flex w-full rounded-panel border border-line bg-surface-sunken p-0.5',
        className,
      )}
    >
      {options.map((option) => {
        const active = option.value === value
        return (
          <button
            key={option.value}
            type="button"
            role="radio"
            aria-checked={active}
            disabled={option.disabled}
            onClick={() => onValueChange(option.value)}
            className={cn(
              'flex flex-1 items-center justify-center gap-1.5 rounded-md',
              'font-medium transition-colors focus-visible:outline-hidden focus-visible:ring-2',
              'focus-visible:ring-signal/30 disabled:cursor-not-allowed disabled:opacity-40',
              size === 'sm' ? 'px-2 py-1 text-2xs' : 'px-3 py-1.5 text-xs',
              active
                ? 'bg-surface-raised text-ink shadow-xs ring-1 ring-line'
                : 'text-ink-muted hover:text-ink',
            )}
          >
            {option.icon}
            {option.label}
          </button>
        )
      })}
    </div>
  )
}

/* -------------------------------- NumberField ------------------------------ */

/** Number of decimal places of the number (exponent notation like 1e-7 included). */
function decimalPlaces(value: number): number {
  if (!Number.isFinite(value)) return 0
  const [mantissa, exponent] = String(value).toLowerCase().split('e')
  const fraction = mantissa?.split('.')[1]?.length ?? 0
  return Math.min(20, Math.max(0, fraction - Number(exponent ?? 0)))
}

export function NumberField({
  value,
  onValueChange,
  min,
  max,
  step = 1,
  disabled,
  className,
  suffix,
  id,
  'aria-label': ariaLabel,
}: {
  value: number
  onValueChange: (value: number) => void
  min?: number
  max?: number
  step?: number
  disabled?: boolean
  className?: string
  suffix?: ReactNode
  id?: string
  'aria-label'?: string
}) {
  const { t } = useTranslation()
  const clamp = (next: number) => {
    let result = next
    if (min !== undefined) result = Math.max(min, result)
    if (max !== undefined) result = Math.min(max, result)
    return result
  }

  const atMin = min !== undefined && value <= min
  const atMax = max !== undefined && value >= max

  // A decimal step must not leave floating-point noise: 0.35 + 0.05 used to
  // write "0.39999999999999997" and send it to the server that way. The result
  // is rounded to the decimal places of the step and the value.
  const stepBy = (delta: number) => {
    const decimals = Math.max(decimalPlaces(step), decimalPlaces(value))
    return clamp(Number((value + delta).toFixed(decimals)))
  }

  return (
    <div
      className={cn(
        controlClass,
        'flex items-center gap-1 py-1 pr-1 focus-within:border-signal focus-within:ring-2 focus-within:ring-signal/30',
        className,
      )}
    >
      <input
        id={id}
        type="number"
        inputMode="numeric"
        aria-label={ariaLabel}
        value={Number.isFinite(value) ? value : ''}
        min={min}
        max={max}
        step={step}
        disabled={disabled}
        onChange={(event) => {
          const next = Number(event.target.value)
          if (event.target.value === '') return
          if (Number.isFinite(next)) onValueChange(next)
        }}
        onBlur={(event) => {
          const next = Number(event.target.value)
          onValueChange(Number.isFinite(next) ? clamp(next) : (min ?? 0))
        }}
        className={cn(
          'min-w-0 flex-1 bg-transparent py-1 text-sm text-ink outline-hidden',
          // The native increment/decrement arrows are hidden; explicit buttons replace them.
          '[appearance:textfield] [&::-webkit-inner-spin-button]:appearance-none',
          '[&::-webkit-outer-spin-button]:appearance-none',
        )}
      />
      {suffix && <span className="shrink-0 text-2xs text-ink-faint">{suffix}</span>}
      <div className="flex shrink-0 flex-col">
        <button
          type="button"
          tabIndex={-1}
          aria-label={t('app.increase')}
          disabled={disabled || atMax}
          onClick={() => onValueChange(stepBy(step))}
          className="rounded-xs px-1 text-ink-faint hover:bg-surface-raised hover:text-ink disabled:opacity-30"
        >
          <Plus className="h-3 w-3" aria-hidden />
        </button>
        <button
          type="button"
          tabIndex={-1}
          aria-label={t('app.decrease')}
          disabled={disabled || atMin}
          onClick={() => onValueChange(stepBy(-step))}
          className="rounded-xs px-1 text-ink-faint hover:bg-surface-raised hover:text-ink disabled:opacity-30"
        >
          <Minus className="h-3 w-3" aria-hidden />
        </button>
      </div>
    </div>
  )
}

/* ---------------------------------- Slider --------------------------------- */

export function Slider({
  value,
  onValueChange,
  min,
  max,
  step = 1,
  disabled,
  className,
  format,
  id,
  'aria-label': ariaLabel,
}: {
  value: number
  onValueChange: (value: number) => void
  min: number
  max: number
  step?: number
  disabled?: boolean
  className?: string
  format?: (value: number) => string
  id?: string
  'aria-label'?: string
}) {
  const percent = max > min ? ((value - min) / (max - min)) * 100 : 0
  return (
    <div className={cn('space-y-1', className)}>
      <div className="flex items-center justify-between text-2xs text-ink-faint">
        <span>{format ? format(min) : min}</span>
        <span className="font-mono text-xs text-ink">{format ? format(value) : value}</span>
        <span>{format ? format(max) : max}</span>
      </div>
      <input
        id={id}
        type="range"
        aria-label={ariaLabel}
        min={min}
        max={max}
        step={step}
        value={value}
        disabled={disabled}
        onChange={(event) => onValueChange(Number(event.target.value))}
        style={{
          background: `linear-gradient(to right, hsl(var(--signal)) ${percent}%, hsl(var(--line-strong)) ${percent}%)`,
        }}
        className={cn(
          'h-1.5 w-full cursor-pointer appearance-none rounded-full',
          'focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-signal/30',
          '[&::-webkit-slider-thumb]:h-3.5 [&::-webkit-slider-thumb]:w-3.5',
          '[&::-webkit-slider-thumb]:appearance-none [&::-webkit-slider-thumb]:rounded-full',
          '[&::-webkit-slider-thumb]:bg-signal [&::-webkit-slider-thumb]:shadow-sm',
          '[&::-moz-range-thumb]:h-3.5 [&::-moz-range-thumb]:w-3.5 [&::-moz-range-thumb]:border-0',
          '[&::-moz-range-thumb]:rounded-full [&::-moz-range-thumb]:bg-signal',
          'disabled:cursor-not-allowed disabled:opacity-50',
        )}
      />
    </div>
  )
}
