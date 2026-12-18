import { cva, type VariantProps } from 'class-variance-authority'
import { Loader2 } from 'lucide-react'
import {
  createContext,
  forwardRef,
  useContext,
  useId,
  type ButtonHTMLAttributes,
  type HTMLAttributes,
  type InputHTMLAttributes,
  type ReactNode,
  type TextareaHTMLAttributes,
} from 'react'
import { formatPercent } from '@/lib/format'
import { cn } from '@/lib/utils'
import { Select as BaseSelect, Switch, type SelectProps } from './controls'

/* --------------------------------- Button -------------------------------- */

const buttonVariants = cva(
  'inline-flex items-center justify-center gap-2 whitespace-nowrap rounded-panel text-sm font-medium transition-colors disabled:pointer-events-none disabled:opacity-45',
  {
    variants: {
      variant: {
        primary: 'bg-signal text-signal-ink hover:bg-signal/90 active:bg-signal/80',
        secondary: 'bg-surface-raised text-ink border border-line hover:border-line-strong',
        ghost: 'text-ink-muted hover:bg-surface-raised hover:text-ink',
        // Text on the fill follows the theme (danger-ink): white was 4.14 in the dark theme.
        danger: 'bg-danger text-danger-ink hover:bg-danger/90',
        outline: 'border border-line-strong text-ink hover:bg-surface-raised',
        link: 'text-signal underline-offset-4 hover:underline',
      },
      size: {
        sm: 'h-8 px-3 text-xs',
        md: 'h-9 px-4',
        lg: 'h-11 px-6',
        icon: 'h-9 w-9',
      },
    },
    defaultVariants: { variant: 'secondary', size: 'md' },
  },
)

export interface ButtonProps
  extends ButtonHTMLAttributes<HTMLButtonElement>, VariantProps<typeof buttonVariants> {
  loading?: boolean
}

export const Button = forwardRef<HTMLButtonElement, ButtonProps>(
  ({ className, variant, size, loading, children, disabled, type = 'button', ...props }, ref) => (
    <button
      ref={ref}
      // Default `button`: the HTML default is `submit`, and every button drawn inside a
      // form (e.g. copy the MFA key) submitted the form with an empty code.
      // A submitting button writes `type="submit"` explicitly.
      type={type}
      className={cn(buttonVariants({ variant, size }), className)}
      disabled={disabled ?? loading}
      {...props}
    >
      {loading && <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden />}
      {children}
    </button>
  ),
)
Button.displayName = 'Button'

/* ---------------------------------- Panel --------------------------------- */

export function Panel({ className, ...props }: HTMLAttributes<HTMLDivElement>) {
  return <section className={cn('panel', className)} {...props} />
}

export function PanelHeader({
  title,
  description,
  actions,
  className,
}: {
  title: ReactNode
  description?: ReactNode
  actions?: ReactNode
  className?: string
}) {
  return (
    <header className={cn('panel-header', className)}>
      <div className="min-w-0">
        <h2 className="truncate text-sm font-semibold text-ink">{title}</h2>
        {description && <p className="mt-0.5 text-xs text-ink-muted">{description}</p>}
      </div>
      {actions && <div className="flex shrink-0 items-center gap-2">{actions}</div>}
    </header>
  )
}

export function PanelBody({ className, ...props }: HTMLAttributes<HTMLDivElement>) {
  return <div className={cn('p-4', className)} {...props} />
}

/**
 * Collapsible panel: secondary information sits one click deeper.
 *
 * The built-in `<details>` is used: keyboard and screen reader support
 * come from the browser, and no separate state management is needed.
 */
export function CollapsiblePanel({
  title,
  description,
  defaultOpen = false,
  className,
  children,
}: {
  title: ReactNode
  description?: ReactNode
  defaultOpen?: boolean
  className?: string
  children: ReactNode
}) {
  return (
    <details className={cn('panel group', className)} open={defaultOpen}>
      <summary className="panel-header cursor-pointer list-none select-none">
        <div className="min-w-0">
          <h2 className="truncate text-sm font-semibold text-ink">
            <span className="mr-1.5 inline-block text-ink-faint transition-transform group-open:rotate-90">
              ›
            </span>
            {title}
          </h2>
          {description && <p className="mt-0.5 text-xs text-ink-muted">{description}</p>}
        </div>
      </summary>
      {children}
    </details>
  )
}

/* ---------------------------------- Badge --------------------------------- */

const badgeVariants = cva(
  'inline-flex items-center gap-1 rounded-sm border px-1.5 py-0.5 text-2xs font-medium',
  {
    variants: {
      tone: {
        neutral: 'border-line bg-surface-raised text-ink-muted',
        signal: 'border-signal/40 bg-signal/10 text-signal',
        data: 'border-data/40 bg-data/10 text-data',
        ok: 'border-ok/40 bg-ok/10 text-ok',
        warn: 'border-warn/40 bg-warn/10 text-warn',
        danger: 'border-danger/40 bg-danger/10 text-danger',
        info: 'border-info/40 bg-info/10 text-info',
        outline: 'border-line-strong bg-transparent text-ink-muted',
      },
    },
    defaultVariants: { tone: 'neutral' },
  },
)

export interface BadgeProps
  extends HTMLAttributes<HTMLSpanElement>, VariantProps<typeof badgeVariants> {}

export function Badge({ className, tone, ...props }: BadgeProps) {
  return <span className={cn(badgeVariants({ tone }), className)} {...props} />
}

/* ---------------------------------- Form ---------------------------------- */

const FieldContext = createContext<{ id: string } | null>(null)

export function Field({
  label,
  hint,
  error,
  required,
  children,
  className,
}: {
  label?: ReactNode
  hint?: ReactNode
  error?: ReactNode
  required?: boolean
  children: ReactNode
  className?: string
}) {
  const id = useId()
  return (
    <FieldContext.Provider value={{ id }}>
      <div className={cn('space-y-1.5', className)}>
        {label && (
          // `id`-label: non-native controls (such as the custom listbox)
          // link to this label with `aria-labelledby`.
          <label id={`${id}-label`} htmlFor={id} className="block text-xs font-medium text-ink">
            {label}
            {required && <span className="ml-1 text-danger">*</span>}
          </label>
        )}
        {children}
        {error ? (
          <p className="text-xs text-danger">{error}</p>
        ) : (
          hint && <p className="text-xs text-ink-faint">{hint}</p>
        )}
      </div>
    </FieldContext.Provider>
  )
}

function useFieldId(explicit?: string): string | undefined {
  const context = useContext(FieldContext)
  return explicit ?? context?.id
}

const inputClass =
  'w-full rounded-panel border border-line bg-surface-sunken px-3 py-2 text-sm text-ink placeholder:text-ink-faint transition-colors hover:border-line-strong focus:border-signal focus:outline-hidden focus:ring-1 focus:ring-signal disabled:opacity-50'

export const Input = forwardRef<HTMLInputElement, InputHTMLAttributes<HTMLInputElement>>(
  ({ className, id, ...props }, ref) => (
    <input ref={ref} id={useFieldId(id)} className={cn(inputClass, className)} {...props} />
  ),
)
Input.displayName = 'Input'

export const Textarea = forwardRef<
  HTMLTextAreaElement,
  TextareaHTMLAttributes<HTMLTextAreaElement>
>(({ className, id, ...props }, ref) => (
  <textarea
    ref={ref}
    id={useFieldId(id)}
    className={cn(inputClass, 'min-h-[80px] resize-y font-mono text-xs', className)}
    {...props}
  />
))
Textarea.displayName = 'Textarea'

/**
 * An accessible listbox is used instead of the native `<select>` (see
 * `controls.tsx`). The API stayed the same, so calling pages did not change:
 * `value`, `onChange` and `<option>` children work as expected.
 */
export function Select({ id, ...props }: SelectProps) {
  return <BaseSelect id={useFieldId(id)} {...props} />
}

/**
 * On/off settings are shown with `Switch`: the native checkbox looks different
 * on every operating system and does not match the theme. The API is kept
 * (`checked`, `onChange`), so calling pages did not change.
 */
export function Checkbox({
  label,
  className,
  ...props
}: InputHTMLAttributes<HTMLInputElement> & { label?: ReactNode }) {
  return <Switch label={label} className={className} {...props} />
}

/* ---------------------------------- Misc ---------------------------------- */

export function Spinner({ className }: { className?: string }) {
  return <Loader2 className={cn('h-4 w-4 animate-spin text-ink-muted', className)} aria-hidden />
}

export function Skeleton({ className }: { className?: string }) {
  return <div className={cn('skeleton h-4 w-full', className)} />
}

export function Code({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <code
      className={cn(
        'rounded-sm border border-line bg-surface-sunken px-1.5 py-0.5 font-mono text-2xs text-ink-muted',
        className,
      )}
    >
      {children}
    </code>
  )
}

export function Stat({
  label,
  value,
  hint,
  tone,
  className,
}: {
  label: ReactNode
  value: ReactNode
  hint?: ReactNode
  tone?: 'default' | 'ok' | 'warn' | 'danger' | 'signal'
  className?: string
}) {
  const toneClass = {
    default: 'text-ink',
    ok: 'text-ok',
    warn: 'text-warn',
    danger: 'text-danger',
    signal: 'text-signal',
  }[tone ?? 'default']
  return (
    <div className={cn('panel px-4 py-3', className)}>
      <p className="label-caps">{label}</p>
      <p className={cn('metric-value mt-1', toneClass)}>{value}</p>
      {hint && <p className="mt-1 text-xs text-ink-faint">{hint}</p>}
    </div>
  )
}

export function Progress({
  value,
  max = 100,
  tone = 'signal',
  className,
  showLabel,
}: {
  value: number
  max?: number
  tone?: 'signal' | 'ok' | 'warn' | 'danger' | 'data'
  className?: string
  showLabel?: boolean
}) {
  const ratio = max > 0 ? Math.min(1, Math.max(0, value / max)) : 0
  const bg = {
    signal: 'bg-signal',
    ok: 'bg-ok',
    warn: 'bg-warn',
    danger: 'bg-danger',
    data: 'bg-data',
  }[tone]
  return (
    <div className={cn('flex items-center gap-2', className)}>
      <div
        className="h-1.5 flex-1 overflow-hidden rounded-full bg-surface-sunken"
        role="progressbar"
        aria-valuenow={Math.round(ratio * 100)}
        aria-valuemin={0}
        aria-valuemax={100}
      >
        <div
          className={cn('h-full rounded-full transition-[width] duration-500', bg)}
          style={{ width: `${ratio * 100}%` }}
        />
      </div>
      {showLabel && (
        // The position of the percent sign depends on the language (tr "%80", en "80%");
        // it used to be "80%" in every language and contradicted "%80" in the side panel.
        <span className="w-10 shrink-0 text-right font-mono text-2xs text-ink-muted">
          {formatPercent(ratio, 0)}
        </span>
      )}
    </div>
  )
}
