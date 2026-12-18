import { cn } from '@/lib/utils'

/**
 * The Akort mark: a tuning fork (A440, the reference pitch instruments are tuned to)
 * with its vibration lines. One definition for the sidebar, sign-in and landing page;
 * the stand-alone SVGs live in `docs/assets/` and `public/favicon.svg`.
 */
export function BrandMark({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 32 32" className={cn('h-5 w-5', className)} aria-hidden>
      <path
        d="M11 4.5V15a5 5 0 0 0 10 0V4.5M16 20v7.5"
        fill="none"
        stroke="hsl(var(--signal))"
        strokeWidth="2.8"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path
        d="M6.6 7.2q-1.9 3.3 0 6.6M25.4 7.2q1.9 3.3 0 6.6"
        fill="none"
        stroke="hsl(var(--data))"
        strokeWidth="2"
        strokeLinecap="round"
      />
    </svg>
  )
}
