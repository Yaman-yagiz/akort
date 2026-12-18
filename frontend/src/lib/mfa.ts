import { ApiError } from './api'

/**
 * Two-step verification helpers (outside components): whether the code field
 * can be submitted, and the error text.
 */

/** A 6-digit authenticator code or a 10-character recovery code (dashes/spaces allowed). */
export function codeReady(code: string, recovery: boolean): boolean {
  const cleaned = code.replace(/[\s-]/g, '')
  return recovery ? cleaned.length === 10 : /^\d{6}$/.test(cleaned)
}

export function errorText(exception: unknown, fallback: string): string {
  return exception instanceof ApiError ? exception.message : fallback
}
