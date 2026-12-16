import { ApiError } from './api'

/**
 * Iki adimli dogrulama yardimcilari (bilesen disi): kod alaninin
 * gonderilebilirligi ve hata metni.
 */

/** 6 haneli dogrulayici kodu ya da 10 karakterli kurtarma kodu (tire/bosluk serbest). */
export function codeReady(code: string, recovery: boolean): boolean {
  const cleaned = code.replace(/[\s-]/g, '')
  return recovery ? cleaned.length === 10 : /^\d{6}$/.test(cleaned)
}

export function errorText(exception: unknown, fallback: string): string {
  return exception instanceof ApiError ? exception.message : fallback
}
