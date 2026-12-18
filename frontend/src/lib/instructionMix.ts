/**
 * Instruction-preserving mix: template fields and the row count rule
 * (same as backend/app/services/instruction_mix.py and training/common/sft.py).
 */

/** Template fields (backend/app/templates/llm_sft_lora.py). */
export const MIX_VERSION_FIELD = 'instruction_mix_dataset_version_id'
export const MIX_RATIO_FIELD = 'instruction_mix_ratio'
export const MIX_FORMATS = new Set(['instruction', 'messages', 'sharegpt'])
export const INSTRUCTION_MIX_GUIDE =
  '/app/docs/egitim-parametreleri#talimat-koruma-karisimi-instruction-mix'

/** Python's `round`: halves go to EVEN (2,5 -> 2). `Math.round` rounds up. */
export function roundHalfEven(value: number): number {
  const rounded = Math.round(value)
  return Math.abs(value % 1) === 0.5 && rounded % 2 !== 0 ? rounded - 1 : rounded
}

/** Same rule as `common.sft.mix_count`: the general share in the result set is `ratio`. */
export function mixCount(domainRows: number, ratio: number, available: number): number {
  if (domainRows <= 0 || ratio <= 0 || available <= 0) return 0
  return Math.max(0, Math.min(roundHalfEven((domainRows * ratio) / (1 - ratio)), available))
}
