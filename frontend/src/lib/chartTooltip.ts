/**
 * Recharts 3 passes tooltip formatters the value as `ValueType | undefined` and
 * the label as `ReactNode`. The charts here only draw numbers; the value is
 * converted to a number before formatting.
 */
export function tooltipNumber(value: unknown): number {
  return typeof value === 'number' ? value : Number(value)
}

/** Series name (`string | number | undefined` in Recharts 3). */
export function tooltipName(name: unknown): string {
  return name === undefined || name === null ? '' : String(name)
}
