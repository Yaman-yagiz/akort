/**
 * Recharts 3 ipucu bicimleyicilerine degeri `ValueType | undefined`, etiketi
 * `ReactNode` olarak verir. Buradaki grafikler yalnizca sayi cizer; deger
 * bicimlenmeden once sayiya cevrilir.
 */
export function tooltipNumber(value: unknown): number {
  return typeof value === 'number' ? value : Number(value)
}

/** Seri adi (Recharts 3'te `string | number | undefined`). */
export function tooltipName(name: unknown): string {
  return name === undefined || name === null ? '' : String(name)
}
