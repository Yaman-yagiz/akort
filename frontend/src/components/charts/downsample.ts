/**
 * Sekil koruyan seyreltme (min/max kovalari) - sunucudaki
 * `backend/app/services/metric_sampling.py` ile ayni kural.
 *
 * Seri esit sayida noktadan olusan kovalara bolunur; her kovadan en kucuk ve
 * en buyuk deger (sirasiyla) alinir. Ilk ve son nokta HER ZAMAN korunur, cikti
 * `maxPoints`'i asmaz. Her k'inci noktayi almak ya da ortalamak kayip
 * patlamasi gibi tek adimlik sivrileri grafikten silerdi.
 */

export const MIN_POINTS = 4

export function downsampleMinMax<T>(
  points: readonly T[],
  maxPoints: number,
  value: (point: T) => number,
): T[] {
  const count = points.length
  const limit = Math.max(MIN_POINTS, Math.floor(maxPoints))
  if (count <= limit) return points.slice()

  const buckets = Math.floor((limit - 2) / 2)
  const interior = count - 2
  const out: T[] = [points[0]!]
  for (let bucket = 0; bucket < buckets; bucket += 1) {
    const start = 1 + Math.floor((bucket * interior) / buckets)
    const end = 1 + Math.floor(((bucket + 1) * interior) / buckets)
    if (start >= end) continue
    let low = start
    let high = start
    let lowValue = value(points[start]!)
    let highValue = lowValue
    for (let index = start + 1; index < end; index += 1) {
      const current = value(points[index]!)
      if (current < lowValue) {
        low = index
        lowValue = current
      } else if (current > highValue) {
        high = index
        highValue = current
      }
    }
    if (low === high) {
      out.push(points[low]!)
    } else {
      out.push(points[Math.min(low, high)]!, points[Math.max(low, high)]!)
    }
  }
  out.push(points[count - 1]!)
  return out
}

/**
 * Sinirli bir diziye yeni noktalari ekler; sinir asilirsa dizi, sekli
 * korunarak sinirin YARISINA seyreltilir. Boylece her ekleme O(sinir) kalir
 * ve canli akista dizi sinirsiz buyumez (her olayda tum seriyi kopyalamak
 * kosu boyunca O(n^2) idi).
 */
export function appendBounded<T>(
  series: readonly T[],
  added: readonly T[],
  cap: number,
  value: (point: T) => number,
): T[] {
  const merged = series.concat(added)
  if (merged.length <= cap) return merged
  return downsampleMinMax(merged, Math.max(MIN_POINTS, Math.floor(cap / 2)), value)
}
