/**
 * Shape-preserving downsampling (min/max buckets) - the same rule as
 * `backend/app/services/metric_sampling.py` on the server.
 *
 * The series is split into buckets with an equal number of points; from each
 * bucket the smallest and largest value are taken (in order). The first and last
 * points are ALWAYS kept; the output does not exceed `maxPoints`. Taking every
 * k-th point or averaging would erase one-step spikes such as loss explosions
 * from the chart.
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
 * Appends new points to a bounded array; when the bound is exceeded the array
 * is downsampled, keeping its shape, to HALF the bound. So each append stays
 * O(bound) and the array does not grow without limit on the live stream
 * (copying the whole series on every event was O(n^2) over a run).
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
