/**
 * The guided tour of the browser demo. Each step opens a page, points at one thing
 * on it, says what it is in two or three sentences, and links the guide chapter
 * that explains it in full. Texts are `demo.tour.<id>.title|body` in both languages.
 */
export interface TourStep {
  id: string
  /** Page to open. `:run` and `:export` are filled in from the recording (resolveRoute). */
  route: string
  /** What to point at; the first selector that matches is outlined. */
  targets: string[]
  /** In-app guide chapter (`/app/docs/<slug>`). */
  guide: string
}

export const TOUR_STEPS: TourStep[] = [
  {
    id: 'dashboard',
    route: '/app',
    targets: ['main h1', 'main'],
    guide: 'baslangic',
  },
  {
    id: 'datasets',
    route: '/app/datasets',
    targets: ['a[href$="/app/datasets"]', 'main'],
    guide: 'veri',
  },
  {
    id: 'hardware',
    route: '/app/hardware',
    targets: ['a[href$="/app/hardware"]', 'main'],
    guide: 'donanim',
  },
  {
    id: 'training',
    // The form filled in from the recorded run, so the preflight has an answer.
    route: '/app/runs/new?from=:run',
    targets: ['a[href$="/app/runs"]', 'main'],
    guide: 'egitim-nasil-calisir',
  },
  {
    id: 'run',
    route: '/app/runs/:run',
    targets: ['main'],
    guide: 'egitim-parametreleri',
  },
  {
    id: 'evaluation',
    route: '/app/evaluations',
    targets: ['a[href$="/app/evaluations"]', 'main'],
    guide: 'degerlendirme',
  },
  {
    id: 'registry',
    route: '/app/registry',
    targets: ['main'],
    guide: 'modeller',
  },
  {
    id: 'gguf',
    route: '/app/exports?export=:export',
    targets: ['[data-tour="gguf-quality"]', 'a[href$="/app/exports"]', 'main'],
    guide: 'modeller',
  },
  {
    id: 'inference',
    route: '/app/inference',
    targets: ['a[href$="/app/inference"]', 'main'],
    guide: 'cikarim',
  },
  {
    id: 'guide',
    route: '/app/docs',
    targets: ['main'],
    guide: 'baslangic',
  },
]

const UUID = '[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}'
const PLACEHOLDERS: Record<string, RegExp> = {
  // A training job with a recorded detail page.
  ':run': new RegExp(`^GET /v1/training/jobs/(${UUID})$`),
  // A finished export with a GGUF quality report.
  ':export': new RegExp(`^GET /v1/exports/(${UUID})$`),
}

/**
 * Fills the placeholders of a step's route with an id the recording holds. A step
 * whose placeholder finds nothing falls back to the list page in front of it.
 */
export function resolveRoute(route: string, recordingKeys: string[]): string {
  let resolved = route
  for (const [placeholder, pattern] of Object.entries(PLACEHOLDERS)) {
    if (!resolved.includes(placeholder)) continue
    const id = recordingKeys.map((key) => pattern.exec(key)?.[1]).find(Boolean)
    if (!id) return route.split('?')[0].replace(/\/:[a-z]+$/, '')
    resolved = resolved.replace(placeholder, id)
  }
  return resolved
}
