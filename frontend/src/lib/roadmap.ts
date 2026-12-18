import type { DashboardLifecycle } from './types'

/**
 * The "Ilk modelinize 5 adim" (5 steps to your first model) roadmap (Dashboard).
 *
 * Step states are computed ONLY from real records counted by the server; there
 * is no fake progress. The first missing step becomes `current` and carries the
 * single primary action; the following ones stay `locked` ("first X").
 */

export type RoadmapStepKey = 'project' | 'data' | 'train' | 'evaluate' | 'export'
export type RoadmapStepState = 'done' | 'current' | 'locked'

export interface RoadmapStep {
  key: RoadmapStepKey
  state: RoadmapStepState
  /** Number of records that complete the step (0/1 for the project step). */
  count: number
  /** Where the primary action leads. */
  href: string
  /** Step-specific state: e.g. there is data but no ready version. */
  variant?: 'pendingValidation' | 'noVersion'
}

export interface RoadmapInput {
  hasProject: boolean
  /** An old server does not send this field; then the roadmap is not drawn. */
  lifecycle: DashboardLifecycle | null | undefined
  /** Number of datasets in the project (ready or not). */
  datasetCount: number
}

export interface Roadmap {
  steps: RoadmapStep[]
  done: number
  next: RoadmapStep | null
  complete: boolean
}

export const ROADMAP_ORDER: RoadmapStepKey[] = ['project', 'data', 'train', 'evaluate', 'export']

export function computeRoadmap(input: RoadmapInput): Roadmap | null {
  const { lifecycle } = input
  if (!input.hasProject) {
    // Without a project the counts of the later steps are meaningless.
    const steps = ROADMAP_ORDER.map<RoadmapStep>((key, index) => ({
      key,
      state: index === 0 ? 'current' : 'locked',
      count: 0,
      href: HREFS[key],
    }))
    return { steps, done: 0, next: steps[0], complete: false }
  }
  if (!lifecycle) return null

  const counts: Record<RoadmapStepKey, number> = {
    project: 1,
    data: lifecycle.ready_datasets,
    train: lifecycle.completed_runs,
    evaluate: lifecycle.completed_evaluations,
    export: lifecycle.completed_exports,
  }

  let currentAssigned = false
  const steps = ROADMAP_ORDER.map<RoadmapStep>((key) => {
    const count = counts[key]
    let state: RoadmapStepState
    if (count > 0) state = 'done'
    else if (!currentAssigned) {
      state = 'current'
      currentAssigned = true
    } else state = 'locked'
    const step: RoadmapStep = { key, state, count, href: HREFS[key] }
    if (key === 'data' && count === 0 && input.datasetCount > 0) {
      // There are datasets but none is ready: what is needed is to finish
      // validation, not to upload new data.
      step.variant = 'pendingValidation'
      step.href = '/app/datasets'
    }
    if (key === 'export' && count === 0 && lifecycle.model_versions === 0) {
      // Export needs a model version; without a version the path goes through training.
      step.variant = 'noVersion'
      step.href = '/app/runs'
    }
    return step
  })
  const done = steps.filter((step) => step.state === 'done').length
  return {
    steps,
    done,
    next: steps.find((step) => step.state === 'current') ?? null,
    complete: done === steps.length,
  }
}

const HREFS: Record<RoadmapStepKey, string> = {
  project: '/app/projects',
  data: '/app/datasets/new',
  train: '/app/runs/new',
  evaluate: '/app/evaluations',
  export: '/app/registry',
}
