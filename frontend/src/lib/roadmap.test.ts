import { describe, expect, it } from 'vitest'
import { computeRoadmap } from './roadmap'
import type { DashboardLifecycle } from './types'

/**
 * Roadmap steps are computed ONLY from real counts. The first missing step
 * becomes `current` (a single primary action), the following ones `locked`.
 */

const EMPTY: DashboardLifecycle = {
  ready_datasets: 0,
  completed_runs: 0,
  completed_evaluations: 0,
  model_versions: 0,
  completed_exports: 0,
}

function states(lifecycle: Partial<DashboardLifecycle>, datasetCount = 0) {
  const roadmap = computeRoadmap({
    hasProject: true,
    lifecycle: { ...EMPTY, ...lifecycle },
    datasetCount,
  })!
  return Object.fromEntries(roadmap.steps.map((step) => [step.key, step.state]))
}

describe('roadmap', () => {
  it('with no project the first step is creating a project', () => {
    const roadmap = computeRoadmap({ hasProject: false, lifecycle: undefined, datasetCount: 0 })!
    expect(roadmap.next?.key).toBe('project')
    expect(roadmap.next?.href).toBe('/app/projects')
    expect(roadmap.steps.filter((step) => step.state === 'locked')).toHaveLength(4)
    expect(roadmap.done).toBe(0)
  })

  it('in an empty project the next step is a dataset', () => {
    const roadmap = computeRoadmap({ hasProject: true, lifecycle: EMPTY, datasetCount: 0 })!
    expect(roadmap.done).toBe(1)
    expect(roadmap.next?.key).toBe('data')
    expect(roadmap.next?.href).toBe('/app/datasets/new')
    expect(states({})).toEqual({
      project: 'done',
      data: 'current',
      train: 'locked',
      evaluate: 'locked',
      export: 'locked',
    })
  })

  it('with data but no ready version it points to validation', () => {
    const roadmap = computeRoadmap({ hasProject: true, lifecycle: EMPTY, datasetCount: 2 })!
    expect(roadmap.next?.key).toBe('data')
    expect(roadmap.next?.variant).toBe('pendingValidation')
    expect(roadmap.next?.href).toBe('/app/datasets')
  })

  it('with ready data the next step is training', () => {
    expect(states({ ready_datasets: 3 }, 3)).toEqual({
      project: 'done',
      data: 'done',
      train: 'current',
      evaluate: 'locked',
      export: 'locked',
    })
  })

  it('with a completed training the next step is evaluation', () => {
    const roadmap = computeRoadmap({
      hasProject: true,
      lifecycle: { ...EMPTY, ready_datasets: 1, completed_runs: 2, model_versions: 1 },
      datasetCount: 1,
    })!
    expect(roadmap.next?.key).toBe('evaluate')
    expect(roadmap.steps.find((step) => step.key === 'train')?.count).toBe(2)
  })

  it('without a version the export step points to trainings', () => {
    const roadmap = computeRoadmap({
      hasProject: true,
      lifecycle: { ...EMPTY, ready_datasets: 1, completed_runs: 1, completed_evaluations: 1 },
      datasetCount: 1,
    })!
    expect(roadmap.next?.key).toBe('export')
    expect(roadmap.next?.variant).toBe('noVersion')
  })

  it('when all five steps are done the card drops to the completed state', () => {
    const roadmap = computeRoadmap({
      hasProject: true,
      lifecycle: {
        ready_datasets: 1,
        completed_runs: 1,
        completed_evaluations: 1,
        model_versions: 1,
        completed_exports: 1,
      },
      datasetCount: 1,
    })!
    expect(roadmap.complete).toBe(true)
    expect(roadmap.next).toBeNull()
  })

  it('the first missing step stays current even if a later step is done', () => {
    // Export done but no evaluation: the next step is evaluation.
    expect(
      states({ ready_datasets: 1, completed_runs: 1, model_versions: 1, completed_exports: 1 }, 1),
    ).toMatchObject({ evaluate: 'current', export: 'done' })
  })

  it('no invented state when the server does not send the counts', () => {
    expect(computeRoadmap({ hasProject: true, lifecycle: undefined, datasetCount: 0 })).toBeNull()
  })
})
