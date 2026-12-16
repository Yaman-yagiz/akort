import type { DashboardLifecycle } from './types'

/**
 * "Ilk modelinize 5 adim" yol haritasi (Panel).
 *
 * Adim durumlari YALNIZCA sunucunun saydigi gercek kayitlardan hesaplanir;
 * sahte ilerleme yoktur. Ilk eksik adim `current` olur ve tek birincil
 * eylemi tasir; sonrakiler `locked` kalir ("once X").
 */

export type RoadmapStepKey = 'project' | 'data' | 'train' | 'evaluate' | 'export'
export type RoadmapStepState = 'done' | 'current' | 'locked'

export interface RoadmapStep {
  key: RoadmapStepKey
  state: RoadmapStepState
  /** Adimi tamamlayan kayit sayisi (proje adiminda 0/1). */
  count: number
  /** Birincil eylemin gidecegi yer. */
  href: string
  /** Adima ozgu durum: ornegin veri var ama hazir versiyon yok. */
  variant?: 'pendingValidation' | 'noVersion'
}

export interface RoadmapInput {
  hasProject: boolean
  /** Eski sunucu bu alani gondermez; o zaman yol haritasi cizilmez. */
  lifecycle: DashboardLifecycle | null | undefined
  /** Projede (hazir olsun olmasin) veri seti sayisi. */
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
    // Proje yoksa sonraki adimlarin sayilari anlamsizdir.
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
      // Veri seti var ama hicbiri hazir degil: yeni veri yuklemek degil,
      // dogrulamayi tamamlamak gerekir.
      step.variant = 'pendingValidation'
      step.href = '/app/datasets'
    }
    if (key === 'export' && count === 0 && lifecycle.model_versions === 0) {
      // Disa aktarim bir model versiyonu ister; versiyon yoksa yol egitimden gecer.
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
