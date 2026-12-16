import { describe, expect, it } from 'vitest'
import { computeRoadmap } from './roadmap'
import type { DashboardLifecycle } from './types'

/**
 * Yol haritasi adimlari YALNIZCA gercek sayilardan hesaplanir. Ilk eksik
 * adim `current` olur (tek birincil eylem), sonrakiler `locked`.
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

describe('yol haritasi', () => {
  it('proje yoksa ilk adim proje olusturmaktir', () => {
    const roadmap = computeRoadmap({ hasProject: false, lifecycle: undefined, datasetCount: 0 })!
    expect(roadmap.next?.key).toBe('project')
    expect(roadmap.next?.href).toBe('/app/projects')
    expect(roadmap.steps.filter((step) => step.state === 'locked')).toHaveLength(4)
    expect(roadmap.done).toBe(0)
  })

  it('bos projede siradaki adim veri setidir', () => {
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

  it('veri var ama hazir versiyon yoksa dogrulamaya yonlendirir', () => {
    const roadmap = computeRoadmap({ hasProject: true, lifecycle: EMPTY, datasetCount: 2 })!
    expect(roadmap.next?.key).toBe('data')
    expect(roadmap.next?.variant).toBe('pendingValidation')
    expect(roadmap.next?.href).toBe('/app/datasets')
  })

  it('hazir veri varsa siradaki adim egitimdir', () => {
    expect(states({ ready_datasets: 3 }, 3)).toEqual({
      project: 'done',
      data: 'done',
      train: 'current',
      evaluate: 'locked',
      export: 'locked',
    })
  })

  it('tamamlanmis egitim varsa siradaki adim degerlendirmedir', () => {
    const roadmap = computeRoadmap({
      hasProject: true,
      lifecycle: { ...EMPTY, ready_datasets: 1, completed_runs: 2, model_versions: 1 },
      datasetCount: 1,
    })!
    expect(roadmap.next?.key).toBe('evaluate')
    expect(roadmap.steps.find((step) => step.key === 'train')?.count).toBe(2)
  })

  it('versiyon yoksa disa aktarim adimi egitimlere yonlendirir', () => {
    const roadmap = computeRoadmap({
      hasProject: true,
      lifecycle: { ...EMPTY, ready_datasets: 1, completed_runs: 1, completed_evaluations: 1 },
      datasetCount: 1,
    })!
    expect(roadmap.next?.key).toBe('export')
    expect(roadmap.next?.variant).toBe('noVersion')
  })

  it('bes adim tamamsa kart tamamlandi durumuna iner', () => {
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

  it('sonraki adim tamam olsa bile ilk eksik adim current kalir', () => {
    // Disa aktarim yapilmis ama degerlendirme yok: siradaki adim degerlendirme.
    expect(
      states({ ready_datasets: 1, completed_runs: 1, model_versions: 1, completed_exports: 1 }, 1),
    ).toMatchObject({ evaluate: 'current', export: 'done' })
  })

  it('sunucu sayilari gondermiyorsa uydurma durum uretilmez', () => {
    expect(computeRoadmap({ hasProject: true, lifecycle: undefined, datasetCount: 0 })).toBeNull()
  })
})
