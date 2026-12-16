import { waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'
import { ProjectSwitcher } from './ProjectSwitcher'
import { page, stubApi } from '@/components/domain/lifecycle.testing'
import { useUiStore } from '@/store/ui'
import { renderWithProviders } from '@/test/utils'

const project = (id: string, name: string) => ({
  id,
  name,
  domain: 'general',
  description: null,
  archived_at: null,
  created_at: '2026-10-25T10:00:00Z',
})

describe('Proje secici', () => {
  afterEach(() => useUiStore.setState({ activeProjectId: null }))

  it('erisilemeyen secili proje listedeki ilk projeye doner', async () => {
    useUiStore.setState({ activeProjectId: 'eski' })
    stubApi({ '/v1/projects': page([project('p1', 'Birinci'), project('p2', 'Ikinci')]) })
    renderWithProviders(<ProjectSwitcher />)
    await waitFor(() => expect(useUiStore.getState().activeProjectId).toBe('p1'))
  })

  it('hic projesi kalmayan kullanicida eski secim temizlenir (403 yagmuru olmaz)', async () => {
    useUiStore.setState({ activeProjectId: 'eski' })
    stubApi({ '/v1/projects': page([]) })
    renderWithProviders(<ProjectSwitcher />)
    await waitFor(() => expect(useUiStore.getState().activeProjectId).toBeNull())
  })

  it('erisilebilen secim korunur', async () => {
    useUiStore.setState({ activeProjectId: 'p2' })
    const { calls } = stubApi({
      '/v1/projects': page([project('p1', 'Birinci'), project('p2', 'Ikinci')]),
    })
    renderWithProviders(<ProjectSwitcher />)
    await waitFor(() => expect(calls.some((call) => call.path === '/v1/projects')).toBe(true))
    await waitFor(() => expect(useUiStore.getState().activeProjectId).toBe('p2'))
  })
})
