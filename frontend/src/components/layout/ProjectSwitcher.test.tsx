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

describe('Project switcher', () => {
  afterEach(() => useUiStore.setState({ activeProjectId: null }))

  it('an inaccessible selected project falls back to the first project in the list', async () => {
    useUiStore.setState({ activeProjectId: 'eski' })
    stubApi({ '/v1/projects': page([project('p1', 'Birinci'), project('p2', 'Ikinci')]) })
    renderWithProviders(<ProjectSwitcher />)
    await waitFor(() => expect(useUiStore.getState().activeProjectId).toBe('p1'))
  })

  it('the old selection is cleared for a user with no projects left (no storm of 403s)', async () => {
    useUiStore.setState({ activeProjectId: 'eski' })
    stubApi({ '/v1/projects': page([]) })
    renderWithProviders(<ProjectSwitcher />)
    await waitFor(() => expect(useUiStore.getState().activeProjectId).toBeNull())
  })

  it('an accessible selection is kept', async () => {
    useUiStore.setState({ activeProjectId: 'p2' })
    const { calls } = stubApi({
      '/v1/projects': page([project('p1', 'Birinci'), project('p2', 'Ikinci')]),
    })
    renderWithProviders(<ProjectSwitcher />)
    await waitFor(() => expect(calls.some((call) => call.path === '/v1/projects')).toBe(true))
    await waitFor(() => expect(useUiStore.getState().activeProjectId).toBe('p2'))
  })
})
