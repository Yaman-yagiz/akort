import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { renderWithProviders } from '@/test/utils'
import { useUiStore } from '@/store/ui'
import { useAuthStore } from '@/store/auth'
import {
  NAV_SECTIONS,
  activeNavTarget,
  flattenNav,
  primaryItemCount,
  sectionContains,
} from './navigation'
import { SidebarNav } from './SidebarNav'
import { SystemPulse } from './SystemPulse'

/**
 * The menu went from 16 items to ~9 primary items and follows the lifecycle. These
 * tests pin that the structure does not drift back and that the badges come from
 * one light request.
 */

const PULSE = {
  running_jobs: 2,
  queued_jobs: 1,
  pending_approvals: 3,
  queue_length: 1,
  disk: { used_percent: 81.6, threshold_percent: 85, over_threshold: false },
  vram: { used_mb: 1330, total_mb: 49152 },
}

function stubFetch(urls: string[] = [], pulse: unknown = PULSE) {
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL) => {
      const url = typeof input === 'string' ? input : input.toString()
      urls.push(url)
      const body = url.includes('/dashboard/pulse') ? pulse : { items: [], total: 0 }
      return new Response(JSON.stringify(body), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      })
    }),
  )
}

beforeEach(() => {
  useUiStore.setState({ adminNavOpen: false, activeProjectId: 'p1', sidebarCollapsed: false })
  useAuthStore.setState({
    user: {
      id: 'u1',
      email: 'r@example.com',
      display_name: 'R',
      is_active: true,
      last_login_at: null,
      roles: ['researcher'],
    } as never,
  })
})
afterEach(() => vi.unstubAllGlobals())

describe('menu structure', () => {
  it('at most 9 primary items, in lifecycle order', () => {
    expect(primaryItemCount()).toBeLessThanOrEqual(9)
    expect(NAV_SECTIONS.map((section) => section.key)).toEqual([
      'home',
      'data',
      'experiment',
      'model',
      'admin',
    ])
    // The Management group is collapsible; the others are not.
    expect(NAV_SECTIONS.filter((section) => section.collapsible).map((s) => s.key)).toEqual([
      'admin',
    ])
  })

  it('Registry is not a separate item; Models covers it too', () => {
    const routes = flattenNav().map((item) => item.to)
    expect(routes).not.toContain('/app/registry')
    expect(activeNavTarget('/app/registry')).toBe('/app/models')
    expect(activeNavTarget('/app/models/versions/abc')).toBe('/app/models')
  })

  it('Compare is in the menu, under Trainings', () => {
    const runs = flattenNav().find((item) => item.to === '/app/runs')
    expect(runs?.children?.map((child) => child.to)).toEqual(['/app/sweeps', '/app/runs/compare'])
  })

  it('the longest matching route counts as active', () => {
    expect(activeNavTarget('/app')).toBe('/app')
    expect(activeNavTarget('/app/runs/compare')).toBe('/app/runs/compare')
    expect(activeNavTarget('/app/runs/123')).toBe('/app/runs')
    expect(activeNavTarget('/app/runs/new')).toBe('/app/runs')
    expect(activeNavTarget('/app/settings')).toBe('/app/settings')
  })

  it('a collapsible section is known to contain the active page', () => {
    const admin = NAV_SECTIONS.find((section) => section.key === 'admin')!
    expect(sectionContains(admin, '/app/approvals')).toBe(true)
    expect(sectionContains(admin, '/app/runs')).toBe(false)
  })
})

describe('side menu', () => {
  it('shows badges for running trainings and pending approvals', async () => {
    stubFetch()
    const { container } = renderWithProviders(<SidebarNav />, { route: '/app' })

    await waitFor(() =>
      expect(container.querySelector('[data-nav-badge="running"]')).toHaveTextContent('2'),
    )
    // Management group closed: the pending approval badge shows on the group header.
    const toggle = screen.getByRole('button', { expanded: false })
    expect(within(toggle).getByText('3')).toBeInTheDocument()
    expect(screen.queryByRole('link', { name: /approvals|onaylar/i })).not.toBeInTheDocument()
  })

  it('opens the Administration group and remembers the preference', async () => {
    stubFetch()
    const user = userEvent.setup()
    renderWithProviders(<SidebarNav />, { route: '/app' })

    await user.click(screen.getByRole('button', { expanded: false }))
    expect(useUiStore.getState().adminNavOpen).toBe(true)
    expect(await screen.findByRole('link', { name: /approvals|onaylar/i })).toBeInTheDocument()
  })

  it('if the active page is in a collapsible section the section is drawn open', async () => {
    stubFetch()
    renderWithProviders(<SidebarNav />, { route: '/app/settings' })
    const link = await screen.findByRole('link', { name: /^(settings|ayarlar)/i })
    expect(link).toHaveAttribute('aria-current', 'page')
  })

  it('sub-items (Sweeps, Compare) are also drawn with their icon', async () => {
    // Child items had an icon defined but it was not drawn; it looked like a gap in the menu.
    stubFetch()
    renderWithProviders(<SidebarNav />, { route: '/app' })
    for (const href of ['/app/sweeps', '/app/runs/compare']) {
      const link = (await screen.findAllByRole('link')).find(
        (item) => item.getAttribute('href') === href,
      )
      expect(link, href).toBeDefined()
      expect(link!.querySelector('svg'), href).not.toBeNull()
    }
  })

  it('there is a single active item: when a sub-item is selected the parent is not highlighted', async () => {
    stubFetch()
    renderWithProviders(<SidebarNav />, { route: '/app/runs/compare' })
    const current = await screen.findAllByRole('link', { current: 'page' })
    expect(current).toHaveLength(1)
    expect(current[0]).toHaveAttribute('href', '/app/runs/compare')
  })

  it('badges and the pulse come from ONE light request; the infrastructure summary is not fetched', async () => {
    const urls: string[] = []
    stubFetch(urls)
    renderWithProviders(
      <>
        <SidebarNav />
        <SystemPulse />
      </>,
      { route: '/app' },
    )
    await waitFor(() => expect(urls.some((url) => url.includes('/dashboard/pulse'))).toBe(true))
    await new Promise((resolve) => setTimeout(resolve, 0))
    expect(urls.filter((url) => url.includes('/dashboard/pulse'))).toHaveLength(1)
    expect(urls.some((url) => url.includes('/v1/infrastructure'))).toBe(false)
  })

  it('no badge is drawn when the count is zero', async () => {
    const urls: string[] = []
    stubFetch(urls, { ...PULSE, running_jobs: 0, pending_approvals: 0 })
    const { container } = renderWithProviders(<SidebarNav />, { route: '/app' })
    await waitFor(() => expect(urls.some((url) => url.includes('/dashboard/pulse'))).toBe(true))
    await new Promise((resolve) => setTimeout(resolve, 0))
    expect(container.querySelector('[data-nav-badge]')).toBeNull()
  })
})
