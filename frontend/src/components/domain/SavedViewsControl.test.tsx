import { screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { SavedViewsControl } from './SavedViewsControl'
import { apiError, stubApi, type RecordedCall } from './lifecycle.testing'
import { useToastStore } from '@/components/ui/feedback'
import i18n from '@/i18n'
import type { SavedView } from '@/lib/types'
import { renderWithProviders } from '@/test/utils'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

const VIEW: SavedView = {
  id: 'v1',
  page: 'runs',
  name: 'Basarisiz SFT',
  params_json: { status: 'failed', template: 'llm-sft-lora' },
  created_at: '2026-10-20T10:00:00Z',
}

function mount(views: SavedView[], routes: Record<string, unknown> = {}) {
  const api = stubApi({ 'GET /v1/saved-views': () => views, ...routes })
  const onApply = vi.fn()
  renderWithProviders(
    <SavedViewsControl page="runs" current={{ status: 'running' }} onApply={onApply} />,
  )
  return { ...api, onApply }
}

const picker = () => screen.getByRole('button', { name: t('views.title') })
const lastToast = () => useToastStore.getState().toasts.at(-1)

describe('SavedViewsControl', () => {
  beforeEach(() => {
    vi.unstubAllGlobals()
    useToastStore.setState({ toasts: [] })
  })

  it("choosing a saved view changes the page's filters to it", async () => {
    const { calls, onApply } = mount([VIEW])
    await userEvent.click(picker())
    await userEvent.click(await screen.findByRole('option', { name: VIEW.name }))
    expect(onApply).toHaveBeenCalledWith(VIEW.params_json)
    expect(picker()).toHaveTextContent(VIEW.name)
    expect(calls[0]?.query.get('page')).toBe('runs')
  })

  it('a view is saved: page, name and current filters are sent; a notification appears, the new view is selected', async () => {
    const views: SavedView[] = []
    const { calls } = mount(views, {
      'POST /v1/saved-views': (call: RecordedCall) => {
        const body = call.body as { name: string; params: Record<string, unknown> }
        const created = { ...VIEW, id: 'v2', name: body.name, params_json: body.params }
        views.push(created)
        return created
      },
    })
    await userEvent.click(screen.getByRole('button', { name: t('views.save') }))
    const name = screen.getByRole('textbox', { name: t('views.name') })
    // An empty name is not saved.
    await userEvent.type(name, '   {Enter}')
    expect(calls.some((call) => call.method === 'POST')).toBe(false)
    await userEvent.clear(name)
    await userEvent.type(name, ' Calisanlar {Enter}')

    await waitFor(() => expect(lastToast()).toMatchObject({ tone: 'ok', title: t('views.saved') }))
    expect(calls.find((call) => call.method === 'POST')?.body).toEqual({
      page: 'runs',
      name: 'Calisanlar',
      params: { status: 'running' },
    })
    // The name field closes and the saved view comes selected.
    expect(screen.queryByRole('textbox', { name: t('views.name') })).toBeNull()
    await waitFor(() => expect(picker()).toHaveTextContent('Calisanlar'))
    expect(screen.getByRole('button', { name: t('views.delete') })).toBeInTheDocument()
  })

  it('a save rejection is reported with its reason, the name field stays open', async () => {
    mount([], {
      'POST /v1/saved-views': apiError(409, 'view_limit_for_test', 'En fazla 20 gorunum.'),
    })
    await userEvent.click(screen.getByRole('button', { name: t('views.save') }))
    await userEvent.type(screen.getByRole('textbox', { name: t('views.name') }), 'Yeni')
    await userEvent.click(screen.getByRole('button', { name: t('app.save') }))
    await waitFor(() =>
      expect(lastToast()).toMatchObject({
        tone: 'danger',
        title: t('views.saveFailed'),
        description: 'En fazla 20 gorunum.',
      }),
    )
    expect(screen.getByRole('textbox', { name: t('views.name') })).toHaveValue('Yeni')
  })

  it('the selected view is deleted; a rejection is reported and the selection is kept', async () => {
    const views = [{ ...VIEW }]
    let refuse = true
    const { calls } = mount(views, {
      'DELETE /v1/saved-views/v1': () => {
        if (refuse) return apiError(403, 'not_owner_for_test', 'Bu gorunum sizin degil.')
        views.splice(0, 1)
        return {}
      },
    })
    await userEvent.click(picker())
    await userEvent.click(await screen.findByRole('option', { name: VIEW.name }))
    await userEvent.click(screen.getByRole('button', { name: t('views.delete') }))
    await waitFor(() =>
      expect(lastToast()).toMatchObject({
        tone: 'danger',
        title: t('views.deleteFailed'),
        description: 'Bu gorunum sizin degil.',
      }),
    )
    expect(picker()).toHaveTextContent(VIEW.name)

    refuse = false
    await userEvent.click(screen.getByRole('button', { name: t('views.delete') }))
    await waitFor(() => expect(picker()).toHaveTextContent(t('views.title')))
    expect(screen.queryByRole('button', { name: t('views.delete') })).toBeNull()
    expect(calls.filter((call) => call.method === 'DELETE')).toHaveLength(2)
  })
})
