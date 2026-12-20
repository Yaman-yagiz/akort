import { screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { Route, Routes, useLocation } from 'react-router-dom'
import { renderWithProviders } from '@/test/utils'
import { DemoTour } from './DemoTour'
import { installDemoFetch } from './demoApi'
import { TOUR_STEPS } from './tourSteps'

const RUN = '11111111-2222-3333-4444-555555555555'

function Where() {
  const location = useLocation()
  return <p data-testid="where">{location.pathname + location.search}</p>
}

function Harness() {
  return (
    <>
      <Routes>
        <Route
          path="*"
          element={
            <main>
              <h1>Page</h1>
              <Where />
            </main>
          }
        />
      </Routes>
      <DemoTour />
    </>
  )
}

const realFetch = window.fetch

beforeEach(() => {
  sessionStorage.clear()
  installDemoFetch({ [`GET /v1/training/jobs/${RUN}`]: { status: 200, body: { id: RUN } } }, '/api')
})

afterEach(() => {
  window.fetch = realFetch
})

describe('demo tour', () => {
  it('says what the demo is and walks the steps, opening each page', async () => {
    const user = userEvent.setup()
    renderWithProviders(<Harness />, { route: '/app' })

    expect(screen.getByText(/Nothing runs here/)).toBeInTheDocument()
    const dialog = screen.getByRole('dialog', { name: 'Guided tour' })
    expect(dialog).toHaveTextContent(`Step 1 of ${TOUR_STEPS.length}`)
    expect(screen.getByRole('button', { name: 'Back' })).toBeDisabled()

    // The guide link of the step and the install link.
    expect(screen.getByRole('link', { name: 'Read more in the guide' })).toHaveAttribute(
      'href',
      '/app/docs/baslangic',
    )
    expect(screen.getByRole('link', { name: 'Install Akort' })).toHaveAttribute(
      'href',
      expect.stringContaining('github.com/Yaman-yagiz/akort'),
    )

    await user.click(screen.getByRole('button', { name: 'Next' }))
    expect(screen.getByTestId('where')).toHaveTextContent('/app/datasets')
    expect(dialog).toHaveTextContent(`Step 2 of ${TOUR_STEPS.length}`)

    // The run step opens the recorded run.
    for (let step = 1; step < TOUR_STEPS.findIndex((s) => s.id === 'run'); step += 1) {
      await user.click(screen.getByRole('button', { name: 'Next' }))
    }
    expect(screen.getByTestId('where')).toHaveTextContent(`/app/runs/${RUN}`)

    // An export the recording does not hold: the list page opens instead.
    while (!screen.getByRole('dialog').textContent?.includes('GGUF with measured quality')) {
      await user.click(screen.getByRole('button', { name: 'Next' }))
    }
    expect(screen.getByTestId('where')).toHaveTextContent(/^\/app\/exports$/)
  })

  it('outlines what the step points at, and only while the tour is open', async () => {
    const user = userEvent.setup()
    renderWithProviders(<Harness />, { route: '/app' })
    const heading = screen.getByRole('heading', { name: 'Page' })
    await waitFor(() => expect(heading).toHaveClass('ring-2'))

    await user.click(screen.getByRole('button', { name: 'Close' }))
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
    expect(heading).not.toHaveClass('ring-2')
  })

  it('remembers where the visitor was, and reopens there', async () => {
    const user = userEvent.setup()
    const { unmount } = renderWithProviders(<Harness />, { route: '/app' })
    await user.click(screen.getByRole('button', { name: 'Next' }))
    await user.click(screen.getByRole('button', { name: 'Close' }))
    unmount()

    renderWithProviders(<Harness />, { route: '/app/datasets' })
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Take the tour' }))
    expect(screen.getByRole('dialog')).toHaveTextContent(`Step 2 of ${TOUR_STEPS.length}`)
  })

  it('finishes on the last step and starts over next time', async () => {
    sessionStorage.setItem(
      'akort-demo-tour',
      JSON.stringify({ open: true, step: TOUR_STEPS.length - 1 }),
    )
    const user = userEvent.setup()
    renderWithProviders(<Harness />, { route: '/app/docs' })
    await user.click(screen.getByRole('button', { name: 'Finish' }))
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Take the tour' }))
    expect(screen.getByRole('dialog')).toHaveTextContent(`Step 1 of ${TOUR_STEPS.length}`)
  })
})
