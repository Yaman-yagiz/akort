import { fireEvent, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { LogViewer } from './LogViewer'
import i18n from '@/i18n'
import { renderWithProviders, stubElementSize } from '@/test/utils'
import type { LogLine } from '@/lib/types'

const LINES: LogLine[] = [
  { ts: '2026-09-27T10:00:00Z', level: 'INFO', seq: 1, message: 'Model yukleniyor' },
  { ts: '2026-09-27T10:00:01Z', level: 'ERROR', seq: 2, message: 'CUDA OOM: out of memory' },
  { ts: '2026-09-27T10:00:02Z', level: 'INFO', seq: 3, message: "{'loss': 1.2, 'oom_retry': 0}" },
]

describe('LogViewer', () => {
  // Elements have size 0 in jsdom; it is pinned for the virtualized list.
  let restoreSize: () => void
  beforeEach(() => {
    restoreSize = stubElementSize(800, 420)
  })
  afterEach(() => {
    restoreSize()
    vi.restoreAllMocks()
  })

  it('matching text is highlighted in a search; non-matching lines drop out of the list', async () => {
    renderWithProviders(
      <LogViewer lines={LINES} autoScroll={false} onAutoScrollChange={() => {}} />,
    )
    expect(screen.getByText('Model yukleniyor')).toBeInTheDocument()
    expect(document.querySelectorAll('[data-log-match]')).toHaveLength(0)

    await userEvent.type(screen.getByPlaceholderText(i18n.t('training.logSearch')), 'oom')

    const marks = [...document.querySelectorAll('mark[data-log-match]')]
    expect(marks.map((mark) => mark.textContent)).toEqual(['OOM', 'oom'])
    expect(screen.queryByText('Model yukleniyor')).toBeNull()
    // The rest of the line stays readable too.
    expect(marks[0]!.parentElement).toHaveTextContent('CUDA OOM: out of memory')
  })

  it('on a progress bar line only the last update is shown and searched', async () => {
    const progress: LogLine = {
      ts: '2026-09-27T10:00:03Z',
      level: 'INFO',
      seq: 4,
      message: ' 4%|4  | 9/225 [00:05<02:10]\r100%|##########| 225/225 [02:14<00:00]',
    }
    renderWithProviders(
      <LogViewer lines={[progress]} autoScroll={false} onAutoScrollChange={() => {}} />,
    )
    expect(screen.getByText('100%|##########| 225/225 [02:14<00:00]')).toBeInTheDocument()
    expect(screen.queryByText(/9\/225/)).toBeNull()

    await userEvent.type(screen.getByPlaceholderText(i18n.t('training.logSearch')), '9/225')
    expect(screen.queryByText(/225\/225/)).toBeNull()
  })

  it('the level filter shows only that level; the counter updates', async () => {
    renderWithProviders(
      <LogViewer lines={LINES} autoScroll={false} onAutoScrollChange={() => {}} />,
    )
    // The line counter is next to the auto-scroll button.
    const counter = () =>
      screen.getByRole('button', { name: i18n.t('training.autoScroll') }).nextElementSibling
    expect(counter()).toHaveTextContent('3')
    await userEvent.click(screen.getByRole('button', { name: i18n.t('training.logLevel') }))
    await userEvent.click(await screen.findByRole('option', { name: 'ERROR' }))
    expect(screen.getByText('CUDA OOM: out of memory')).toBeInTheDocument()
    expect(screen.queryByText('Model yukleniyor')).toBeNull()
    expect(counter()).toHaveTextContent('1')
  })

  it('the auto-scroll button turns it on/off; it turns off by itself when the user scrolls', async () => {
    const onAutoScrollChange = vi.fn()
    const { container, rerender } = renderWithProviders(
      <LogViewer lines={LINES} autoScroll onAutoScrollChange={onAutoScrollChange} />,
    )
    const toggle = screen.getByRole('button', { name: i18n.t('training.autoScroll') })
    await userEvent.click(toggle)
    expect(onAutoScrollChange).toHaveBeenLastCalledWith(false)

    // When the user scrolls up with the wheel, following stops.
    const scroller = container.querySelector('.overflow-auto') as HTMLElement
    fireEvent.wheel(scroller)
    expect(onAutoScrollChange).toHaveBeenCalledTimes(2)
    expect(onAutoScrollChange).toHaveBeenLastCalledWith(false)

    // When following is already off, scrolling changes nothing; the button turns it back on.
    rerender(<LogViewer lines={LINES} autoScroll={false} onAutoScrollChange={onAutoScrollChange} />)
    fireEvent.wheel(scroller)
    expect(onAutoScrollChange).toHaveBeenCalledTimes(2)
    await userEvent.click(toggle)
    expect(onAutoScrollChange).toHaveBeenLastCalledWith(true)
  })
})
