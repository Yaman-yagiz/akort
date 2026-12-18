import { act, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { useUiStore } from '@/store/ui'
import { DataTable, Pagination, type Column } from './table'

interface Row {
  id: string
  name: string
  size: number
}

const COLUMNS: Column<Row>[] = [
  { key: 'name', header: 'Ad', cell: (row) => row.name, primary: true },
  { key: 'size', header: 'Boyut', cell: (row) => row.size, align: 'right' },
  { key: 'extra', header: 'Ek', cell: () => 'gizli', hideOnMobile: true },
]

const ROWS: Row[] = [
  { id: '1', name: 'alfa', size: 10 },
  { id: '2', name: 'beta', size: 20 },
]

/** jsdom has no `matchMedia`; narrow/wide screens are simulated. */
function setViewport(narrow: boolean) {
  vi.stubGlobal(
    'matchMedia',
    vi.fn((query: string) => ({
      matches: narrow,
      media: query,
      addEventListener: () => {},
      removeEventListener: () => {},
    })),
  )
}

afterEach(() => vi.unstubAllGlobals())

describe('DataTable', () => {
  it('is drawn as a table on a wide screen', () => {
    setViewport(false)
    render(<DataTable columns={COLUMNS} rows={ROWS} rowKey={(row) => row.id} />)
    expect(screen.getByRole('table')).toBeInTheDocument()
    expect(screen.getAllByRole('row')).toHaveLength(3) // header + 2 rows
  })

  it('turns into a card list on a narrow screen', () => {
    setViewport(true)
    render(<DataTable columns={COLUMNS} rows={ROWS} rowKey={(row) => row.id} />)
    // A horizontally scrolling table is unreadable on a phone; the table is not drawn at all.
    expect(screen.queryByRole('table')).toBeNull()
    expect(screen.getAllByRole('listitem')).toHaveLength(2)
    expect(screen.getByText('alfa')).toBeInTheDocument()
  })

  it('each view is drawn only ONCE', () => {
    setViewport(false)
    render(<DataTable columns={COLUMNS} rows={ROWS} rowKey={(row) => row.id} />)
    // Rendering both views and hiding one with CSS would make the same text
    // appear twice.
    expect(screen.getAllByText('alfa')).toHaveLength(1)
  })

  it('a hideOnMobile column is hidden on a narrow screen', () => {
    setViewport(true)
    render(<DataTable columns={COLUMNS} rows={ROWS} rowKey={(row) => row.id} />)
    expect(screen.queryByText('gizli')).toBeNull()
  })

  it('a row click works in both views', async () => {
    const onRowClick = vi.fn()
    setViewport(true)
    const { unmount } = render(
      <DataTable columns={COLUMNS} rows={ROWS} rowKey={(row) => row.id} onRowClick={onRowClick} />,
    )
    await userEvent.click(screen.getAllByRole('listitem')[0]!)
    expect(onRowClick).toHaveBeenCalledWith(ROWS[0])
    unmount()

    setViewport(false)
    render(
      <DataTable columns={COLUMNS} rows={ROWS} rowKey={(row) => row.id} onRowClick={onRowClick} />,
    )
    await userEvent.click(screen.getAllByRole('row')[1]!)
    expect(onRowClick).toHaveBeenCalledTimes(2)
  })

  it('empty is shown for an empty list', () => {
    setViewport(false)
    render(
      <DataTable columns={COLUMNS} rows={[]} rowKey={(row) => row.id} empty={<p>Kayit yok</p>} />,
    )
    expect(screen.getByText('Kayit yok')).toBeInTheDocument()
  })
})

describe('Pagination', () => {
  it('not shown for a list that fits on one page', () => {
    const { container } = render(<Pagination total={5} limit={25} offset={0} onChange={() => {}} />)
    expect(container).toBeEmptyDOMElement()
  })

  it('writes the visible range and the total pages', () => {
    render(<Pagination total={120} limit={25} offset={25} onChange={() => {}} />)
    expect(screen.getByText('26–50')).toBeInTheDocument()
    expect(screen.getByText(/2 \/ 5/)).toBeInTheDocument()
  })

  it('the back buttons are disabled on the first page', () => {
    render(<Pagination total={120} limit={25} offset={0} onChange={() => {}} />)
    const nav = screen.getByRole('navigation')
    expect(within(nav).getByRole('button', { name: 'First page' })).toBeDisabled()
    expect(within(nav).getByRole('button', { name: 'Previous' })).toBeDisabled()
  })

  it('jumps to the last page', async () => {
    const onChange = vi.fn()
    render(<Pagination total={120} limit={25} offset={0} onChange={onChange} />)
    const nav = screen.getByRole('navigation')
    await userEvent.click(within(nav).getByRole('button', { name: 'Last page' }))
    expect(onChange).toHaveBeenCalledWith(100) // (5-1) * 25
  })

  it("the four buttons' names say what they do: first, previous, next, last page", async () => {
    // The first/last page buttons used to be named "Previous"/"Next".
    const onChange = vi.fn()
    render(<Pagination total={120} limit={25} offset={50} onChange={onChange} />)
    const nav = screen.getByRole('navigation')
    for (const [name, offset] of [
      ['First page', 0],
      ['Previous', 25],
      ['Next', 75],
      ['Last page', 100],
    ] as const) {
      await userEvent.click(within(nav).getByRole('button', { name }))
      expect(onChange).toHaveBeenLastCalledWith(offset)
    }
  })

  it('the position resets when the page size changes', async () => {
    const onChange = vi.fn()
    const onLimitChange = vi.fn()
    render(
      <Pagination
        total={120}
        limit={25}
        offset={75}
        onChange={onChange}
        onLimitChange={onLimitChange}
      />,
    )
    await userEvent.selectOptions(screen.getByRole('combobox'), '50')
    expect(onLimitChange).toHaveBeenCalledWith(50)
    // Otherwise the user would stay on a page that does not exist.
    expect(onChange).toHaveBeenCalledWith(0)
  })
})

describe('density preference', () => {
  const columns = [{ key: 'name', header: 'Ad', cell: (row: { id: string }) => row.id }]
  const rows = [{ id: 'satir-1' }]

  afterEach(() => useUiStore.setState({ density: 'comfortable' }))

  it('comfortable by default; rows tighten when the preference is compact', () => {
    const { rerender } = render(
      <DataTable columns={columns} rows={rows} rowKey={(row) => row.id} />,
    )
    expect(screen.getByText('satir-1').closest('td')).toHaveClass('py-2.5')
    act(() => useUiStore.setState({ density: 'compact' }))
    rerender(<DataTable columns={columns} rows={rows} rowKey={(row) => row.id} />)
    expect(screen.getByText('satir-1').closest('td')).toHaveClass('py-1.5')
  })

  it("the table's explicit density overrides the preference: not every context gets the same density", () => {
    useUiStore.setState({ density: 'compact' })
    render(<DataTable columns={columns} rows={rows} rowKey={(row) => row.id} dense={false} />)
    expect(screen.getByText('satir-1').closest('td')).toHaveClass('py-2.5')
  })
})
