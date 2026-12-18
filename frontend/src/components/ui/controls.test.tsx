import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { useState } from 'react'
import { describe, expect, it, vi } from 'vitest'
import { NumberField, SegmentedControl, Select, Switch } from './controls'

/**
 * These components were written by hand (no ready-made library), so their
 * accessibility and keyboard behaviour must be pinned by tests: everything
 * the native `<select>` gives for free, we provide here.
 */

function ControlledSelect({ onChange }: { onChange?: (value: string) => void }) {
  const [value, setValue] = useState('b')
  return (
    <Select
      aria-label="Harf"
      value={value}
      onChange={(event) => {
        setValue(event.target.value)
        onChange?.(event.target.value)
      }}
    >
      <option value="a">Alfa</option>
      <option value="b">Beta</option>
      <option value="c">Gama</option>
    </Select>
  )
}

describe('Select', () => {
  it('the native select API is kept: option children are read', async () => {
    render(<ControlledSelect />)
    const trigger = screen.getByRole('button', { name: /Harf/ })
    expect(trigger).toHaveTextContent('Beta')
  })

  it('on open the listbox role and the selected item are announced', async () => {
    render(<ControlledSelect />)
    await userEvent.click(screen.getByRole('button', { name: /Harf/ }))
    const listbox = screen.getByRole('listbox')
    const options = within(listbox).getAllByRole('option')
    expect(options).toHaveLength(3)
    expect(options[1]).toHaveAttribute('aria-selected', 'true')
  })

  it('on selection onChange is called with event.target.value', async () => {
    const onChange = vi.fn()
    render(<ControlledSelect onChange={onChange} />)
    await userEvent.click(screen.getByRole('button', { name: /Harf/ }))
    await userEvent.click(screen.getByRole('option', { name: /Gama/ }))
    expect(onChange).toHaveBeenCalledWith('c')
    expect(screen.getByRole('button', { name: /Harf/ })).toHaveTextContent('Gama')
  })

  it('navigated with the keyboard and selected with Enter', async () => {
    const onChange = vi.fn()
    render(<ControlledSelect onChange={onChange} />)
    const trigger = screen.getByRole('button', { name: /Harf/ })
    trigger.focus()
    await userEvent.keyboard('{ArrowDown}') // opens, active = selected (Beta)
    await userEvent.keyboard('{ArrowDown}') // Gama
    await userEvent.keyboard('{Enter}')
    expect(onChange).toHaveBeenCalledWith('c')
  })

  it('closes with Escape and the focus returns to the trigger', async () => {
    render(<ControlledSelect />)
    const trigger = screen.getByRole('button', { name: /Harf/ })
    await userEvent.click(trigger)
    expect(screen.getByRole('listbox')).toBeInTheDocument()
    await userEvent.keyboard('{Escape}')
    expect(screen.queryByRole('listbox')).toBeNull()
    expect(trigger).toHaveFocus()
  })

  it('long lists get a search box that filters', async () => {
    const items = Array.from({ length: 12 }, (_, index) => ({
      value: `v${index}`,
      label: `Secenek ${index}`,
      text: `Secenek ${index}`,
    }))
    render(<Select aria-label="Uzun" value="v0" items={items} onChange={() => {}} />)
    await userEvent.click(screen.getByRole('button', { name: /Uzun/ }))

    const search = screen.getByLabelText('Filter options')
    await userEvent.type(search, 'Secenek 11')
    expect(within(screen.getByRole('listbox')).getAllByRole('option')).toHaveLength(1)
  })

  it('no search box on a short list', async () => {
    render(<ControlledSelect />)
    await userEvent.click(screen.getByRole('button', { name: /Harf/ }))
    expect(screen.queryByLabelText('Filter options')).toBeNull()
  })

  it('a disabled option cannot be selected', async () => {
    const onChange = vi.fn()
    render(
      <Select
        aria-label="Kisitli"
        value="a"
        onChange={(event) => onChange(event.target.value)}
        items={[
          { value: 'a', label: 'Acik', text: 'Acik' },
          { value: 'b', label: 'Kapali', text: 'Kapali', disabled: true },
        ]}
      />,
    )
    await userEvent.click(screen.getByRole('button', { name: /Kisitli/ }))
    await userEvent.click(screen.getByRole('option', { name: /Kapali/ }))
    expect(onChange).not.toHaveBeenCalled()
  })
})

/**
 * Real complaint: in the "Start export" modal, opening a select did NOT SHOW
 * the list. Cause: the list was positioned `absolute` and the Dialog body set up
 * a clipping context with `max-h-[70vh] overflow-y-auto`. The same
 * problem applied to every select inside `PageBody`.
 *
 * Fix: the list is drawn into `document.body` with a portal. The test below
 * pins this - the list must be OUTSIDE the clipping container.
 */
describe('Select: clipping containers', () => {
  it('the open list is drawn outside a scrollable container', async () => {
    const user = userEvent.setup()
    render(
      <div data-testid="kirpan" style={{ maxHeight: 80, overflowY: 'auto' }}>
        <ControlledSelect />
      </div>,
    )

    await user.click(screen.getByRole('button', { name: /Harf/ }))
    const listbox = screen.getByRole('listbox')
    const clipper = screen.getByTestId('kirpan')

    // The clipping box must NOT CONTAIN the list; if it did, the overflow would be invisible.
    expect(clipper.contains(listbox)).toBe(false)
    expect(document.body.contains(listbox)).toBe(true)
  })

  it('the list is positioned fixed to the screen', async () => {
    const user = userEvent.setup()
    render(<ControlledSelect />)

    await user.click(screen.getByRole('button', { name: /Harf/ }))
    const box = screen.getByRole('listbox').parentElement as HTMLElement

    // Without `fixed` it would scroll along with the container.
    expect(box.style.position).toBe('fixed')
  })

  it('closes on an outside click even when drawn outside the container', async () => {
    const user = userEvent.setup()
    render(
      <div>
        <ControlledSelect />
        <button type="button">baska</button>
      </div>,
    )

    await user.click(screen.getByRole('button', { name: /Harf/ }))
    expect(screen.getByRole('listbox')).toBeTruthy()

    // The list is no longer inside `rootRef`; if the outside-click check did not
    // watch both the root and the list, it would close on the first click.
    await user.click(screen.getByRole('button', { name: 'baska' }))
    expect(screen.queryByRole('listbox')).toBeNull()
  })

  it('clicking inside the list does not close it; it makes a selection', async () => {
    const user = userEvent.setup()
    const onChange = vi.fn()
    render(<ControlledSelect onChange={onChange} />)

    await user.click(screen.getByRole('button', { name: /Harf/ }))
    await user.click(screen.getByRole('option', { name: /Gama/ }))

    expect(onChange).toHaveBeenCalledWith('c')
  })
})

describe('Switch', () => {
  it('carries the switch role and aria-checked', () => {
    render(<Switch label="Etkin" checked onChange={() => {}} />)
    const control = screen.getByRole('switch', { name: /Etkin/ })
    expect(control).toHaveAttribute('aria-checked', 'true')
  })

  it('on click sends the inverted checked value', async () => {
    const onChange = vi.fn()
    render(<Switch label="Etkin" checked={false} onChange={onChange} />)
    await userEvent.click(screen.getByRole('switch', { name: /Etkin/ }))
    expect(onChange.mock.calls[0][0].target.checked).toBe(true)
  })

  it('does not change while disabled', async () => {
    const onChange = vi.fn()
    render(<Switch label="Kilitli" checked={false} disabled onChange={onChange} />)
    await userEvent.click(screen.getByRole('switch', { name: /Kilitli/ }))
    expect(onChange).not.toHaveBeenCalled()
  })
})

describe('SegmentedControl', () => {
  it('is offered as a radiogroup and changes the selection', async () => {
    const onValueChange = vi.fn()
    render(
      <SegmentedControl
        aria-label="Gorunum"
        value="liste"
        onValueChange={onValueChange}
        options={[
          { value: 'liste', label: 'Liste' },
          { value: 'kart', label: 'Kart' },
        ]}
      />,
    )
    const group = screen.getByRole('radiogroup', { name: /Gorunum/ })
    expect(within(group).getByRole('radio', { name: 'Liste' })).toHaveAttribute(
      'aria-checked',
      'true',
    )
    await userEvent.click(within(group).getByRole('radio', { name: 'Kart' }))
    expect(onValueChange).toHaveBeenCalledWith('kart')
  })
})

describe('NumberField', () => {
  it('the increment button increases by one step', async () => {
    const onValueChange = vi.fn()
    render(<NumberField aria-label="Sayi" value={4} step={2} onValueChange={onValueChange} />)
    await userEvent.click(screen.getByRole('button', { name: 'Increase' }))
    expect(onValueChange).toHaveBeenCalledWith(6)
  })

  it('the buttons are disabled at the limits', () => {
    const { rerender } = render(
      <NumberField aria-label="Sayi" value={10} min={1} max={10} onValueChange={() => {}} />,
    )
    expect(screen.getByRole('button', { name: 'Increase' })).toBeDisabled()
    rerender(<NumberField aria-label="Sayi" value={1} min={1} max={10} onValueChange={() => {}} />)
    expect(screen.getByRole('button', { name: 'Decrease' })).toBeDisabled()
  })

  it('a decimal step leaves no floating-point noise', async () => {
    // 0.35 + 0.05 used to write 0.39999999999999997.
    const onValueChange = vi.fn()
    const { rerender } = render(
      <NumberField aria-label="Oran" value={0.35} step={0.05} onValueChange={onValueChange} />,
    )
    await userEvent.click(screen.getByRole('button', { name: 'Increase' }))
    expect(onValueChange).toHaveBeenLastCalledWith(0.4)
    rerender(<NumberField aria-label="Oran" value={0.1} step={0.2} onValueChange={onValueChange} />)
    await userEvent.click(screen.getByRole('button', { name: 'Increase' }))
    expect(onValueChange).toHaveBeenLastCalledWith(0.3)
    rerender(
      <NumberField aria-label="Oran" value={0.00003} step={1e-5} onValueChange={onValueChange} />,
    )
    await userEvent.click(screen.getByRole('button', { name: 'Decrease' }))
    expect(onValueChange).toHaveBeenLastCalledWith(0.00002)
  })

  it('on blur the value is clamped to the range', async () => {
    const seen: number[] = []
    function Controlled() {
      const [value, setValue] = useState(5)
      return (
        <NumberField
          aria-label="Sayi"
          value={value}
          min={1}
          max={8}
          onValueChange={(next) => {
            seen.push(next)
            setValue(next)
          }}
        />
      )
    }
    render(<Controlled />)
    const input = screen.getByLabelText('Sayi')
    await userEvent.clear(input)
    await userEvent.type(input, '99')
    await userEvent.tab()
    // Free while typing, clamped to the upper bound on blur.
    expect(seen.at(-1)).toBe(8)
  })
})

describe('Select accessibility', () => {
  it('the Field label gives the button an accessible name', async () => {
    // The wrapper the pages use: passes on the id from the Field context.
    const { Field, Select: FieldSelect } = await import('./primitives')
    render(
      <Field label="Taban model">
        <FieldSelect
          value="a"
          onChange={() => {}}
          items={[{ value: 'a', label: 'Qwen 1.5B', text: 'Qwen 1.5B' }]}
        />
      </Field>,
    )
    // `<label for>` alone does not attach to a button everywhere; the component
    // sets the link explicitly with `aria-labelledby`.
    expect(screen.getByRole('button', { name: /Taban model/ })).toBeInTheDocument()
  })

  it('an explicit aria-label takes precedence over the Field label', () => {
    render(
      <Select
        aria-label="Ozel ad"
        value="a"
        onChange={() => {}}
        items={[{ value: 'a', label: 'A', text: 'A' }]}
      />,
    )
    expect(screen.getByRole('button', { name: 'Ozel ad' })).toBeInTheDocument()
  })
})
