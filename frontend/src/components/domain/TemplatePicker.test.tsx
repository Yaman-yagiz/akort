import { screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { useState } from 'react'
import { afterEach, describe, expect, it } from 'vitest'
import { TemplatePicker } from './TemplatePicker'
import { en } from '@/i18n/en'
import type { FormTemplate } from '@/lib/trainingForm'
import { renderWithProviders } from '@/test/utils'
import { useAuthStore } from '@/store/auth'
import type { RoleName } from '@/lib/types'

function setRoles(roles: RoleName[]) {
  useAuthStore.setState({
    user: {
      id: `u-${roles.join('-')}`,
      email: 'kisi@example.com',
      display_name: 'Kisi',
      is_active: true,
      last_login_at: null,
      roles,
    },
  })
}

afterEach(() => useAuthStore.setState({ user: null }))

describe('TemplatePicker', () => {
  // UI navigation test: a viewer saw the "Veri seti olustur" action;
  // clicking it led to a form they were not authorized for.
  it('does not show the create dataset link to a read-only role', () => {
    setRoles(['viewer'])
    renderWithProviders(
      <TemplatePicker templates={[]} value="" onChange={() => {}} compatibleCount={() => 0} />,
    )
    expect(
      screen.queryByRole('link', { name: en.trainingForm.createDataset }),
    ).not.toBeInTheDocument()
  })

  it('arrow keys, Home and End move the selection between cards and move the focus', async () => {
    setRoles(['researcher'])
    const templates = ['text-classification', 'token-classification', 'llm-sft-lora'].map(
      (key) => ({
        key,
        name: key,
        description: `${key} aciklamasi`,
        modality: 'text',
        task_type: key,
        accepted_formats: [key],
        requires_base_model: true,
        config_schema: { properties: {} },
      }),
    ) as unknown as FormTemplate[]
    function Harness() {
      const [value, setValue] = useState('text-classification')
      return (
        <TemplatePicker
          templates={templates}
          value={value}
          onChange={setValue}
          compatibleCount={(item) => (item.key === 'llm-sft-lora' ? 0 : 2)}
        />
      )
    }
    renderWithProviders(<Harness />)
    const radios = () => screen.getAllByRole('radio')
    const checked = () => radios().find((radio) => radio.getAttribute('aria-checked') === 'true')
    const first = checked()!
    expect(first).toHaveAttribute('tabindex', '0')
    // Cards are ordered by group; navigation follows the on-screen order.
    const order = radios()
    const next = order[(order.indexOf(first) + 1) % order.length]

    first.focus()
    await userEvent.keyboard('{ArrowRight}')
    expect(checked()).toBe(next)
    expect(next).toHaveFocus()
    await userEvent.keyboard('{End}')
    expect(checked()).toBe(order.at(-1))
    // Going forward from the last wraps to the first; going back wraps to the last.
    await userEvent.keyboard('{ArrowDown}')
    expect(checked()).toBe(order[0])
    await userEvent.keyboard('{ArrowUp}')
    expect(checked()).toBe(order.at(-1))
    await userEvent.keyboard('{Home}')
    expect(checked()).toBe(order[0])
    // A non-navigation key does not change the selection.
    await userEvent.keyboard('a')
    expect(checked()).toBe(order[0])

    await userEvent.click(order[1]!)
    expect(checked()).toBe(order[1])
    expect(screen.getAllByText(en.trainingForm.noCompatible).length).toBe(1)
  })

  it('a researcher sees the link', () => {
    setRoles(['researcher'])
    renderWithProviders(
      <TemplatePicker templates={[]} value="" onChange={() => {}} compatibleCount={() => 0} />,
    )
    expect(screen.getByRole('link', { name: en.trainingForm.createDataset })).toBeInTheDocument()
  })
})
