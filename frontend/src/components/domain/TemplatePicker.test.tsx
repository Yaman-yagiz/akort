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
  // Arayuz gezinti testi: izleyici "Veri seti olustur" eylemini goruyordu;
  // tiklayinca yetkisiz bir forma dusuyordu.
  it('salt okur role veri seti olusturma baglantisi gostermez', () => {
    setRoles(['viewer'])
    renderWithProviders(
      <TemplatePicker templates={[]} value="" onChange={() => {}} compatibleCount={() => 0} />,
    )
    expect(
      screen.queryByRole('link', { name: en.trainingForm.createDataset }),
    ).not.toBeInTheDocument()
  })

  it('ok tuslari, Home ve End secimi kartlar arasinda gezdirir ve odagi tasir', async () => {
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
    // Kartlar gruplara gore siralanir; gezinme ekrandaki sirayi izler.
    const order = radios()
    const next = order[(order.indexOf(first) + 1) % order.length]

    first.focus()
    await userEvent.keyboard('{ArrowRight}')
    expect(checked()).toBe(next)
    expect(next).toHaveFocus()
    await userEvent.keyboard('{End}')
    expect(checked()).toBe(order.at(-1))
    // Sondan ileri gidince basa doner; geri gidince sona.
    await userEvent.keyboard('{ArrowDown}')
    expect(checked()).toBe(order[0])
    await userEvent.keyboard('{ArrowUp}')
    expect(checked()).toBe(order.at(-1))
    await userEvent.keyboard('{Home}')
    expect(checked()).toBe(order[0])
    // Gezinme disi tus secimi degistirmez.
    await userEvent.keyboard('a')
    expect(checked()).toBe(order[0])

    await userEvent.click(order[1]!)
    expect(checked()).toBe(order[1])
    expect(screen.getAllByText(en.trainingForm.noCompatible).length).toBe(1)
  })

  it('arastirmaci baglantiyi gorur', () => {
    setRoles(['researcher'])
    renderWithProviders(
      <TemplatePicker templates={[]} value="" onChange={() => {}} compatibleCount={() => 0} />,
    )
    expect(screen.getByRole('link', { name: en.trainingForm.createDataset })).toBeInTheDocument()
  })
})
