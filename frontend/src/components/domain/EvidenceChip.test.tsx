import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { EvidenceChip, EvidenceContextBar } from './EvidenceChip'
import i18n from '@/i18n'
import type { EvidenceLine } from '@/lib/types'

const COMPLETE: EvidenceLine = {
  key: 'accuracy',
  value: 0.8824,
  sample_count: 51,
  unit: 'ornek',
  denominator: 'dogru tahmin / toplam ornek',
  ci_method: 'wilson',
  ci: [0.766, 0.945],
  level: 0.95,
  split_hash: 'abcdef0123456789',
  suite_version: 'sv1-deadbeef0123',
  source: 'measured',
  missing: [],
  complete: true,
}

describe('EvidenceChip', () => {
  it('sayinin kac ornekte ve hangi aralikla olculdugunu gosterir', () => {
    render(<EvidenceChip line={COMPLETE} />)
    const chip = screen.getByTestId('evidence-accuracy')
    expect(chip).toHaveTextContent('n=51')
    // Guven duzeyi ve sunucunun Turkce birimi arayuz dilinde (test dili: en).
    expect(chip).toHaveTextContent('95% CI')
    expect(chip).not.toHaveTextContent('ornek')
    expect(chip).toHaveTextContent('0.766')
    expect(chip).toHaveTextContent('0.945')
  })

  it('paydayi ve split hash bilgisini baslik metninde tasir', () => {
    // Yogunlugu bozmadan erisilebilir kalmasi icin ayrinti baslikta.
    render(<EvidenceChip line={COMPLETE} />)
    const title = screen.getByTestId('evidence-accuracy').getAttribute('title') ?? ''
    // Payda sunucudan ASCII Turkce gelir; metrik tanimindan arayuz dilinde
    // kurulur (kodu tasimayan eski blokta anahtardan).
    expect(title).toContain(i18n.t('evidenceSpec.accuracy'))
    expect(title).not.toContain('dogru tahmin')
    expect(title).toContain(`${i18n.t('evidence.method')}: Wilson`)
    expect(title).toContain('sv1-deadbeef0123')
    expect(title).toContain('abcdef012345')
  })

  it('kanit eksikse SESSIZ KALMAZ, eksigi adlandirir', () => {
    // Eksigi gizlemek, olculmemis bir sayiyi olculmus gibi sunmakla
    // ayni seydir.
    const incomplete: EvidenceLine = {
      ...COMPLETE,
      ci: null,
      ci_method: null,
      denominator: null,
      complete: false,
      missing: ['denominator', 'ci_method', 'ci'],
    }
    render(<EvidenceChip line={incomplete} />)
    expect(screen.getByText(i18n.t('evidence.incomplete'))).toBeInTheDocument()
    expect(screen.queryByTestId('evidence-accuracy')).not.toBeInTheDocument()
  })

  it('eksik alanlarin adlarini baslikta listeler', () => {
    const incomplete: EvidenceLine = {
      ...COMPLETE,
      complete: false,
      missing: ['ci', 'split_hash'],
    }
    render(<EvidenceChip line={incomplete} />)
    const title = screen.getByText(i18n.t('evidence.incomplete')).getAttribute('title') ?? ''
    expect(title).toContain(i18n.t('evidence.field.ci'))
    expect(title).toContain(i18n.t('evidence.field.split_hash'))
  })
})

describe('EvidenceContextBar', () => {
  it('karsilastirmadan once bakilmasi gereken satiri gosterir', () => {
    render(
      <EvidenceContextBar
        context={{
          suite_version: 'sv1-deadbeef0123',
          split_hash: 'abcdef0123456789',
          row_count: 51,
        }}
        incompleteKeys={[]}
      />,
    )
    expect(screen.getByText('sv1-deadbeef0123')).toBeInTheDocument()
    expect(screen.getByText('abcdef012345')).toBeInTheDocument()
  })

  it('olculen bolumu ve ornek sayisini yazar; ornek siniri varsa soyler', () => {
    // "Satir: 500" yaninda kartlar n=75 diyordu ve celiski gibi okunuyordu.
    const { rerender } = render(
      <EvidenceContextBar
        context={{
          suite_version: null,
          split_hash: null,
          row_count: 500,
          split: 'test',
          split_row_count: 75,
          evaluated_count: 75,
        }}
        incompleteKeys={[]}
      />,
    )
    expect(screen.getByTestId('evidence-measured')).toHaveTextContent(
      i18n.t('evidence.measuredSplit', { split: 'test', count: 75 }),
    )
    rerender(
      <EvidenceContextBar
        context={{
          suite_version: null,
          split_hash: null,
          row_count: 500,
          split: 'test',
          split_row_count: 75,
          evaluated_count: 16,
        }}
        incompleteKeys={[]}
      />,
    )
    expect(screen.getByTestId('evidence-measured')).toHaveTextContent(
      i18n.t('evidence.measuredSubset', { split: 'test', count: 16, total: 75 }),
    )
  })

  it('kaniti eksik metrik sayisini gorunur kilar', () => {
    render(
      <EvidenceContextBar
        context={{ suite_version: 'sv1-x', split_hash: null, row_count: null }}
        incompleteKeys={['rouge_l', 'rtf']}
      />,
    )
    expect(screen.getByText(i18n.t('evidence.incompleteCount', { count: 2 }))).toBeInTheDocument()
  })

  it('bos bir kanit baglaminda uydurma deger uretmez', () => {
    const { container } = render(
      <EvidenceContextBar
        context={{ suite_version: null, split_hash: null, row_count: null }}
        incompleteKeys={[]}
      />,
    )
    expect(container.textContent?.trim()).toBe('')
  })
})
