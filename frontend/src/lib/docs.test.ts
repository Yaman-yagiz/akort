import { describe, expect, it } from 'vitest'
import { chapterHeadings, headingIds, headingSlug, plainHeading, searchChapters } from './docs'

describe('guide anchors', () => {
  it.each([
    ['Öğrenme oranı (learning rate)', 'ogrenme-orani-learning-rate'],
    ['İlk modeliniz — adım adım', 'ilk-modeliniz-adim-adim'],
    ['LoRA r ve alpha', 'lora-r-ve-alpha'],
    ['KV cache: bellek nereye gider?', 'kv-cache-bellek-nereye-gider'],
    ['Şablon seçimi & Çıkış', 'sablon-secimi-cikis'],
    ['API ID', 'api-id'],
    ['  Boşluklar  ', 'bosluklar'],
  ])('%s -> %s', (text, slug) => {
    expect(headingSlug(text)).toBe(slug)
  })

  it('inline markup in the heading does not go into the anchor', () => {
    expect(plainHeading('Sıcaklık (`temperature`) ve **top-p**')).toBe(
      'Sıcaklık (temperature) ve top-p',
    )
    expect(headingSlug(plainHeading('Sıcaklık (`temperature`)'))).toBe('sicaklik-temperature')
  })

  it('# lines in a code block do not count as headings', () => {
    const markdown = [
      '# Bölüm',
      '## Birinci',
      '```bash',
      '## bu bir yorum',
      '```',
      '### İkinci alt',
    ].join('\n')
    expect(chapterHeadings(markdown)).toEqual([
      { depth: 2, text: 'Birinci', id: 'birinci' },
      { depth: 3, text: 'İkinci alt', id: 'ikinci-alt' },
    ])
  })
})

describe('headings with the same text', () => {
  it('the second and later ones get -1, -2; h1 and h4 count too', () => {
    const markdown = [
      '# Şablonlar',
      '## Metin',
      '### Parametreler',
      '#### Parametreler',
      '## Görüntü',
      '### Parametreler',
    ].join('\n')
    expect(headingIds(markdown).map((heading) => heading.id)).toEqual([
      'sablonlar',
      'metin',
      'parametreler',
      'parametreler-1',
      'goruntu',
      'parametreler-2',
    ])
    expect(chapterHeadings(markdown).map((heading) => heading.id)).toEqual([
      'metin',
      'parametreler',
      'goruntu',
      'parametreler-2',
    ])
  })
})

describe('guide search', () => {
  const texts = {
    baslangic: '# Başlarken\n\nGiriş metni.\n\n## Proje\n\nProje bir çalışma alanıdır.',
    'egitim-parametreleri':
      '# Eğitim parametreleri\n\n## Öğrenme oranı\n\nÖğrenme oranı adım büyüklüğüdür.',
  }

  it('ignores Turkish letters and case, leads to the heading', () => {
    const hits = searchChapters('OGRENME orani', texts)
    expect(hits).toHaveLength(1)
    expect(hits[0]).toMatchObject({
      slug: 'egitim-parametreleri',
      heading: { id: 'ogrenme-orani' },
    })
    expect(hits[0].excerpt).toContain('adım büyüklüğüdür')
  })

  it('all words must be in the same passage', () => {
    expect(searchChapters('proje öğrenme', texts)).toEqual([])
    expect(searchChapters(' ', texts)).toEqual([])
  })
})
