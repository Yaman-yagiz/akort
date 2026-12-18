import { afterEach, describe, expect, it } from 'vitest'
import i18n from '@/i18n'
import {
  capacityBlockerText,
  codedPartsText,
  dossierKey,
  displayPolicyNote,
  dossierSummaryText,
  evidenceDenominator,
  failureOutput,
  failureSummary,
  gateReasonText,
  hardwareNotes,
  hubBlockerText,
  issueText,
  judgeCheckText,
  judgeNoteText,
  kappaLabel,
  questionText,
  sectionText,
  serverParams,
  tokenScopeText,
  vramSuggestionText,
} from './serverText'

/**
 * Server explanations (preflight, judge, hardware, evidence) arrived in ASCII
 * Turkish and showed up in Turkish in the English UI too. The text is now
 * built in the UI language from the server's code and numbers; if the
 * translation cannot be built, the server's own text is shown.
 */
describe('sunucu metinleri', () => {
  afterEach(async () => {
    await i18n.changeLanguage('en')
  })

  const disk = {
    code: 'disk_threshold_exceeded',
    message: 'Disk kullanimi %87.5 ve esik %85. Yeni job kuyruga alinmiyor.',
    detail: { used_percent: 87.5, threshold_percent: 85 },
  }

  it('on-ucus sorununu arayuz dilinde ve sayilari dile gore bicimli kurar', async () => {
    await i18n.changeLanguage('en')
    expect(issueText(disk)).toBe(
      'Disk usage is 87.5% against a threshold of 85%. New jobs are not queued; clean up old checkpoints.',
    )
    await i18n.changeLanguage('tr')
    // In Turkish the percent sign comes first and the decimal separator is a comma.
    expect(issueText(disk)).toContain('Disk kullanımı %87,5, eşik %85.')
  })

  it('bellek MB degerlerini VRAM bicimiyle yazar', () => {
    const text = issueText({
      code: 'vram_exceeded',
      message: 'Tahmini VRAM 9123 MB, kapasite 7700 MB.',
      detail: { estimate_mb: 9123, capacity_mb: 7700, suggestions: [] },
    })
    expect(text).toBe(
      'Estimated VRAM is 8.91 GiB against a capacity of 7.52 GiB. This configuration cannot be queued.',
    )
  })

  it('0-1 araligindaki orani yuzde olarak yazar', () => {
    const text = issueText({
      code: 'vram_tight',
      message: "Tahmini VRAM kapasitenin %92'i.",
      detail: { utilization_fraction: 0.92 },
    })
    expect(text).toContain('92% of capacity')
  })

  it('cevirisi olmayan kod sunucunun metnine duser', () => {
    expect(issueText({ code: 'gelecekte_eklenen', message: 'Sunucu metni.' })).toBe('Sunucu metni.')
  })

  it('sayisi gelmeyen (eski sunucu) sorunda yarim cumle yerine sunucu metni', () => {
    expect(issueText({ ...disk, detail: {} })).toBe(disk.message)
  })

  it('API hatasinin kodunu tasiyan sorunda errors cevirisini kullanir', () => {
    // Quota and "start from the previous version" issues carry API error codes.
    expect(
      issueText({
        code: 'quota_exceeded',
        message: 'Proje kotasi asildi: ...',
        detail: { exceeded: ['storage_gb'] },
      }),
    ).toBe(i18n.t('errors.quota_exceeded'))
  })

  it('variant ayni kodun farkli cumlesini secer', () => {
    const base = { code: 'bitsandbytes_unavailable', message: 'x' }
    expect(issueText({ ...base, detail: { backend: 'mps', variant: 'fixable' } })).toContain(
      "quantization='none'",
    )
    expect(issueText({ ...base, detail: { backend: 'mps', variant: 'quantized_only' } })).toContain(
      'only catalogued for 4-bit/8-bit',
    )
  })

  it('liste degerlerini virgulle, isaretli farki isaretle yazar', () => {
    expect(serverParams({ supported: ['4bit-nf4', 'none'], gap_delta: 0.12 })).toEqual({
      supported: '4bit-nf4, none',
      gap_delta: '+0.12',
    })
    // `variant` is not a placeholder; it does not clash with the i18next option.
    expect(serverParams({ variant: 'x', count: 3 })).toEqual({})
  })

  it('VRAM onerisini onerilen degerle kurar', async () => {
    const suggestion = {
      code: 'reduce_seq_len',
      message: "max_seq_length'i 768'e dusurun.",
      value: 768,
    }
    expect(vramSuggestionText(suggestion)).toBe('Lower max_seq_length to 768.')
    await i18n.changeLanguage('tr')
    expect(vramSuggestionText(suggestion)).toBe('max_seq_length değerini 768 yapın.')
  })
})

describe('yargic metinleri', () => {
  afterEach(async () => {
    await i18n.changeLanguage('en')
  })

  it('kontrol gerekcesini koddan kurar', async () => {
    const check = {
      detail: "Orneklerin %38'i puanlanamadi.",
      code: 'parse_failures_high',
      params: { unreadable_fraction: 0.375 },
    }
    expect(judgeCheckText(check)).toMatch(/^37\.5% of samples could not be scored/)
    await i18n.changeLanguage('tr')
    expect(judgeCheckText(check)).toMatch(/^Örneklerin %37,5 kadarı puanlanamadı/)
  })

  it('kodu olmayan (eski) kontrolde sunucu metni kalir', () => {
    expect(judgeCheckText({ detail: 'Puanlar 3 farkli deger aldi.' })).toBe(
      'Puanlar 3 farkli deger aldi.',
    )
  })

  it('cok gerekceli kontrolu parca parca kurar; biri eksikse tumu sunucu metni', () => {
    const parts = [
      { code: 'position_biased', params: { variant: 'first', first_position_rate: 0.78 } },
      { code: 'position_inconsistent', params: { conflict_rate: 0.55 } },
    ]
    const text = judgeCheckText({ detail: 'sunucu', code: 'position_failed', parts })
    expect(text).toContain('prefers the answer in the first slot (first-slot rate 0.78')
    expect(text).toContain('(conflict rate 0.55)')
    expect(
      judgeCheckText({
        detail: 'sunucu',
        code: 'position_failed',
        parts: [...parts, { code: 'bilinmeyen_parca' }],
      }),
    ).toBe('sunucu')
  })

  it('kappa etiketini cevirir, yer tutucuda da kullanir', async () => {
    expect(kappaLabel('iyi')).toBe('substantial')
    expect(kappaLabel('yok denecek kadar az')).toBe('slight')
    expect(kappaLabel('bilinmeyen etiket')).toBe('bilinmeyen etiket')
    expect(
      judgeNoteText({ code: 'human_passed', params: { kappa: 0.615385, interpretation: 'iyi' } }),
    ).toBe('Human agreement kappa=0.615 (substantial).')
    await i18n.changeLanguage('tr')
    expect(
      judgeNoteText({ code: 'human_passed', params: { kappa: 0.615385, interpretation: 'iyi' } }),
    ).toBe('İnsan uyumu kappa=0,615 (iyi).')
  })
})

describe('donanim, kapasite ve kanit metinleri', () => {
  afterEach(async () => {
    await i18n.changeLanguage('en')
  })

  it('profil notlarini koddan kurar; kodsuz sunucuda duz notlar', () => {
    const note = {
      code: 'measured_profile',
      message: 'Bu profil makinenizden OLCULEN degerlerden uretildi.',
    }
    expect(hardwareNotes({ notes: [note.message], note_items: [note] })).toEqual([
      'This profile was built from values MEASURED on your machine.',
    ])
    expect(hardwareNotes({ notes: [note.message] })).toEqual([note.message])
  })

  it('kapasite engelini variant ile secer', () => {
    expect(
      capacityBlockerText({
        code: 'unknown_quantization',
        message: "Bilinmeyen quantization 'q9'; bf16 varsayildi.",
        detail: { quantization: 'q9', variant: 'assumed_bf16' },
      }),
    ).toBe('Unknown quantization (q9); bf16 was assumed.')
  })

  it('metrik paydasini tanim kodundan kurar; eski blokta anahtardan cikarir', async () => {
    const accuracy = {
      key: 'accuracy',
      denominator: 'dogru tahmin / toplam ornek',
      denominator_code: 'accuracy',
    }
    expect(evidenceDenominator(accuracy)).toBe('correct predictions / total samples')
    // Old evidence block without the code: `recall@5` -> `recall_at_k`.
    expect(evidenceDenominator({ key: 'recall@5', denominator: 'ilk k icinde ...' })).toBe(
      'relevant results in the top k / all relevant, averaged over queries',
    )
    expect(evidenceDenominator({ key: 'yeni_metrik', denominator: 'sunucu' })).toBe('sunucu')
    expect(evidenceDenominator({ key: 'accuracy', denominator: null })).toBeNull()
    await i18n.changeLanguage('tr')
    expect(evidenceDenominator(accuracy)).toBe('doğru tahmin / toplam örnek')
  })
})

describe('is hatalari, uyum dosyasi, terfi kapisi ve beyan formu', () => {
  afterEach(async () => {
    await i18n.changeLanguage('en')
  })

  // Live example: the evaluation container crashed. The server gives the summary
  // as a code and the output in a SEPARATE field; previously both were one
  // paragraph, in Turkish.
  const evaluationFailure = {
    code: 'runtime',
    message: 'Egitim calisma zamani hatasiyla sonlandi.',
    detail: {},
    output: '[INFO] asama: loading_model\n[ERROR] RuntimeError: Taban model referansi yok.',
  }

  it('is hatasinin ozetini arayuz dilinde kurar; ciktiyi cevirmez', async () => {
    expect(failureSummary(evaluationFailure)).toBe('The container exited with a runtime error.')
    expect(failureOutput(evaluationFailure)).toBe(evaluationFailure.output)
    await i18n.changeLanguage('tr')
    expect(failureSummary(evaluationFailure)).toBe('Konteyner çalışma zamanı hatasıyla sonlandı.')
    expect(failureOutput(evaluationFailure)).toBe(evaluationFailure.output)
  })

  it('cikis kodunu ve nedeni (variant) cumleye tasir', () => {
    expect(
      failureSummary({
        code: 'rag_indexing_exit',
        message: 'Indeksleme konteyneri 2 koduyla sonlandi: bellek yetersiz (OOM).',
        detail: { exit_code: 2, variant: 'oom' },
        output: null,
      }),
    ).toBe('The indexing container ran out of memory (OOM, exit code 2).')
    expect(
      failureSummary({
        code: 'cancel_forced',
        message: '...',
        detail: { grace_seconds: 30 },
        output: null,
      }),
    ).toContain('did not exit within 30 sec')
  })

  it('failure yoksa (eski sunucu) error_message; bilinmeyen kodda sunucu metni', () => {
    expect(failureSummary(null, 'Eski sunucu metni')).toBe('Eski sunucu metni')
    expect(failureSummary(undefined, null)).toBe('')
    expect(
      failureSummary({ code: 'gelecekte', message: 'Sunucu ozeti.', detail: {}, output: null }),
    ).toBe('Sunucu ozeti.')
    expect(failureOutput({ ...evaluationFailure, output: '  ' })).toBeNull()
  })

  it('kodlu cumlelerden biri kurulamazsa sunucunun butun metni', () => {
    const parts = [
      { code: 'first_promote', params: {} },
      { code: 'dossier_incomplete', params: { missing_items: '1a, 2c', variant: 'also' } },
    ]
    expect(codedPartsText('promoteGate', parts, 'sunucu')).toBe(
      'There is no promoted version yet; this is the first promotion. Also, the compliance dossier is incomplete (1a, 2c); a version with missing evidence cannot be promoted.',
    )
    expect(codedPartsText('promoteGate', [...parts, { code: 'yok', params: {} }], 'sunucu')).toBe(
      'sunucu',
    )
    expect(codedPartsText('promoteGate', [], 'sunucu')).toBe('sunucu')
  })

  it('terfi kapisinin gerekcesini sayilari dile gore bicimli kurar', async () => {
    const gate = {
      reason: "Gold set 'f1_macro' metriginde mevcut versiyondan iyi (0.8125 / 0.75).",
      reason_parts: [
        { code: 'better', params: { metric: 'f1_macro', candidate: 0.8125, incumbent: 0.75 } },
        { code: 'noise_caveat', params: {} },
      ],
    }
    expect(gateReasonText(gate)).toMatch(
      /^Better than the current version .*\(0\.813 \/ 0\.75\)\. However/,
    )
    await i18n.changeLanguage('tr')
    expect(gateReasonText(gate)).toContain('(0,813 / 0,75)')
    expect(gateReasonText({ reason: 'Eski sunucu' })).toBe('Eski sunucu')
  })

  it('uyum dosyasi ozeti: tarih, sure ve FLOP son eklerle bicimlenir; beyan cevrilmez', async () => {
    expect(
      dossierSummaryText({
        summary: 'x',
        summary_parts: [{ code: 'release_not_exported', params: { created_date: '2026-09-23' } }],
      }),
    ).toBe('Version created on Sep 23, 2026; not exported yet.')
    expect(
      dossierSummaryText({
        summary: 'x',
        summary_parts: [
          { code: 'flops', params: { total_flops: 32890000000000 } },
          { code: 'duration', params: { duration_seconds: 3725 } },
        ],
      }),
    ).toBe('3.289e+13 FLOPs. Duration 1 hr 2 min.')
    expect(dossierSummaryText({ summary: 'Insanin beyani.', summary_parts: [] })).toBe(
      'Insanin beyani.',
    )
    await i18n.changeLanguage('tr')
    expect(
      dossierSummaryText({
        summary: 'x',
        summary_parts: [{ code: 'energy_reason', params: { variant: 'partial_coverage' } }],
      }),
    ).toBe('Güç telemetrisi koşunun yalnızca bir kısmını kapsıyor.')
    // Unknown reason: generic sentence.
    expect(
      dossierSummaryText({
        summary: 'x',
        summary_parts: [{ code: 'energy_reason', params: { variant: 'yeni_neden' } }],
      }),
    ).toBe('Enerji ölçülemedi.')
  })

  it('madde kimligi ve NIST alt kategorisi ayni kuralla anahtara doner', () => {
    expect(dossierKey('2c-bias')).toBe('2c_bias')
    expect(dossierKey('s2-1')).toBe('s2_1')
    expect(dossierKey('MEASURE 2.11')).toBe('measure_2_11')
  })

  it('soru ve bolum metnini anahtardan kurar; bilinmeyende sunucu metni', async () => {
    const question = {
      key: 'intended_uses',
      question: 'Hangi kullanimlar icin uygun?',
      section: 'Kullanim',
      section_key: 'uses',
    }
    expect(questionText('datasheet', question)).toBe('Which uses is it suitable for?')
    expect(sectionText(question)).toBe('Uses')
    expect(questionText('datasheet', { ...question, key: 'yeni_soru' })).toBe(question.question)
    expect(sectionText({ section: 'Kullanim' })).toBe('Kullanim')
    await i18n.changeLanguage('tr')
    expect(questionText('datasheet', question)).toBe('Hangi kullanımlar için uygun?')
  })
})

describe('Hub engelleri, token kapsamlari ve gosterim notu', () => {
  afterEach(async () => {
    await i18n.changeLanguage('en')
  })

  it('Hub yayin engelini koddan ve ayrintidan kurar', async () => {
    const blocker = {
      code: 'dossier_incomplete',
      message: 'Uyum dosyasi eksik: 1a, 2c. Yayinlamadan once eksik maddeleri tamamlayin.',
      detail: { missing_items: ['1a', '2c'] },
    }
    expect(hubBlockerText(blocker)).toBe(
      'The compliance dossier is incomplete: 1a, 2c. Complete the missing items before publishing.',
    )
    // Old server: no state detail -> the server text instead of a half sentence.
    expect(
      hubBlockerText({ code: 'version_not_validated', message: "Versiyon durumu 'draft'." }),
    ).toBe("Versiyon durumu 'draft'.")
    await i18n.changeLanguage('tr')
    expect(hubBlockerText(blocker)).toContain('Uyum dosyası eksik: 1a, 2c.')
  })

  it('token kapsamini `:` iceren anahtardan cevirir', () => {
    expect(tokenScopeText({ key: 'datasets:write', description: 'Veri seti yukleme' })).toBe(
      'Dataset upload, validation, datasheet and labeling.',
    )
    expect(tokenScopeText({ key: 'yeni:kapsam', description: 'Sunucu' })).toBe('Sunucu')
  })

  it('gosterim notu kodla; kodsuz eski sonucta birincil metrikten', () => {
    const note = 'Sinif dengesizligi nedeniyle accuracy vurgulanmaz.'
    const expected = i18n.t('displayPolicy.cybersecurity')
    expect(displayPolicyNote({ code: 'cybersecurity', note })).toBe(expected)
    expect(displayPolicyNote({ primary_metric: 'pr_auc', note })).toBe(expected)
    expect(displayPolicyNote({ primary_metric: 'mae', note })).toBe(note)
    expect(displayPolicyNote({ code: 'cybersecurity' })).toBeUndefined()
  })
})
