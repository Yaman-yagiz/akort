import { screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { Route, Routes } from 'react-router-dom'
import { afterEach, describe, expect, it, vi } from 'vitest'
import EvaluationDetailPage from './EvaluationDetailPage'
import i18n from '@/i18n'
import { formatDecimal, formatPercent } from '@/lib/format'
import { mockApi, renderWithProviders } from '@/test/utils'

/**
 * Yargic yuku CANLI bir degerlendirmeden alindi
 * (`GET /v1/evaluation-runs/f07fee5e-...`). O kosuda yargic 0.5B'lik bir
 * modeldi ve beklendigi gibi zayif cikti: orneklerin %54'u okunamadi ve
 * bir olcut tum orneklere ayni puani verdi.
 *
 * Bu bir basarisizlik degil, ozelligin ASIL isidir. Test tam da bunu
 * sabitler: 1.2692 sayisi ekranda gorunurken YANINDA neden guvenilmez
 * oldugu da gorunmelidir.
 */
const RUN_ID = 'f07fee5e-ed3f-4f65-accc-b04ed49b7275'

const JUDGE = {
  mean: 1.2692,
  std_dev: 0.6651,
  warning: 'Su olcut(ler) tum orneklere ayni puani verdi ve hicbir sey olcmuyor: dogruluk.',
  warnings: [
    'Su olcut(ler) tum orneklere ayni puani verdi ve hicbir sey olcmuyor: dogruluk.',
    "Orneklerin %54'i puanlanamadi: yargic okunabilir bir sayi uretmedi.",
  ],
  confidence: {
    level: 0.95,
    method: 'bootstrap',
    intervals: { judge_score: [1.0, 1.692308] },
    sample_count: 13,
    underpowered: true,
    minimum_detectable_difference: 0.3924,
  },
  degenerate: false,
  trustworthy: false,
  scored_count: 13,
  per_criterion: { aciklik: 1.6364, dogruluk: 1.0 },
  unscored_count: 15,
  distinct_scores: 3,
  parse_failure_rate: 0.5357,
  degenerate_criteria: ['dogruluk'],
}

function run(judge: unknown) {
  return {
    id: RUN_ID,
    suite_id: 'suite-1',
    project_id: 'proj-1',
    model_version_id: null,
    checkpoint_id: null,
    status: 'completed',
    baseline_kind: 'majority',
    is_mock: false,
    started_at: '2026-09-22T07:00:00Z',
    finished_at: '2026-09-22T07:05:00Z',
    error_message: null,
    created_at: '2026-09-22T07:00:00Z',
    results_json: judge
      ? { eval_loss: 2.1, support: 28, judge, judge_score: 1.2692 }
      : { eval_loss: 2.1, support: 28 },
    baseline_comparison_json: {},
    error_analysis_json: {},
    suite_name: 'SOC yanit kalitesi',
    model_name: 'qwen-sft',
    has_baseline: false,
  }
}

function mount(judge: unknown = JUDGE) {
  vi.stubGlobal(
    'fetch',
    mockApi({
      [`/v1/evaluation-runs/${RUN_ID}`]: run(judge),
      '/v1/evaluation-runs': { items: [], total: 0, limit: 50, offset: 0 },
    }),
  )
  // Sayfa `useParams().evalRunId` okur; rota tanimi olmadan parametre
  // bos gelir ve sayfa sonsuza kadar yuklenme durumunda kalir.
  return renderWithProviders(
    <Routes>
      <Route path="/app/evaluations/:evalRunId" element={<EvaluationDetailPage />} />
    </Routes>,
    { route: `/app/evaluations/${RUN_ID}` },
  )
}

const label = (key: string) => i18n.t(key)

async function openJudgeTab() {
  const tab = await screen.findByRole('tab', { name: label('evaluations.judge') })
  await userEvent.click(tab)
}

describe('Degerlendirme: yargic sekmesi', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('yargic kullanilmadiysa sekme HIC cikmaz', async () => {
    // Bos bir sekme gostermek, vaat edilip verilmeyen ozellik olurdu.
    mount(null)
    await waitFor(() => expect(screen.getByRole('tablist')).toBeInTheDocument())
    expect(screen.queryByRole('tab', { name: label('evaluations.judge') })).not.toBeInTheDocument()
  })

  it('guvenilirlik hukmunu ortalamadan ONCE gosterir', async () => {
    mount()
    await openJudgeTab()
    const verdict = await screen.findByText(label('evaluations.judgeVerdict.untrusted'))
    const mean = screen.getByText('1.2692')
    // Kullanici once sayiyi gorup sonra uyariyi okursa, karar coktan
    // verilmis olur.
    expect(verdict.compareDocumentPosition(mean) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
  })

  it('her uyariyi tek tek yazar', async () => {
    mount()
    await openJudgeTab()
    for (const warning of JUDGE.warnings) {
      expect(await screen.findByText(warning)).toBeInTheDocument()
    }
  })

  it('ayirt etmeyen olcutu isaretler', async () => {
    mount()
    await openJudgeTab()
    // Genel ortalama saglikli gorunurken tek bir olcut sabit kalabilir;
    // o olcut hicbir sey olcmuyor demektir.
    expect(await screen.findByText('dogruluk')).toBeInTheDocument()
    expect(screen.getByText(label('evaluations.judgeDegenerateCriterion'))).toBeInTheDocument()
    expect(screen.getByText('aciklik')).toBeInTheDocument()
  })

  it('okunamayan orani gosterir ve puanlanani ayirir', async () => {
    mount()
    await openJudgeTab()
    // %54 okunamadi: ortalama yalnizca ayristirilabilen azinligi temsil
    // eder. Yuzde bicimi dile gore degisir (tr: %53,6 · en: 53.6%);
    // bu yuzden bicimlendiriciden gecirilir.
    expect(await screen.findByText(formatPercent(JUDGE.parse_failure_rate))).toBeInTheDocument()
    expect(screen.getByText('13')).toBeInTheDocument()
  })

  it('kimlik yoksa karsilastirilamayacagini SOYLER', async () => {
    mount()
    await openJudgeTab()
    // Bu kosu, kimlik geri okumasindan once kosmustu: parmak izi yok.
    expect(await screen.findByText(label('evaluations.judgeIdentityMissing'))).toBeInTheDocument()
  })

  it('kimlik varsa parmak izini ve modeli gosterir', async () => {
    mount({
      ...JUDGE,
      model_ref: 'Qwen/Qwen2.5-0.5B-Instruct',
      fingerprint: 'a1b2c3d4e5f60718',
      scale: [1, 5],
      criteria: ['aciklik', 'dogruluk'],
    })
    await openJudgeTab()
    expect(await screen.findByText('a1b2c3d4e5f60718')).toBeInTheDocument()
    expect(screen.getByText('Qwen/Qwen2.5-0.5B-Instruct')).toBeInTheDocument()
    expect(screen.queryByText(label('evaluations.judgeIdentityMissing'))).not.toBeInTheDocument()
  })

  it('kimlikte olcut listesi yoksa olcutler olcut puanlarindan yazilir', async () => {
    // Eski yargic yukunde `criteria` yoktu; satir bos kalmamali.
    mount({ ...JUDGE, model_ref: 'Qwen/Qwen2.5-0.5B-Instruct', fingerprint: 'f00dfeed' })
    await openJudgeTab()
    const term = await screen.findByText(label('evaluations.judgeCriteria'))
    expect(term.parentElement).toHaveTextContent('aciklik, dogruluk')
  })

  it('guvenilir yargicta uyari yerine onay gosterir', async () => {
    mount({
      ...JUDGE,
      trustworthy: true,
      warnings: undefined,
      warning: undefined,
      degenerate_criteria: [],
      parse_failure_rate: 0.02,
      validity: { verdict: 'trusted', checks: [], failed: [], not_measured: [] },
    })
    await openJudgeTab()
    expect(await screen.findByText(label('evaluations.judgeVerdict.trusted'))).toBeInTheDocument()
    expect(screen.queryByText(label('evaluations.judgeVerdict.untrusted'))).not.toBeInTheDocument()
  })

  it('OLCULMEYEN kontrolu gecmis gibi gostermez', async () => {
    // Fazin tum noktasi. Once `trustworthy` iki seye bakip "guvenilir"
    // diyordu; olculmeyen pozisyon yanliligi ve insan uyumu sessizce
    // gecilmis sayiliyordu.
    mount({
      ...JUDGE,
      trustworthy: false,
      warnings: undefined,
      warning: undefined,
      validity: {
        verdict: 'unverified',
        failed: [],
        not_measured: ['position_bias', 'human_agreement'],
        checks: [
          { name: 'discrimination', status: 'passed', detail: 'Puanlar 3 farkli deger aldi.' },
          {
            name: 'position_bias',
            status: 'not_measured',
            detail: 'Pozisyon takasi kosulmadi; yargicin konum yanliligi bilinmiyor.',
          },
          {
            name: 'human_agreement',
            status: 'not_measured',
            detail: 'Insan referans kumesiyle karsilastirilmadi.',
          },
        ],
      },
    })
    await openJudgeTab()
    expect(
      await screen.findByText(label('evaluations.judgeVerdict.unverified')),
    ).toBeInTheDocument()
    // Her kontrolun gerekcesi tek tek yazilir.
    expect(screen.getByText(/Pozisyon takasi kosulmadi/)).toBeInTheDocument()
    expect(screen.getByText(/Insan referans kumesiyle karsilastirilmadi/)).toBeInTheDocument()
    // "Olculmedi" rozeti "gecti"den AYIRT EDILEBILIR olmali.
    expect(screen.getAllByText(label('evaluations.judgeCheckStatus.not_measured'))).toHaveLength(2)
  })

  it('pozisyon yanliligini sayiyla gosterir', async () => {
    // Determinizmin GOREMEDIGI yanlilik. Tekrar-testi guvenilirligi
    // >0.95 olan uretim yargiclarinda bulundu (arXiv 2606.19544).
    mount({
      ...JUDGE,
      position: {
        measured: true,
        pair_count: 40,
        first_position_rate: 0.78,
        position_bias: 0.28,
        conflict_rate: 0.55,
        position_biased: true,
        inconsistent: true,
        reference_win_rate: 0.4,
        warnings: ['Yargic ilk siradaki cevabi sistematik olarak tercih ediyor.'],
      },
    })
    await openJudgeTab()
    expect(await screen.findByText(formatDecimal(0.78, 3))).toBeInTheDocument()
    expect(screen.getByText(formatDecimal(0.55, 3))).toBeInTheDocument()
    expect(
      screen.getByText('Yargic ilk siradaki cevabi sistematik olarak tercih ediyor.'),
    ).toBeInTheDocument()
  })

  it('kappa yaninda ham eslesmenin ne kadar sistigini yazar', async () => {
    // Ham eslesme tek basina raporlanirsa yargic oldugundan iyi gorunur.
    mount({
      ...JUDGE,
      human_agreement: {
        item_count: 50,
        raw_agreement: 0.72,
        kappa: 0.31,
        weights: 'linear',
        inflation: 0.41,
        interpretation: 'zayif',
        floor: 0.6,
        meets_floor: false,
        underpowered: false,
        minimum_items: 20,
      },
    })
    await openJudgeTab()
    expect(await screen.findByText(formatDecimal(0.31, 3))).toBeInTheDocument()
    expect(screen.getByText(formatPercent(0.72))).toBeInTheDocument()
    expect(screen.getByText(formatPercent(0.41))).toBeInTheDocument()
  })

  it('kodlu kontrol gerekcelerini ve uyarilari arayuz dilinde kurar', async () => {
    // Sunucunun cumleleri ASCII Turkce'dir ("Orneklerin %38'i..."); Ingilizce
    // arayuzde Turkce gorunuyorlardi. Kod + sayilar tasiyan kontrol arayuz
    // dilinde, sayilar arayuzun bicimiyle yazilir.
    mount({
      ...JUDGE,
      warnings: undefined,
      warning: undefined,
      validity: {
        verdict: 'untrusted',
        failed: ['readability'],
        not_measured: [],
        checks: [
          {
            name: 'readability',
            status: 'failed',
            detail: "Orneklerin %38'i puanlanamadi.",
            code: 'parse_failures_high',
            params: { unreadable_fraction: 0.375 },
          },
          {
            name: 'human_agreement',
            status: 'passed',
            detail: 'Insan uyumu kappa=0.615385 (iyi).',
            code: 'human_passed',
            params: { kappa: 0.615385, interpretation: 'iyi' },
          },
        ],
      },
      position: {
        measured: true,
        pair_count: 7,
        first_position_rate: 0.5714,
        conflict_rate: 0.1429,
        position_biased: false,
        inconsistent: false,
        underpowered: true,
        warnings: ['Yalnizca 7 cift karsilastirildi; En az 20 cift onerilir.'],
        warning_items: [
          { code: 'position_underpowered', params: { pair_count: 7, minimum_pairs: 20 } },
        ],
      },
      human_agreement: {
        item_count: 5,
        raw_agreement: 0.8,
        kappa: 0.615385,
        weights: null,
        inflation: 0.185,
        interpretation: 'iyi',
        floor: 0.6,
        meets_floor: true,
        underpowered: true,
        minimum_items: 20,
      },
    })
    await openJudgeTab()
    expect(await screen.findByText(/^— 37\.5% of samples could not be scored/)).toBeInTheDocument()
    expect(screen.getByText('— Human agreement kappa=0.615 (substantial).')).toBeInTheDocument()
    expect(
      screen.getByText(
        'Only 7 pairs were compared; at that size the rate itself is noise. At least 20 pairs are recommended.',
      ),
    ).toBeInTheDocument()
    // Kappa'nin sozel karsiligi da cevrilir.
    expect(screen.getByText(/^substantial · /)).toBeInTheDocument()
    expect(screen.queryByText(/puanlanamadi|karsilastirildi/)).toBeNull()
  })

  it('insan uyumu olculmediyse bunu SOYLER', async () => {
    mount()
    await openJudgeTab()
    expect(await screen.findByText(label('evaluations.judgeHumanNotMeasured'))).toBeInTheDocument()
    expect(screen.getByText(label('evaluations.judgePositionNotRun'))).toBeInTheDocument()
  })
})
