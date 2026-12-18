import { screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { Route, Routes } from 'react-router-dom'
import { afterEach, describe, expect, it, vi } from 'vitest'
import EvaluationDetailPage from './EvaluationDetailPage'
import i18n from '@/i18n'
import { formatDecimal, formatPercent } from '@/lib/format'
import { mockApi, renderWithProviders } from '@/test/utils'

/**
 * The judge payload was taken from a LIVE evaluation
 * (`GET /v1/evaluation-runs/f07fee5e-...`). In that run the judge was a 0.5B
 * model and, as expected, it turned out weak: 54% of the samples could not be
 * read, and one criterion gave the same score to all samples.
 *
 * This is not a failure; it is the feature's MAIN job. The test pins exactly
 * this: while the number 1.2692 is visible on screen, the reason it is not
 * trustworthy must be visible NEXT TO it.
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
  // The page reads `useParams().evalRunId`; without a route definition the parameter
  // is empty and the page stays in the loading state forever.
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

describe('Evaluation: judge tab', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('the tab NEVER appears if no judge was used', async () => {
    // Showing an empty tab would be a feature that is promised but not delivered.
    mount(null)
    await waitFor(() => expect(screen.getByRole('tablist')).toBeInTheDocument())
    expect(screen.queryByRole('tab', { name: label('evaluations.judge') })).not.toBeInTheDocument()
  })

  it('shows the reliability verdict BEFORE the mean', async () => {
    mount()
    await openJudgeTab()
    const verdict = await screen.findByText(label('evaluations.judgeVerdict.untrusted'))
    const mean = screen.getByText('1.2692')
    // If the user sees the number first and reads the warning afterwards, the
    // decision has already been made.
    expect(verdict.compareDocumentPosition(mean) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
  })

  it('writes each warning separately', async () => {
    mount()
    await openJudgeTab()
    for (const warning of JUDGE.warnings) {
      expect(await screen.findByText(warning)).toBeInTheDocument()
    }
  })

  it('flags a criterion that does not discriminate', async () => {
    mount()
    await openJudgeTab()
    // A single criterion can stay constant while the overall average looks healthy;
    // that means the criterion measures nothing.
    expect(await screen.findByText('dogruluk')).toBeInTheDocument()
    expect(screen.getByText(label('evaluations.judgeDegenerateCriterion'))).toBeInTheDocument()
    expect(screen.getByText('aciklik')).toBeInTheDocument()
  })

  it('shows the unreadable ratio and separates the scored part', async () => {
    mount()
    await openJudgeTab()
    // 54% could not be read: the average represents only the parsable minority.
    // The percentage format depends on the language (tr: %53,6 · en: 53.6%);
    // so it goes through the formatter.
    expect(await screen.findByText(formatPercent(JUDGE.parse_failure_rate))).toBeInTheDocument()
    expect(screen.getByText('13')).toBeInTheDocument()
  })

  it('STATES that it cannot be compared without an identity', async () => {
    mount()
    await openJudgeTab()
    // This run ran before the identity read-back: there is no fingerprint.
    expect(await screen.findByText(label('evaluations.judgeIdentityMissing'))).toBeInTheDocument()
  })

  it('with an identity shows the fingerprint and the model', async () => {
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

  it('if the identity has no criteria list the criteria are written from the criterion scores', async () => {
    // The old judge payload had no `criteria`; the row must not be left empty.
    mount({ ...JUDGE, model_ref: 'Qwen/Qwen2.5-0.5B-Instruct', fingerprint: 'f00dfeed' })
    await openJudgeTab()
    const term = await screen.findByText(label('evaluations.judgeCriteria'))
    expect(term.parentElement).toHaveTextContent('aciklik, dogruluk')
  })

  it('shows a confirmation instead of a warning for a reliable judge', async () => {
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

  it('does not show an UNMEASURED check as passed', async () => {
    // The whole point of the phase. `trustworthy` used to check two things and say
    // "trustworthy"; unmeasured position bias and human agreement were silently
    // counted as passed.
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
    // The reason for each check is written individually.
    expect(screen.getByText(/Pozisyon takasi kosulmadi/)).toBeInTheDocument()
    expect(screen.getByText(/Insan referans kumesiyle karsilastirilmadi/)).toBeInTheDocument()
    // The "Olculmedi" badge must be DISTINGUISHABLE from "gecti".
    expect(screen.getAllByText(label('evaluations.judgeCheckStatus.not_measured'))).toHaveLength(2)
  })

  it('shows position bias with a number', async () => {
    // The bias that determinism CANNOT SEE. Found in production judges with
    // test-retest reliability >0.95 (arXiv 2606.19544).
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
        warnings: ['The judge systematically prefers the answer in the first slot.'],
      },
    })
    await openJudgeTab()
    expect(await screen.findByText(formatDecimal(0.78, 3))).toBeInTheDocument()
    expect(screen.getByText(formatDecimal(0.55, 3))).toBeInTheDocument()
    expect(
      screen.getByText('The judge systematically prefers the answer in the first slot.'),
    ).toBeInTheDocument()
  })

  it('writes next to kappa how much raw agreement was inflated', async () => {
    // If the raw match is reported alone, the judge looks better than it is.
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

  it('builds coded check justifications and warnings in the UI language', async () => {
    // The server's sentences are ASCII Turkish ("Orneklerin %38'i..."); in the English
    // UI they showed in Turkish. A check that carries a code + numbers is written in
    // the UI language, with the numbers in the UI's format.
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
    // The verbal meaning of Kappa is translated too.
    expect(screen.getByText(/^substantial · /)).toBeInTheDocument()
    expect(screen.queryByText(/puanlanamadi|karsilastirildi/)).toBeNull()
  })

  it('STATES when human agreement was not measured', async () => {
    mount()
    await openJudgeTab()
    expect(await screen.findByText(label('evaluations.judgeHumanNotMeasured'))).toBeInTheDocument()
    expect(screen.getByText(label('evaluations.judgePositionNotRun'))).toBeInTheDocument()
  })
})
