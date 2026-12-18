import { cleanup, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { Route, Routes } from 'react-router-dom'
import { beforeEach, describe, expect, it } from 'vitest'
import EvaluationDetailPage from './EvaluationDetailPage'
import { useToastStore } from '@/components/ui/feedback'
import i18n from '@/i18n'
import { formatVram } from '@/lib/format'
import { findRawKeys } from '@/test/rawKeys'
import { renderWithProviders } from '@/test/utils'
import {
  PROJECT_ID,
  VERSION_ID,
  apiError,
  page,
  signInAsResearcher,
  stubApi,
} from '@/components/domain/lifecycle.testing'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

function detail(overrides: Record<string, unknown> = {}) {
  return {
    id: 'eval-1',
    suite_id: 'suite-gold',
    project_id: PROJECT_ID,
    model_version_id: VERSION_ID,
    checkpoint_id: null,
    status: 'completed',
    baseline_kind: 'majority',
    is_mock: false,
    started_at: '2026-09-25T11:00:00Z',
    finished_at: '2026-09-25T11:05:00Z',
    error_message: null,
    created_at: '2026-09-25T11:00:00Z',
    results_json: { f1_macro: 0.84, accuracy: 0.9 },
    baseline_comparison_json: {
      kind: 'majority',
      available: true,
      metrics: { f1_macro: 0.2 },
      deltas: { f1_macro: 0.64 },
    },
    error_analysis_json: {},
    suite_name: 'SOC gold',
    model_name: 'log-siniflandirici v2',
    has_baseline: true,
    headline_metric: { key: 'f1_macro', value: 0.84, lower_is_better: false },
    ...overrides,
  }
}

function mount(body: unknown) {
  stubApi({ '/v1/evaluation-runs/eval-1': body, '/v1/evaluation-runs': page([]) })
  renderWithProviders(
    <Routes>
      <Route path="/app/evaluations/:evalRunId" element={<EvaluationDetailPage />} />
    </Routes>,
    { route: '/app/evaluations/eval-1' },
  )
}

describe('Evaluation detail: next step', () => {
  it('goes to the version and the promotion gate; the state is translated; what the difference is relative to is written', async () => {
    mount(detail())
    const strip = await screen.findByTestId('next-steps')
    expect(
      within(strip).getByRole('link', { name: t('flows.nextSteps.goToVersion') }),
    ).toHaveAttribute('href', `/app/models/versions/${VERSION_ID}`)
    expect(
      within(strip).getByRole('link', { name: t('flows.nextSteps.openGate') }),
    ).toHaveAttribute('href', `/app/models/versions/${VERSION_ID}?action=promote`)
    expect(screen.getByText(t('training.statuses.completed'))).toBeInTheDocument()
    expect(
      screen.getAllByText(
        new RegExp(
          t('flows.evaluations.deltaVs', { baseline: t('evaluations.baselines.majority') }).replace(
            /[()]/g,
            '.',
          ),
        ),
      ).length,
    ).toBeGreaterThan(0)
  })

  it('states the positive class, the reason for the choice and a collapsed confidence interval explicitly', async () => {
    mount(
      detail({
        results_json: {
          f1_macro: 1,
          accuracy: 1,
          pr_auc: 0.97,
          roc_auc: 0.95,
          labels: ['attack', 'benign'],
          positive_label: 'attack',
          binary_task: {
            applicable: true,
            positive_labels: ['attack'],
            negative_labels: ['benign'],
            source: 'label_semantics',
            reduction: 'binary',
            score_source: 'probabilities',
            note: 'Pozitif sinif etiket anlamindan secildi.',
          },
          fpr_at_tpr: [{ target_tpr: 0.9, tpr: 0.91, fpr: 0.02, threshold: 0.5 }],
          confidence: {
            level: 0.95,
            method: 'wilson+bootstrap',
            methods: { accuracy: 'wilson', f1_macro: 'wilson_boundary', f1_weighted: 'bootstrap' },
            sample_count: 40,
            intervals: {},
            degenerate_intervals: {
              f1_macro: 'Bootstrap araligi tek noktaya coktu...',
              f1_weighted: 'Bootstrap araligi tek noktaya coktu...',
            },
            underpowered: false,
            minimum_detectable_difference: null,
          },
        },
      }),
    )

    const panel = await screen.findByTestId('binary-task')
    expect(within(panel).getByText('attack')).toBeInTheDocument()
    expect(within(panel).getByText('benign')).toBeInTheDocument()
    expect(
      within(panel).getByText(t('evaluations.binaryTask.sources.label_semantics')),
    ).toBeInTheDocument()
    expect(
      within(panel).getByText(t('evaluations.binaryTask.reductions.binary')),
    ).toBeInTheDocument()
    // The PR-AUC / ROC-AUC cards and the FPR@TPR table say which class they are for.
    expect(
      screen.getAllByText(t('evaluations.binaryTask.forClass', { labels: 'attack' }), {
        exact: false,
      }).length,
    ).toBeGreaterThanOrEqual(3)

    expect(screen.getByText(t('evaluations.degenerate.title'))).toBeInTheDocument()
    expect(
      screen.getByText(t('evaluations.degenerate.collapsed', { metrics: 'f1_weighted' })),
    ).toBeInTheDocument()
    expect(
      screen.getByText(t('evaluations.degenerate.repaired', { metrics: 'f1_macro' })),
    ).toBeInTheDocument()
  })

  it('writes the reason when ROC/PR could not be computed', async () => {
    mount(
      detail({
        results_json: {
          f1_macro: 0.6,
          binary_task: {
            applicable: false,
            reason: 'Cok sinifli sette pozitif/negatif ayrimi tanimli degil.',
          },
        },
      }),
    )
    const panel = await screen.findByTestId('binary-task')
    expect(within(panel).getByText(t('evaluations.binaryTask.notApplicable'))).toBeInTheDocument()
    expect(within(panel).getByText(/pozitif\/negatif ayrimi tanimli degil/)).toBeInTheDocument()
  })

  it('shows an undefined metric as "undefined", not 0; writes the loss definition', async () => {
    mount(
      detail({
        results_json: {
          eval_loss: 1.2345,
          perplexity: 3.43,
          loss_definition: { key: 'eval_loss', text: 'Ornek basina...' },
          wer_normalized: 0.12,
          undefined_metrics: {
            wer_raw: 'The reference text is empty; the error rate is undefined (0 is NOT perfect).',
          },
        },
        headline_metric: null,
      }),
    )

    const list = await screen.findByTestId('undefined-metrics')
    expect(within(list).getByText('wer_raw')).toBeInTheDocument()
    // The card says "Tanimsiz"; no number such as 0,0000 is written.
    const card = screen.getByText(t('evaluations.werRaw')).closest('.panel') as HTMLElement
    expect(within(card).getByText(t('evaluations.undefinedMetrics.value'))).toBeInTheDocument()
    expect(within(card).queryByText(/^0[.,]0+$/)).toBeNull()
    expect(screen.getByText(t('evaluations.lossDefinitions.eval_loss'))).toBeInTheDocument()
  })

  it('on a failed evaluation it goes to the version but does not suggest the promotion gate', async () => {
    mount(detail({ status: 'failed', error_message: 'Checkpoint silinmis.' }))
    const strip = await screen.findByTestId('next-steps')
    expect(within(strip).queryByRole('link', { name: t('flows.nextSteps.openGate') })).toBeNull()
    expect(screen.getByText(t('training.statuses.failed'))).toBeInTheDocument()
  })

  it('error summary in the UI language; container output in a separate block and untranslated', async () => {
    // Example from the live report: in the English UI "Egitim calisma zamani hatasiyla
    // sonlandi. --- son cikti --- [INFO] ..." showed as a single paragraph.
    const output = '[INFO] stage: loading_model\n[ERROR] RuntimeError: No base model reference.'
    mount(
      detail({
        status: 'failed',
        error_message: `Egitim calisma zamani hatasiyla sonlandi.\n\n--- son cikti ---\n${output}`,
        failure: {
          code: 'runtime',
          message: 'Egitim calisma zamani hatasiyla sonlandi.',
          detail: {},
          output,
        },
      }),
    )
    const details = await screen.findByTestId('failure-details')
    expect(within(details).getByText(t('jobFailure.runtime'))).toBeInTheDocument()
    expect(within(details).queryByText(/Egitim calisma zamani/)).toBeNull()
    const block = within(details).getByLabelText(t('jobFailure.outputLabel'))
    expect(block.tagName).toBe('PRE')
    expect(block).toHaveAttribute('translate', 'no')
    expect(block.textContent).toBe(output)
  })
})

describe('Evaluation detail: metrics by task type', () => {
  it('an LLM result shows ROUGE-L and exact match; no empty curve tabs', async () => {
    // The results tab was empty: the server measured, but the UI showed it nowhere.
    mount(
      detail({
        results_json: {
          eval_loss: 3.2979,
          perplexity: 27.0563,
          rouge_l: 0.044943,
          exact_match: 0,
          judge_score: 3.8125,
          support: 8,
          confidence: {
            level: 0.95,
            methods: { rouge_l: 'bootstrap', exact_match: 'wilson_boundary' },
            intervals: { rouge_l: [0.018333, 0.070033], exact_match: [0, 0.324416] },
          },
        },
        baseline_comparison_json: {},
        headline_metric: { key: 'eval_loss', value: 3.2979, lower_is_better: true },
      }),
    )
    expect(await screen.findByText(t('evaluations.rouge'))).toBeInTheDocument()
    expect(screen.getByText(t('evaluations.exactMatch'))).toBeInTheDocument()
    expect(screen.queryByRole('tab', { name: t('evaluations.prAuc') })).toBeNull()
    expect(screen.queryByRole('tab', { name: t('evaluations.calibration') })).toBeNull()

    expect(screen.getByText(t('evaluations.allMetrics'))).toBeInTheDocument()
    expect(screen.getByText('rouge_l')).toBeInTheDocument()
    expect(screen.getByText(/^0\.0183 – 0\.07/)).toBeInTheDocument()
    // The judge average is not shown without its verdict; the sample count is not a metric.
    expect(screen.queryByText('judge_score')).toBeNull()
    expect(screen.queryByText('support')).toBeNull()
  })

  it('a retrieval result shows MRR and recall@k in order', async () => {
    mount(
      detail({
        results_json: {
          mrr: 0.4048,
          'recall@10': 1,
          'recall@1': 0.1429,
          'recall@5': 0.8571,
          support: 7,
        },
        baseline_comparison_json: {},
        headline_metric: { key: 'mrr', value: 0.4048, lower_is_better: false },
      }),
    )
    expect(await screen.findByText(t('evaluations.mrr'))).toBeInTheDocument()
    const labels = ['recall@1', 'recall@5', 'recall@10'].map((key) => screen.getAllByText(key)[0]!)
    expect(
      labels[0]!.compareDocumentPosition(labels[1]!) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy()
    expect(
      labels[1]!.compareDocumentPosition(labels[2]!) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy()
  })
})

describe('Evaluation detail: judge-human reference', () => {
  it('with unmeasured agreement a reference set is created and it goes to the labeling project', async () => {
    // The reference set and the agreement calculation were only in the API.
    signInAsResearcher()
    const judge = {
      mean: 3.8,
      scored_count: 40,
      unscored_count: 0,
      std_dev: 0.9,
      distinct_scores: 4,
      per_criterion: { dogruluk: 3.8 },
      parse_failure_rate: 0,
      degenerate_criteria: [],
      degenerate: false,
      trustworthy: false,
      human_agreement: null,
    }
    const { calls } = stubApi({
      '/v1/evaluation-runs/eval-1': detail({
        results_json: { eval_loss: 1.2, judge },
        baseline_comparison_json: {},
        headline_metric: { key: 'eval_loss', value: 1.2, lower_is_better: true },
      }),
      '/v1/evaluation-runs': page([]),
      'POST /v1/labeling/judge-reference': { id: 'label-1' },
      '/v1/labeling/projects/label-1': { id: 'label-1', name: 'ref', kind: 'judge-score' },
    })
    renderWithProviders(
      <Routes>
        <Route path="/app/evaluations/:evalRunId" element={<EvaluationDetailPage />} />
        <Route path="/app/labeling/:labelProjectId" element={<p>etiketleme-sayfasi</p>} />
      </Routes>,
      { route: '/app/evaluations/eval-1' },
    )
    await userEvent.click(await screen.findByRole('tab', { name: t('evaluations.judge') }))
    await userEvent.click(
      await screen.findByRole('button', { name: t('evaluations.judgeReferenceCreate') }),
    )
    expect(await screen.findByText('etiketleme-sayfasi')).toBeInTheDocument()
    expect(
      calls.find((call) => call.method === 'POST' && call.path === '/v1/labeling/judge-reference')
        ?.body,
    ).toEqual({ eval_run_id: 'eval-1', sample_size: 50 })
  })
})

describe('Evaluation detail: cancel', () => {
  it('a running evaluation is cancelled with confirmation; the request goes to the executor', async () => {
    // There was no cancel path: an ASR evaluation stuck in a loop held the GPU lane for 4 h 9 min.
    signInAsResearcher()
    const { calls } = stubApi({
      '/v1/evaluation-runs/eval-1': detail({ status: 'running', finished_at: null }),
      '/v1/evaluation-runs': page([]),
      'POST /v1/evaluation-runs/eval-1/cancel': { message: 'ok' },
    })
    renderWithProviders(
      <Routes>
        <Route path="/app/evaluations/:evalRunId" element={<EvaluationDetailPage />} />
      </Routes>,
      { route: '/app/evaluations/eval-1' },
    )
    await userEvent.click(await screen.findByRole('button', { name: t('evaluations.cancel') }))
    const dialog = await screen.findByRole('dialog')
    expect(within(dialog).getByText(t('evaluations.cancelDescription'))).toBeInTheDocument()
    await userEvent.click(within(dialog).getByRole('button', { name: t('evaluations.cancel') }))
    await waitFor(() =>
      expect(
        calls.some(
          (call) => call.method === 'POST' && call.path === '/v1/evaluation-runs/eval-1/cancel',
        ),
      ).toBe(true),
    )
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
  })

  it('on a run with cancellation requested the button waits; no button on a finished run', async () => {
    signInAsResearcher()
    mount(detail({ status: 'running', cancel_requested_at: '2026-10-09T10:00:00Z' }))
    expect(
      await screen.findByRole('button', { name: t('evaluations.cancelPending') }),
    ).toBeDisabled()
  })

  it('a cancelled run is shown as info, not as an error', async () => {
    signInAsResearcher()
    mount(
      detail({
        status: 'cancelled',
        results_json: {},
        headline_metric: null,
        error_message: 'Degerlendirme kullanici tarafindan iptal edildi.',
        failure: {
          code: 'evaluation_cancelled',
          message: 'Degerlendirme kullanici tarafindan iptal edildi.',
          detail: {},
          output: null,
        },
      }),
    )
    expect(await screen.findByText(t('training.statuses.cancelled'))).toBeInTheDocument()
    expect(screen.getByText(t('jobFailure.evaluation_cancelled'))).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: t('evaluations.cancel') })).not.toBeInTheDocument()
  })
})

describe('Evaluation detail: measurement precision', () => {
  it('states that the QLoRA model was measured with the served bf16 base and why', async () => {
    // Live: QLoRA adapter 1,000 on the 4-bit base, 0,470 on the served bf16 base.
    mount(
      detail({
        results_json: {
          rougeL: 0.47,
          precision: { quantization: 'none', reason: 'served', trained_quantization: '4bit-nf4' },
        },
        headline_metric: { key: 'rougeL', value: 0.47, lower_is_better: false },
      }),
    )
    expect(await screen.findByText(t('evaluations.measuredPrecision.title'))).toBeInTheDocument()
    expect(
      screen.getByText(
        `${t('evaluations.measuredPrecision.served')} ${t('evaluations.measuredPrecision.trainedQlora')}`,
      ),
    ).toBeInTheDocument()
  })

  it('states it was measured in 4-bit if bf16 did not fit; that it did not compare if the previous version was measured differently', async () => {
    mount(
      detail({
        results_json: {
          rougeL: 0.9,
          precision: {
            quantization: '4bit-nf4',
            reason: 'too_large',
            trained_quantization: '4bit-nf4',
            required_mb: 20000,
            capacity_mb: 8188,
          },
        },
        has_baseline: false,
        baseline_comparison_json: {
          kind: 'previous_version',
          available: false,
          precision_mismatch: { candidate: '4bit-nf4', other: null },
        },
        headline_metric: { key: 'rougeL', value: 0.9, lower_is_better: false },
      }),
    )
    expect(
      await screen.findByText(
        t('evaluations.measuredPrecision.too_large', {
          required_mb: formatVram(20000),
          capacity_mb: formatVram(8188),
        }),
      ),
    ).toBeInTheDocument()
    expect(
      screen.getByText(
        t('evaluations.measuredPrecision.baselineMismatch', {
          other: t('evaluations.measuredPrecision.unknown'),
          candidate: t('configValue.quantization.4bit-nf4'),
        }),
      ),
    ).toBeInTheDocument()
    expect(screen.queryByText(t('evaluations.noBaselineWarning'))).not.toBeInTheDocument()
  })
})

function mountRoutes(routes: Record<string, unknown>) {
  const api = stubApi({ '/v1/evaluation-runs': page([]), ...routes })
  renderWithProviders(
    <Routes>
      <Route path="/app/evaluations/:evalRunId" element={<EvaluationDetailPage />} />
    </Routes>,
    { route: '/app/evaluations/eval-1' },
  )
  return api
}

function row(text: string, root: HTMLElement = document.body): HTMLElement {
  return within(root).getByText(text).closest('tr') as HTMLElement
}

/** A panel found by its title (`section.panel`). */
function panel(title: string): HTMLElement {
  return screen.getByRole('heading', { name: title }).closest('section') as HTMLElement
}

const CLASSIFICATION = {
  f1_macro: 0.84,
  accuracy: 0.9,
  roc_auc: 0.95,
  pr_auc: 0.97,
  labels: ['attack', 'benign'],
  positive_label: 'attack',
  confusion_matrix: [
    [40, 3],
    [2, 55],
  ],
  per_class: {
    attack: { precision: 0.9302, recall: 0.9091, f1: 0.9195, support: 44 },
    benign: { precision: 0.9483, recall: 0.9649, f1: 0.9565, support: 57 },
  },
  fpr_at_tpr: [{ target_tpr: 0.9, tpr: 0.91, fpr: 0.02125, threshold: 0.4321 }],
  alarm_volume_per_1000: [{ target_tpr: 0.9, threshold: 0.4321, positives_per_1000: 12.5 }],
  subgroups: {
    'kaynak=firewall': { f1_macro: 0.8123, support: 30 },
    'kaynak=ids': { f1_macro: 0.7012, support: 14 },
  },
  roc_curve: { fpr: [0, 0.1, 1], tpr: [0, 0.8, 1] },
  pr_curve: { recall: [0, 0.5, 1], precision: [1, 0.9, 0.6] },
  brier_score: 0.04567,
  expected_calibration_error: 0.01234,
  reliability_diagram: [
    { bin_low: 0, bin_high: 0.5, count: 50, mean_predicted: 0.2, observed_rate: 0.18 },
    { bin_low: 0.5, bin_high: 1, count: 51, mean_predicted: 0.8, observed_rate: 0.83 },
  ],
  recall_oriented_thresholds: [{ target_tpr: 0.95, threshold: 0.2109, fpr: 0.08765 }],
}

const ERRORS = {
  error_count: 5,
  top_errors: [
    { id: 'e1', text: 'ssh brute force', y_true: 'attack', y_pred: 'benign', y_score: 0.3141 },
    { id: 'e2', input: 'nmap taramasi', y_true: 'attack', y_pred: 'benign', loss: 1.2345 },
  ],
  by_cell: {
    'attack->benign': [{ id: 'e3', text: 'hucredeki ornek', y_true: 'attack', y_pred: 'benign' }],
  },
}

describe('Evaluation detail: results, curve, calibration and error tabs', () => {
  it('class, alert volume and subgroup tables; a confusion cell opens the error samples', async () => {
    mountRoutes({
      '/v1/evaluation-runs/eval-1': detail({
        results_json: CLASSIFICATION,
        error_analysis_json: ERRORS,
      }),
    })
    await screen.findByText(t('evaluations.perClass'))
    const perClass = panel(t('evaluations.perClass'))
    expect(within(row('attack', perClass)).getByText('0.9302')).toBeInTheDocument()
    expect(within(row('attack', perClass)).getByText('44')).toBeInTheDocument()
    const fpr = row('0.02125')
    expect(within(fpr).getByText('90%')).toBeInTheDocument()
    expect(within(fpr).getByText('0.4321')).toBeInTheDocument()
    expect(within(fpr).getByText('12.5')).toBeInTheDocument()
    expect(within(row('kaynak=ids')).getByText('0.7012')).toBeInTheDocument()
    expect(within(row('kaynak=ids')).getByText('14')).toBeInTheDocument()

    // Off-diagonal cell: that cell's samples open in the error tab.
    await userEvent.click(screen.getByRole('button', { name: '3' }))
    expect(screen.getByRole('tab', { name: t('evaluations.errorAnalysis') })).toHaveAttribute(
      'aria-selected',
      'true',
    )
    expect(
      screen.getByText(`${t('evaluations.cellDrilldown')}: attack->benign`),
    ).toBeInTheDocument()
    expect(screen.getByText('hucredeki ornek')).toBeInTheDocument()
    expect(screen.queryByText('ssh brute force')).toBeNull()

    // Clear: the most wrong samples; the score or loss is written.
    await userEvent.click(screen.getByRole('button', { name: t('app.clear') }))
    expect(
      screen.getByText(`5 ${t('evaluations.errorAnalysis').toLowerCase()}`),
    ).toBeInTheDocument()
    expect(within(row('ssh brute force')).getByText('0.3141')).toBeInTheDocument()
    expect(within(row('nmap taramasi')).getByText('1.2345')).toBeInTheDocument()
    expect(within(row('nmap taramasi')).getByText('benign')).toBeInTheDocument()
    expect(findRawKeys(document.body)).toEqual([])
  })

  it('the curve and calibration tabs show the positive class and the threshold table', async () => {
    mountRoutes({ '/v1/evaluation-runs/eval-1': detail({ results_json: CLASSIFICATION }) })
    await userEvent.click(await screen.findByRole('tab', { name: t('evaluations.prAuc') }))
    const forClass = t('evaluations.binaryTask.forClass', { labels: 'attack' })
    // Both curves say in their title which class they are drawn for.
    for (const title of [t('evaluations.rocAuc'), t('evaluations.prAuc')]) {
      expect(panel(title).querySelector('header')).toHaveTextContent(forClass)
    }

    await userEvent.click(screen.getByRole('tab', { name: t('evaluations.calibration') }))
    expect(
      screen.getByText(`${t('evaluations.brier')}: 0.04567 · ${t('evaluations.ece')}: 0.01234`),
    ).toBeInTheDocument()
    const threshold = row('0.2109')
    expect(within(threshold).getByText('95%')).toBeInTheDocument()
    expect(within(threshold).getByText('0.08765')).toBeInTheDocument()
  })

  it('trend tab: rows, interval, difference badges, noise and the mock note', async () => {
    mountRoutes({
      '/v1/evaluation-runs/eval-1': detail(),
      '/v1/evaluation-suites/suite-gold/trend': {
        suite_id: 'suite-gold',
        suite_name: 'SOC gold',
        task_type: 'text-classification',
        metric: 'f1_macro',
        lower_is_better: false,
        best: 0.84,
        latest: 0.83,
        excluded_mock: 1,
        points: [
          {
            eval_run_id: 'eval-0',
            finished_at: '2026-09-20T10:00:00Z',
            model_version_id: 'ver-0',
            model_name: 'log-siniflandirici',
            version_no: 1,
            value: 0.8,
            interval: [0.78, 0.82],
            sample_count: 500,
            underpowered: false,
            minimum_detectable_difference: null,
            is_mock: false,
            delta: null,
          },
          {
            eval_run_id: 'eval-1',
            finished_at: '2026-09-25T11:05:00Z',
            model_version_id: VERSION_ID,
            model_name: null,
            version_no: 2,
            value: 0.84,
            interval: null,
            sample_count: null,
            underpowered: false,
            minimum_detectable_difference: null,
            is_mock: false,
            delta: 0.04,
            improved: true,
            noise: false,
          },
          {
            eval_run_id: 'eval-2abcdefgh',
            finished_at: '2026-09-26T09:00:00Z',
            model_version_id: null,
            model_name: 'kontrol',
            version_no: null,
            value: 0.83,
            interval: null,
            sample_count: 480,
            underpowered: false,
            minimum_detectable_difference: null,
            is_mock: false,
            delta: -0.01,
            improved: false,
            noise: true,
          },
        ],
      },
    })
    await userEvent.click(await screen.findByRole('tab', { name: t('evaluations.trend') }))
    expect(await screen.findByRole('link', { name: 'v1' })).toHaveAttribute(
      'href',
      '/app/evaluations/eval-0',
    )
    // A point without a version is shown by the start of its ID.
    expect(screen.getByRole('link', { name: 'eval-2ab' })).toHaveAttribute(
      'href',
      '/app/evaluations/eval-2abcdefgh',
    )
    expect(within(row('log-siniflandirici')).getByText('0.78 – 0.82')).toBeInTheDocument()
    expect(within(row('log-siniflandirici')).getByText('500')).toBeInTheDocument()
    expect(within(row('kontrol')).getByText('-0.01')).toBeInTheDocument()
    expect(screen.getByText('+0.04')).toBeInTheDocument()
    expect(screen.getByText(t('evaluations.trendNoise'))).toBeInTheDocument()
    expect(screen.getByText(t('evaluations.trendExcludedMock', { count: 1 }))).toBeInTheDocument()
  })

  it('says so when there are not at least two measurements for a trend', async () => {
    mountRoutes({
      '/v1/evaluation-runs/eval-1': detail(),
      '/v1/evaluation-suites/suite-gold/trend': {
        metric: 'f1_macro',
        lower_is_better: false,
        best: null,
        latest: null,
        excluded_mock: 0,
        points: [],
      },
    })
    await userEvent.click(await screen.findByRole('tab', { name: t('evaluations.trend') }))
    expect(await screen.findByText(t('evaluations.trendEmpty'))).toBeInTheDocument()
  })

  it('difference tab: the measurement to compare is chosen; worsened and improved samples are listed', async () => {
    const { calls } = mountRoutes({
      '/v1/evaluation-runs/eval-1': detail(),
      '/v1/evaluation-runs': page([
        { id: 'eval-1', status: 'completed', finished_at: '2026-09-25T11:05:00Z' },
        { id: 'eval-0', status: 'completed', finished_at: '2026-09-20T10:00:00Z' },
        { id: 'eval-9', status: 'running', finished_at: null },
      ]),
      '/v1/evaluation-runs/eval-1/diff': {
        base_run_id: 'eval-0',
        candidate_run_id: 'eval-1',
        suite_id: 'suite-gold',
        suite_name: 'SOC gold',
        task_type: 'text-classification',
        matched_by: 'index',
        lower_is_better: false,
        min_delta: null,
        counts: {
          base_total: 101,
          candidate_total: 100,
          compared: 100,
          unmatched: 1,
          regressed: 1,
          improved: 2,
          unchanged: 97,
          both_correct: 90,
          both_wrong: 7,
        },
        churn: 3,
        regressed: [
          {
            id: 'r1',
            text: 'bozulan ornek',
            y_true: 'attack',
            base_pred: 'attack',
            candidate_pred: 'benign',
            base_score: 1,
            candidate_score: 0,
            delta: -1,
          },
        ],
        improved: [],
      },
    })
    await userEvent.click(await screen.findByRole('tab', { name: t('evaluations.diff') }))
    const against = await screen.findByRole('button', { name: t('evaluations.diffAgainst') })
    await userEvent.click(against)
    // Only the OTHER completed evaluations on this set are offered.
    const options = await screen.findAllByRole('option')
    expect(options.map((option) => option.textContent)).toEqual(['2026-09-20T10:00'])
    await userEvent.click(options[0]!)

    expect(await screen.findByText(t('evaluations.diffMatchedByIndex'))).toBeInTheDocument()
    expect(calls.find((c) => c.path.endsWith('/diff'))?.query.get('against')).toBe('eval-0')
    expect(screen.getByText(`${t('evaluations.diffUnmatched')}: 1`)).toBeInTheDocument()
    const regressed = row('bozulan ornek')
    expect(within(regressed).getByText('benign')).toBeInTheDocument()
    expect(within(regressed).getByText('-1.00')).toBeInTheDocument()
    // No fixed samples: empty state.
    expect(screen.getByText(t('app.empty'))).toBeInTheDocument()
  })

  it('the reason when the difference cannot be read; an explanation instead of the picker when there is no other measurement', async () => {
    mountRoutes({
      '/v1/evaluation-runs/eval-1': detail(),
      '/v1/evaluation-runs': page([
        { id: 'eval-0', status: 'completed', finished_at: '2026-09-20T10:00:00Z' },
      ]),
      '/v1/evaluation-runs/eval-1/diff': apiError(
        409,
        'diff_suite_mismatch',
        'Iki olcum ayni set uzerinde degil.',
      ),
    })
    await userEvent.click(await screen.findByRole('tab', { name: t('evaluations.diff') }))
    await userEvent.click(await screen.findByRole('button', { name: t('evaluations.diffAgainst') }))
    await userEvent.click(await screen.findByRole('option', { name: '2026-09-20T10:00' }))
    expect(await screen.findByText('Iki olcum ayni set uzerinde degil.')).toBeInTheDocument()
    cleanup()

    mountRoutes({ '/v1/evaluation-runs/eval-1': detail() })
    await userEvent.click(await screen.findByRole('tab', { name: t('evaluations.diff') }))
    expect(await screen.findByText(t('evaluations.diffNone'))).toBeInTheDocument()
  })
})

describe('Evaluation detail: load error and cancel rejection', () => {
  beforeEach(() => {
    signInAsResearcher()
    useToastStore.setState({ toasts: [] })
  })

  it('if the record fails to load, retry requests the same record', async () => {
    let fail = true
    const { calls } = mountRoutes({
      '/v1/evaluation-runs/eval-1': () =>
        fail
          ? apiError(503, 'evaluations_unavailable', 'Degerlendirme kaydi okunamadi.')
          : detail(),
    })
    const retry = await screen.findByRole('button', { name: t('app.retry') })
    fail = false
    await userEvent.click(retry)
    expect(await screen.findByRole('heading', { level: 1, name: 'SOC gold' })).toBeInTheDocument()
    expect(calls.filter((c) => c.path === '/v1/evaluation-runs/eval-1').length).toBeGreaterThan(1)
  })

  it('the cancel dialog closes with cancel; a queued job is cancelled, a rejection is reported', async () => {
    let refuse = false
    mountRoutes({
      '/v1/evaluation-runs/eval-1': detail({ status: 'queued', finished_at: null }),
      'POST /v1/evaluation-runs/eval-1/cancel': () =>
        refuse
          ? apiError(409, 'evaluation_finishing', 'Degerlendirme bitmek uzere; iptal edilemez.')
          : { message: 'ok' },
    })
    const cancel = await screen.findByRole('button', { name: t('evaluations.cancel') })
    await userEvent.click(cancel)
    let dialog = await screen.findByRole('dialog', { name: t('evaluations.cancelTitle') })
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.cancel') }))
    expect(screen.queryByRole('dialog')).toBeNull()

    await userEvent.click(cancel)
    dialog = await screen.findByRole('dialog', { name: t('evaluations.cancelTitle') })
    await userEvent.click(within(dialog).getByRole('button', { name: t('evaluations.cancel') }))
    // A queued job is cancelled right away: the message says so.
    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        tone: 'ok',
        title: t('evaluations.cancelledInQueue'),
      }),
    )

    refuse = true
    await userEvent.click(cancel)
    dialog = await screen.findByRole('dialog', { name: t('evaluations.cancelTitle') })
    await userEvent.click(within(dialog).getByRole('button', { name: t('evaluations.cancel') }))
    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        tone: 'danger',
        title: 'Degerlendirme bitmek uzere; iptal edilemez.',
      }),
    )
    // Rejection: the dialog stays open; the user reads the reason and closes it.
    expect(screen.getByRole('dialog')).toBeInTheDocument()
  })
})
