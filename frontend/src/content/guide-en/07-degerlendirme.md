# Evaluation

The loss curve tells you how well a model optimises its training objective, not how well it
does your job. Evaluation measures a model on fixed data, against a baseline, with a
confidence interval, so that "is v3 better than v2?" has an honest answer.

## Why a separate evaluation

- **Loss is not the task metric.** Cross-entropy can fall while macro F1 stands still.
- **The validation split is no longer clean.** Early stopping and checkpoint selection looked
  at it, so a number measured there is optimistic.
- **Generation quality does not show in the loss.** Loss scores the reference answer, not the
  text the model writes.
- **Comparisons need a fixed yardstick.** Two versions can only be compared on the same data,
  split and metric settings.

The evaluation container only writes predictions; the backend computes every score in one
place, so metrics do not drift when a container changes.

## The flow

1. In [Evaluations](/app/evaluations), **Create suite**: a dataset version plus a task type.
2. Optionally mark the suite as the **Gold set**; the promotion gate uses it.
3. **Start evaluation** on a model version (or a ready inference session) with a baseline.
4. Read the report: metrics, intervals, error analysis.
5. Compare with earlier results in the **Trend** and **Example diff** tabs.

## Suites

A suite is the *definition* of a measurement: dataset version, task type, split and metric
settings. Results measured with one suite are comparable; results from different suites are
not. Each result carries a suite fingerprint, and changing any setting changes it.

| Task type | Evaluated here | Metrics |
|---|---|---|
| `text-classification` | yes | Precision, recall, F1 (macro, micro, weighted), PR-AUC, ROC-AUC, calibration |
| `llm-sft` | yes | Loss, perplexity, exact match, ROUGE-L, optional LLM judge |
| `asr` | yes | WER and CER (raw and normalised), real-time factor |
| `embedding`, `reranking` | in [Retrieval](/app/docs/rag) | recall@k, MRR, nDCG |
| Others | no | Use the metrics the training run reports |

## Starting an evaluation

The target can be a **model version** (the only target the promotion gate counts), a
checkpoint of a run, or an **inference session** (LLM suites only; useful for comparing, say,
an FP4 and a BF16 serving of the same model; loss is not measured there). The request is
refused at once, not minutes later in the queue, when the platform runs in demo mode, the
version has no checkpoint, the split does not exist, or 4-bit is requested on a machine
without bitsandbytes.

> **Warning:** An adapter trained with QLoRA (on a 4-bit base) scores best on a 4-bit base,
> but inference sessions and merged exports attach it to a bf16 base. Evaluation loads the
> base in bf16 by default so you measure what you will serve. The precision used is shown
> in the report under **Measurement precision**.

**Cancel evaluation** stops a queued or running evaluation; a cancelled run never counts.

## Baselines

Every result is reported against a baseline. If 95% of the test split is "normal", a model
that always says "normal" gets 95% accuracy and catches nothing; its macro F1 is about 0.49.

| Baseline | What it is | Tasks |
|---|---|---|
| **Majority class** | Always predicts the most frequent label | Classification |
| **Random** | A uniform random label (seed 42) | Classification |
| **Previous version** | The latest finished result of a different version on the same suite | All |

## Uncertainty

Each metric is shown with a 95% confidence interval and the evidence behind it:

```
n=51 samples · 95% CI [0.766, 0.945] · measured
```

- **Proportions** (accuracy) use the Wilson interval, which stays sensible for small `n` and
  for values of 0 or 1.
- **Other metrics** (F1, AUC, WER, ROUGE-L, loss, judge score) use a percentile bootstrap:
  1000 resamples with a fixed seed, so the same predictions always give the same interval.
- Fewer than 200 samples is flagged as underpowered, and the report shows the **smallest
  difference** this sample size can detect: about 0.20 at `n = 51`, 0.10 at 200, 0.045 at
  1000.

Two results are compared only when they share the suite fingerprint and the split hash. A
winner is named only when their intervals do not overlap; overlapping intervals do not prove
the models are equal, only that this data cannot tell them apart.

## LLM as a judge

For generative models, a local judge model can score each answer against the reference on
your rubric (for example correctness and completeness, 1–5). Scoring is deterministic
(no sampling), thinking mode is off, and an unreadable answer is left out rather than
counted as zero.

The judge is checked before its average is trusted. The **Judge** tab shows one verdict:

| Verdict | Meaning |
|---|---|
| **Judge is valid** | Every check was measured and passed |
| **Judge not fully verified** | Nothing failed, but some checks were not measured |
| **Judge is not trustworthy** | At least one check failed |

The checks: does it give different scores to different answers; can its answers be read;
does it rate the reference answer above the model's (reference probe); does it prefer
whichever answer comes first (position swap); and, when people have scored a sample in
[Labeling](/app/labeling), does it agree with them (Cohen's kappa).

> **Tip:** A small judge model often fails these checks. Do not decide on its average while
> the verdict says it is not trustworthy; use a stronger judge or a simpler rubric.

## Comparing and promoting

- **Trend** plots a metric across all results of a suite.
- **Example diff** lists the samples that got better or worse between two results. Read the
  ones that got worse before you promote.
- The **promotion gate** on a model version compares the candidate's gold set result with the
  current promoted version. A candidate that is not better, or whose lead is within the noise,
  is blocked unless someone writes a justification. See [Models](/app/docs/modeller).

## Common traps

- **Overfitting the test set:** choose settings on validation; use the gold set only to decide.
- **Leakage:** take the leakage warning seriously; split by group or time when rows from the
  same customer or incident are related.
- **Small sets:** with 50 samples, "4 points better" cannot be claimed.
- **Different conditions:** different quantization, sample limits or suites measure different
  things.
- **No baseline:** 92% accuracy means little when the majority class is 90%.
