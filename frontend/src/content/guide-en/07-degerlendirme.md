# Evaluation

This chapter shows how to measure a model on fixed data, separately from training:
creating an evaluation suite, starting an evaluation, choosing a baseline, reading the
metrics of each task type and interpreting confidence intervals. It then covers scoring
generative models with an LLM judge, how the judge itself is checked, and comparing
results over time.

## Why a separate evaluation

The loss curve you see during training tells you how well the model optimizes its training
objective; it does not tell you how well it does your job. The two drift apart for several
reasons:

- Loss is not the task metric. A classifier's cross-entropy can fall while its macro F1
  stands still; a language model's perplexity can improve while its instruction following
  gets worse.
- The validation data is no longer clean. Early stopping and best-checkpoint selection
  looked at the validation split, so a number measured there is optimistic because of that
  selection (general ML knowledge: _selection bias_).
- Generation quality does not show in the loss. The loss measures the probability of the
  reference answer, not how correct the text the model writes is.
- A comparison needs a fixed yardstick. "Is v3 better than v2?" can only be answered when
  both were measured on the same data, the same split and the same metric settings.

That is why evaluation in Akort is a separate job: the model produces predictions on the
test split of a fixed evaluation suite, the scores are computed in one place, and every
result is reported against a baseline, with a confidence interval.

> **Technical detail:** The evaluation container (`training/evaluation/evaluate.py`) only
> produces predictions. It writes `predictions.jsonl`, one line per example, to object
> storage (`evaluations/<run>/`). The backend does the scoring (`services/evaluation.py`,
> with the metrics in `services/metrics_compute.py`). This keeps the metric logic for each
> task type in one place, where it can be tested, and a new container version cannot
> change it without anyone noticing.

## The flow

1. On the [Evaluations](/app/evaluations) page, define an evaluation suite with **Create
   suite** (a dataset version and a task type).
2. If you want, make the suite the **Gold set**; the promotion gate uses it.
3. With **Start evaluation**, run a model version (or a ready inference session) on the
   suite and choose a baseline.
4. On the report page, read the metrics, the confidence intervals and the error analysis.
5. Compare with earlier measurements in the **Trend** and **Example diff** tabs.
6. For the decision, go to the promotion gate on the model version page ([Models and
   publishing](/app/docs/modeller)).

## Suites

An evaluation suite is the definition of a measurement: which dataset version, which task
type, which split and which metric settings. Models change; the suite stays fixed. Results
measured with the same suite can be compared with each other; results from different
suites cannot.

> **Technical detail:** Every result carries a **suite version**. It is not a number
> someone increments by hand but a fingerprint computed from the task type, the modality,
> the dataset version and the `metric_config` fields
> (`services/evidence.py · suite_version`). If a single suite setting changes, the
> fingerprint changes too, and a direct comparison with older results is refused.

### Creating a suite

On the [Evaluations](/app/evaluations) page, **Create suite** opens these fields:

| Field                        | What it does                                                                        |
| ---------------------------- | ----------------------------------------------------------------------------------- |
| **Suite name**               | Must be unique within the project; a name already in use returns `suite_name_taken` |
| **Task type**                | Lists `text-classification`, `llm-sft`, `embedding` and `asr` (see the note below)  |
| **Datasets** and **Version** | Only validated (`ready`) versions are listed                                        |
| **Gold set**                 | When ticked, the suite becomes the project's gold set                               |

The interface fills in the suite's metric settings (`metric_config`) for you: the primary
metric is `f1_macro` for classification and `eval_loss` for the other types; the measured
split is `test`; the default baseline is `majority`; the fixed TPR points are
`0.9, 0.95, 0.99`; error analysis lists at most 50 examples.

> **Note:** `embedding` appears in the list, but the evaluation pipeline does not accept
> this type; creating the suite is refused with `task_type_not_evaluable`. Embedding and
> reranking quality is measured on the Retrieval page described in [RAG and
> retrieval](/app/docs/rag).

### Task types you can evaluate

A task type can be evaluated when two things hold: the container can produce predictions
for it, and the backend can score those predictions.

| Task type                                                                                        | Evaluation | Note                                                                           |
| ------------------------------------------------------------------------------------------------ | ---------- | ------------------------------------------------------------------------------ |
| `text-classification`                                                                            | Yes        | Classification metrics, curves, calibration                                    |
| `llm-sft`                                                                                        | Yes        | Loss, perplexity, exact match and ROUGE-L (raw and normalized), optional judge |
| `asr`                                                                                            | Yes        | WER and CER (raw and normalized), RTF                                          |
| `embedding`, `reranking`                                                                         | No         | Measured on the Retrieval page                                                 |
| `llm-preference`                                                                                 | No         | Preference data has no single reference answer                                 |
| `llm-pretrain`                                                                                   | No         | Raw text has no prompt and answer; look at the perplexity of the training run  |
| `token-classification`, `image-classification`, `tabular-classification`, `audio-classification` | No         | The runner has no path for these                                               |

### Advanced suite settings (`metric_config`)

The dialog also asks for **Measured split** (`split`), **Sample count** (`max_samples`),
**Positive class** (`positive_label`) and **Subgroup field** (`subgroup_field`) for
classification, and **System prompt** (`system_prompt`) and the judge for `llm-sft`. The
other fields below can only be given through the API, when the suite is created
(`POST /api/v1/evaluation-suites`, with `metric_config` in the body). The settings cannot
be changed after the suite is created; for a different setting you create a new suite.
This is on purpose: a request that sends settings per run (the `config` field) is refused
with `run_config_not_supported`, because two results carrying the same suite version would
then have measured different things.

| Field                                | Default                                                      | Task                                | What it does                                                                                                                        |
| ------------------------------------ | ------------------------------------------------------------ | ----------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| `split`                              | `test`                                                       | All                                 | The measured split. If the split does not exist or is empty: `split_not_found`; the evaluation never falls back to another split    |
| `primary_metric`                     | Depends on the task                                          | All                                 | The metric the list, the trend and the promotion gate look at                                                                       |
| `baseline`                           | `majority`                                                   | All                                 | The default baseline in the evaluation dialog                                                                                       |
| `quantization`                       | The served precision (bf16); 4-bit when memory is not enough | `llm-sft`                           | `auto`, `4bit-nf4`, `8bit` or `none`; see below                                                                                     |
| `max_samples`                        | None (all)                                                   | All                                 | Measures the first N rows of the split                                                                                              |
| `generation_max_new_tokens`          | 128                                                          | `llm-sft`                           | Maximum number of tokens in a generated answer                                                                                      |
| `system_prompt`                      | None                                                         | `llm-sft`                           | A system prompt added to the messages                                                                                               |
| `positive_label` / `negative_labels` | Automatic                                                    | Classification                      | Choice of the positive class for ROC and PR                                                                                         |
| `tpr_operating_points`               | `[0.9, 0.95, 0.99]`                                          | Classification                      | The points where FPR is computed at a fixed TPR                                                                                     |
| `compute_calibration`                | `false` (always on in the Health domain)                     | Classification                      | Brier score, ECE and the reliability diagram                                                                                        |
| `subgroup_field`                     | None                                                         | Classification                      | The field name used to compute subgroup performance                                                                                 |
| `error_analysis_top_n`               | 50                                                           | All                                 | Number of examples listed in the error analysis                                                                                     |
| `turkish_normalization`              | `true`                                                       | `asr`                               | Turkish rules in normalized WER and CER                                                                                             |
| `judge`                              | Off                                                          | `llm-sft`                           | The LLM judge configuration (see [LLM as a judge](/app/docs/degerlendirme#llm-as-a-judge))                                          |
| `seed`                               | 42                                                           | All                                 | Random seed in the container                                                                                                        |
| `per_device_batch_size`              | 8                                                            | All (classification and generation) | Number of examples processed at once during evaluation (1–64)                                                                       |
| `max_seq_length`                     | 256                                                          | Classification                      | Number of tokens the input is cut to (32–1,048,576; for an encoder it is capped at the model's position table, and the log says so) |

The run settings (`seed`, `per_device_batch_size`, `max_seq_length`, `max_samples`,
`generation_max_new_tokens`, `subgroup_field`) are checked against the schema of the
`evaluation-only` template when the suite is created; an invalid value is refused with
`metric_config_invalid`. Fields not given are written into the run with their defaults, so
the container's `config.json` shows what was measured with.

> **Note:** In models with a thinking mode (hybrid models such as Qwen3), the chat
> template writes an empty `<think></think>` block at the start of every answer during
> training, and the fine-tuned model writes it too when it generates. Evaluation separates
> this block from the answer: the metrics and the judge see only the answer, and the raw
> text stays in the prediction line as `y_pred_raw`. If the generation budget runs out
> before the block closes (the model was cut off while thinking), the answer counts as
> empty.

### Gold set

The gold set is the project's official yardstick: the promotion gate on the model version
page compares the candidate and the currently promoted version on this suite.

- A project can have one gold set. When you press **Make gold** on a suite card and the
  project already has a gold set, that suite loses its mark automatically. **Remove gold
  mark** takes the mark away.
- Without a gold set in the project, the promotion gate does not apply, and it says so.
- Base the gold set on a test split that represents the real distribution you want to
  measure, was never seen in training and is large enough (see [Common
  traps](/app/docs/degerlendirme#common-traps)).

For the details of the gate, see [Models and publishing](/app/docs/modeller).

### Deleting a suite

Someone with the `evaluation:delete` permission in the project can delete a suite
(**Maintainer**, **Owner** or an administrator); the button is shown only with this
permission. Press the trash icon on the suite card (**Delete suite**) to open a
confirmation dialog; type the suite name shown next to **Type to confirm:** exactly and
press **Confirm**.

- All of the suite's evaluations, metrics and prediction and judge files
  (`evaluations/<run>/`) are deleted permanently.
- The dataset and version the suite uses are not deleted. You can delete the dataset
  separately from the Datasets page.
- A gold set cannot be deleted (`suite_is_gold`): the button is disabled on the gold set.
  Remove the gold mark first, or make another suite the gold set.
- A suite with a queued or running evaluation cannot be deleted (`suite_runs_active`):
  wait for it to finish or cancel the run (see
  [Cancelling](/app/docs/degerlendirme#cancelling)).
- The deletion is written to the audit log as `evaluation_suite.delete`. The API has an
  optional `reason` field.

> **Warning:** The results of a deleted suite do not come back. If a model version's
> evidence file or a trend chart relies on this suite's results, keep that in mind before
> you delete it.

## Starting an evaluation

The **Start evaluation** dialog opens from the Evaluations page. The same dialog also
opens, with the target already fixed, from a model version page, from a training run's
details (for a specific checkpoint) and from an inference session's page.

### Target: model version, checkpoint or inference session

| Target                | What is measured                                                   | Note                                                             |
| --------------------- | ------------------------------------------------------------------ | ---------------------------------------------------------------- |
| **Model version**     | The version's source checkpoint                                    | The only target that counts for the promotion gate               |
| Checkpoint            | A specific checkpoint of a training run                            | Not tied to a version, and does not count for the promotion gate |
| **Inference session** | Answers generated through the session's OpenAI-compatible endpoint | Only `llm-sft` suites are listed                                 |

When the project has a ready inference session, the dialog shows a **Model version** /
**Inference session** choice in the **Evaluated** field. With a session as the target you
can, for example, compare an NVFP4 and a BF16 serving of the same model on the same suite.
The session endpoint returns no logits, so this path does not measure loss or perplexity;
it measures exact match, ROUGE-L and, when it is on, the judge score. For sessions, see
[Inference sessions](/app/docs/cikarim).

The dialog preselects as **recommended** the gold set that matches the model's task type
(or, if there is none, the first suite that matches). When the suite and the model's task
type do not match, a warning appears: the result may not mean anything.

### Checks when you click

Instead of letting an evaluation enter the queue and fail minutes later with an unclear
error, the platform refuses these cases at the moment of the request:

| Code                              | When                                                                                   |
| --------------------------------- | -------------------------------------------------------------------------------------- |
| `evaluation_requires_real_runner` | The platform runs with the mock (demo) provider; an evaluation result is never made up |
| `version_without_checkpoint`      | No checkpoint is linked to the version                                                 |
| `checkpoint_deleted`              | The checkpoint record exists but the files were deleted (for example by disk cleanup)  |
| `split_not_found`                 | The split the suite measures is missing from the dataset or is empty                   |
| `bitsandbytes_unavailable`        | The suite explicitly asks for 4-bit or 8-bit, but the machine has no bitsandbytes      |
| `session_target_task`             | A session target was chosen with a suite other than `llm-sft`                          |
| `target_project_mismatch`         | The model version, checkpoint or session is not in the same project as the suite       |
| `run_config_not_supported`        | The request sent settings per run                                                      |

> **Note:** When outbound network access is off and the model's base weights are not in
> the cache, the job is also refused before it is queued. This rule is described in
> [Administration and security](/app/docs/yonetim).

### Quantization and bitsandbytes

In an `llm-sft` evaluation, quantization can be applied when the model is loaded:

- When the suite does not set `quantization` (or sets `auto`), the base is loaded in the
  precision the model is served in, that is bf16 (`none`). If the bf16 base does not fit
  on the machine's card (when the weights × 1.2 + 1 GB exceed the capacity left after the
  memory held by open sessions), `4bit-nf4` is used. On a machine without bitsandbytes
  (for example an Apple Silicon Mac), it is always `none`.
- The chosen precision, the reason and the quantization the model was trained with are
  written to the run. The report page shows this in the **Measurement precision** box. If
  the model was trained with QLoRA and measured on a bf16 base, the box says so.
- If the suite explicitly chooses `4bit-nf4` or `8bit` and the machine has no
  bitsandbytes, the job is refused with `bitsandbytes_unavailable`. Your explicit choice
  is never changed silently; otherwise you would have measured something else.

`4bit-nf4` reduces memory, but the model it measures is no longer the model you serve. Two
runs measured in different precisions are not compared: when the candidate and the current
version were measured in different precisions (or the current version's precision is not
recorded), the promotion gate does not decide and asks you to evaluate the current version
again on the same suite (you can override it by writing a justification). The **Previous
version** baseline is not used either, for the same reason. For the memory effect, see
[Hardware, memory and capacity](/app/docs/donanim).

> **Warning:** An adapter trained with QLoRA, that is on a 4-bit base, gives its best
> result when it is measured on a 4-bit base. But inference sessions (vLLM), merged
> safetensors and GGUF exports attach the adapter to a bf16 base. On the 8 GB reference
> card (RTX 4060, see [Test
> environments](https://github.com/Yaman-yagiz/akort/blob/main/docs/test-environments.md)),
> adapters trained with the same recipe on Qwen2.5 1.5B scored these ROUGE-L values on the
> gold set: the QLoRA adapter got 1.000 on a 4-bit base, 0.470 on a bf16 base and 0.408 in
> a vLLM session; a bf16 LoRA adapter got 1.000 in all three. That is why evaluation
> measures in bf16 by default, and why the training default is bf16 LoRA (QLoRA when
> memory is not enough).

> **Technical detail:** `4bit-nf4` is loaded with
> `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=bfloat16, bnb_4bit_use_double_quant=True)`,
> and `8bit` with `load_in_8bit=True`. The classification and ASR paths load the model
> without quantization. Evaluation jobs go to the GPU queue.

### What happens in the background

1. The worker downloads the dataset files into the job's workspace and starts the
   container. When the provider supports it, the container gets a temporary storage
   credential that is valid only for this evaluation's prefixes.
2. The container reads the requested split. If a checkpoint was requested but did not
   download, it stops; it does not fall back to the base model and measure a different
   model.
3. It produces predictions for the task type: probabilities for classification, greedy
   generation (no sampling) and the answer loss for `llm-sft`, transcripts for ASR.
4. When the judge is on, it scores the predictions and writes the judge's identity as
   `judge.json`.
5. The backend reads the prediction file, computes the metrics, the confidence intervals,
   the difference from the baseline, the latency and the error analysis, and stores them.

When an evaluation fails, the last lines of the container output are added to the error
message; the report page shows them in a red box.

### Cancelling

A queued or running evaluation has a **Cancel evaluation** button on its report page
(`evaluation:run`: **Contributor** and above). After you confirm:

- If it is queued, the run becomes **Cancelled** at once; the worker skips it when its
  turn comes.
- If it is running, the worker sees the request within two seconds and stops the
  container: first SIGTERM, then SIGKILL if it has not exited within
  `JOB_CONTAINER_STOP_GRACE_SECONDS` (120 s by default). The predictions produced up to
  that point are not scored and are deleted from storage; the run closes as **Cancelled**
  and produces no result. Meanwhile the button shows **Cancelling…**.

A cancelled run does not enter comparisons, the trend, the promotion gate or the version's
evaluation summary (they read only completed runs). When you want the same measurement,
start the evaluation again. A finished run cannot be cancelled (`evaluation_terminal`).
The request is written to the audit log as `evaluation.cancel`; the API equivalent is
`POST /api/v1/evaluation-runs/<id>/cancel`.

> **Tip:** A model stuck in a loop (an ASR or LLM model that keeps producing the same
> token) can stretch a measurement out for hours and hold the GPU queue. If the report
> page shows no progress, cancel and fix the model.

## Baselines

Every result is reported against a baseline. When no baseline was chosen, the warning
_"This result was not reported against a baseline."_ stays at the top of the report page.

The reason: a number cannot be read without knowing what it is compared with. For example,
if 95% of your test set is in the "normal" class, a model that says "normal" for every
example gets 95% accuracy and catches no attack at all. Its macro F1 is about 0.49 (the
majority class F1 is about 0.97 and the minority class F1 is 0). A baseline makes this
kind of free success visible.

| Baseline                                  | What is computed                                                                              | Task                       |
| ----------------------------------------- | --------------------------------------------------------------------------------------------- | -------------------------- |
| **Majority class** (`majority`)           | A prediction that gives every example the most frequent true label in the suite               | `text-classification` only |
| **Random** (`random`)                     | A uniform random choice among the suite's labels (fixed seed 42)                              | `text-classification` only |
| **Previous version** (`previous_version`) | The results of the latest completed evaluation of a different model version on the same suite | All                        |
| **None** (`none`)                         | No comparison is made                                                                         | All                        |

- For suites other than classification, the dialog shows **Majority class** and **Random**
  as disabled and makes **Previous version** the default.
- When no other version has a completed measurement on the same suite, the **Previous
  version** baseline is recorded as "not available" and a warning appears.
  Session-targeted and checkpoint-targeted measurements are not part of this search (they
  have no model version).
- When a baseline is available, the metric cards at the top of the report show the
  difference in a **Δ vs …** line. The difference is the candidate's value minus the
  baseline's value.

> **Tip:** Do not treat the baseline as a box to tick. When your model beats the random
> baseline only by a small margin, the problem usually lies in the data (label noise,
> leakage or the wrong split).

## Metrics and how to read them

The report page has up to eight metric cards at the top and tabs below them: **Results**,
**PR-AUC** (only when there is a curve), **Calibration** (only when it was computed),
**Error analysis**, **Trend**, **Example diff** and, when a judge was used, **Judge**. The
**All measured metrics** table lists every number the server measured, with its confidence
interval and **Interval method**.

> **Note:** A metric that cannot be computed is not shown as zero. For example, WER is
> undefined when the reference text is empty, and its card says **Undefined**. A zero
> would read as "perfect" or "worst".

### Classification (`text-classification`)

#### Accuracy

`accuracy = correct predictions / total examples`. It is intuitive, but misleading under
class imbalance (the 95% example above). When the share of the smallest class in the suite
is below 5%, the report warns: _"Class imbalance is high; accuracy can mislead. Look at
PR-AUC and the FPR figures."_

#### Precision, recall and F1 per class

The **Per class** table on the **Results** tab shows **Precision**, **Recall**, **F1** and
**Support** for each class:

```
precision = TP / (TP + FP)    "how many of the model's 'yes' answers are right?"
recall    = TP / (TP + FN)    "how many of the real 'yes' cases did it catch?"
F1        = 2 × P × R / (P + R)
```

Precision tracks the cost of a false alarm, recall the cost of a missed event. Which one
matters depends on your work: in attack detection a missed attack may cost more; in a spam
filter a wrongly blocked email may.

#### Macro, micro and weighted F1

| Average       | Formula                                            | When to look at it                                                                                                |
| ------------- | -------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| `f1_macro`    | The plain mean of the per-class F1 values          | When every class matters equally; makes the minority class visible. The default primary metric for classification |
| `f1_weighted` | `Σ F1_c × support_c / Σ support_c`                 | When you want to keep the weight of the large classes                                                             |
| `f1_micro`    | `2·TP / (2·TP + FP + FN)`, summed over all classes | The same number as accuracy when every prediction is in the label set                                             |

> **Technical detail:** Micro F1 equals accuracy only when every prediction is one of the
> known labels. A prediction outside the label set (for example an output that could not
> be parsed) counts only as "wrong" in accuracy; in micro F1 it is a miss of the true
> class but a false positive of no class. The platform computes micro F1 from TP, FP and
> FN (the same as scikit-learn's `labels=` definition).

#### Confusion matrix

The **Confusion matrix** shows the true class in rows and the predicted class in columns.
The diagonal holds the correct predictions. Click a cell to open its examples (**Examples
in this cell**) on the **Error analysis** tab; the answer to "which class does it confuse
A with most?" is there, with the example texts.

#### Positive class, ROC-AUC and PR-AUC

Probability-based metrics (ROC-AUC, PR-AUC, FPR at a fixed TPR, alarm volume, calibration)
need a two-class question: which class is "positive"? The platform chooses it in this
order and writes the reason in the **Positive class** box of the report:

1. The suite setting: `positive_label` (one against all) or `negative_labels`.
2. The meaning of the labels: names such as `benign`, `normal`, `clean`, `safe` and
   `healthy` (and Turkish names such as `temiz` and `zararsiz`) count as negative; names
   such as `attack`, `malicious`, `anomaly`, `fraud` and `spam` (and `saldiri`, `anomali`)
   count as positive.
3. For a two-class model, the model's last class.
4. The minority class in the suite.

In a multi-class suite, when there are classes that describe "the absence of the event"
(for example `benign` or `normal`), all the other classes together count as positive.
Otherwise these metrics are not computed, and the report asks you to give `positive_label`
or `negative_labels`. The positive score is the sum of the model's probabilities for the
positive class or classes.

- ROC-AUC: the area under the curve of `TPR = TP / P` against `FPR = FP / N` as the
  threshold moves. 0.5 is random and 1.0 is a perfect ranking. It can look optimistic when
  the negative class is very large (general ML knowledge).
- PR-AUC: a summary of the precision–recall curve; the platform computes it as _average
  precision_: `AP = Σ (R_n − R_(n−1)) × P_n`. A random model's PR-AUC equals the share of
  the positive class; on imbalanced data it says more than ROC-AUC.

The **PR-AUC** tab draws both curves. Curves are stored with at most 500 points; the
points are picked at even intervals, and the first and last points are kept.

> **Technical detail:** Equal scores are grouped into one threshold, so every (FPR, TPR)
> point on the curve can really be reached with the rule `score ≥ threshold`. Without the
> grouping, the same data given in a different order could change the AUC.

#### FPR at fixed TPR and alarm volume

This answers "if I want to catch 95% of the attacks, how many false alarms do I pay for?"
The **FPR at fixed TPR** table shows, for each target TPR (0.90, 0.95 and 0.99 by
default), the highest threshold that reaches the target, and the actual TPR and FPR at
that threshold. **Alarm volume (per 1000 samples)** is how many of 1000 examples would be
flagged positive at that threshold:
`alarm volume = (examples with score ≥ threshold / total) × 1000`. The threshold is not
rounded; a rounded threshold could make the reported point unreachable.

#### Calibration: Brier score, ECE and the reliability diagram

Calibration asks whether, of the examples where the model says "I am 80% sure", about 80%
really turn out right. When `compute_calibration` is on in the suite, or the project is in
the **Health** domain (and the positive class can be determined), the **Calibration** tab
appears:

- **Brier score**: `mean (p − y)²`. Lower is better; it penalizes both poor separation and
  poor calibration.
- **Expected calibration error** (ECE): the scores are split into 10 bins of equal width;
  `ECE = Σ (n_bin / N) × |mean prediction − observed rate|`.
- **Reliability diagram**: for each bin, the mean prediction (x) against the observed
  positive rate (y). Bins below the diagonal show overconfidence.
- **Recall-first threshold selection**: the thresholds that reach recall targets of 0.90,
  0.95 and 0.99.

#### Domain policies and subgroups

The project's domain (**Cybersecurity**, **Health** or **General** in the project
settings) changes what the report emphasizes:

- Cybersecurity: the accuracy card is hidden; the primary figures are PR-AUC and FPR at a
  fixed TPR.
- Health: calibration is always computed; the main emphasis is on recall.

When the suite sets `subgroup_field` (for example `sex` or `hospital`), the **Subgroup
performance** table on the **Results** tab shows **F1 macro** and **Support** separately
for each subgroup. Without this table you would not notice a subgroup doing very badly
while the overall average looks good.

### Generative models (`llm-sft`)

#### What is generated

For each example the model generates the last assistant answer; the prompt is the whole
conversation up to that answer. In a multi-turn `messages` row, earlier assistant answers
stay in the prompt. The reference is the last assistant answer. The container and the
session path use the same rule.

#### Evaluation loss and perplexity

**Evaluation loss** is the mean negative log-likelihood over the reference answer tokens
only, for each example; the prompt tokens are masked, and the result is averaged over
examples. This has the same scope as `eval/loss` in training (the default
`train_on_completions_only` mask), but they are measured on different splits, so do not
expect exactly the same number.

`perplexity = exp(eval_loss)`. The intuition: on average, how many options the model is
torn between at each token. Lower is better. The confidence interval of perplexity is
found by taking `exp` of the ends of the loss interval.

> **Note:** In results measured by an older runner, the loss was computed over the whole
> sequence, prompt included. In that case the cards are shown separately as **Evaluation
> loss (full sequence)** and **Perplexity (full sequence)**, and they cannot be compared
> with `eval/loss` from training.

#### Exact match

**Exact match** is the share of examples where the generated answer is exactly the same as
the reference after leading and trailing whitespace is removed. It means something for
short, closed answers (a label, a number, code); for free text it is almost always close
to zero.

#### ROUGE-L

**ROUGE-L** is the F1 computed over the longest common subsequence (LCS) between the
reference and the answer. The platform splits the text on whitespace:

```
P = LCS / words in the answer    R = LCS / words in the reference    ROUGE-L = 2PR / (P + R)
```

It is scored per example and the mean is reported. It measures word overlap; it does not
measure meaning or instruction following. In an agglutinative language such as Turkish,
"raporu" and "rapor" count as different words, so ROUGE-L punishes answers that are
correct but use a different word form.

#### Raw and normalized scores

Raw **Exact match** and **ROUGE-L** are sensitive to case and punctuation: "Ankara." and
"ankara" do not match. **ROUGE-L (normalized)** and **Exact match (normalized)** do the
same computation on normalized text: NFKC, every I, İ and ı becomes "i", lower case,
punctuation turns into spaces and runs of spaces become one. The RAG answer metrics use
the same rule. Like raw and normalized WER in ASR, the two are reported separately. In the
interface the primary metric of an `llm-sft` suite is `eval_loss`; through the API you can
choose normalized ROUGE-L with `metric_config.primary_metric: "rouge_l_normalized"`. ROUGE
in the literature also normalizes the text, so use the normalized score when you compare
with other work. An example of the size of the gap: on 222 examples of a Turkish Dolly
dataset, raw ROUGE-L was 0.270 and normalized ROUGE-L about 0.32.

> **Note:** The platform has no BLEU, chrF, METEOR or BERTScore. To go beyond word overlap
> for generative tasks, use [the LLM judge](/app/docs/degerlendirme#llm-as-a-judge).

### Speech recognition (`asr`)

On an NVIDIA install, the model runs on the GPU. Generation is forced with each row's
`language` field and the `transcribe` task, the same as the `<|language|><|transcribe|>`
prefix used in training; Whisper does not guess the language itself.

#### WER and CER

```
WER = Σ word edit distance / Σ words in the reference
CER = Σ character edit distance / Σ characters in the reference
```

The edit distance is the number of insertions, deletions and substitutions. WER is not a
proportion; it can go above 1 (when the model makes up many words). It is computed at the
corpus level: long utterances carry more weight.

The platform reports two forms separately:

- **WER (raw)** and **CER (raw)**: the text as it is.
- **WER (normalized)** and **CER (normalized)**: after Unicode NFKC, lower case,
  punctuation removal and collapsing extra spaces. When `turkish_normalization` is on (the
  default), the Turkish I/ı and İ/i correction is applied and standalone digits are
  written as Turkish words (`3` → `uc`). Turn this setting off for a dataset that is not
  Turkish; otherwise every "I" in English text is broken.

Normalized WER is the default primary metric for ASR. A large gap between raw and
normalized shows that most errors come from formatting (case, punctuation).

#### Real-time factor (RTF)

`RTF = total processing time / total audio duration`. Below 1 means the model transcribes
faster than real time.

### Latency

For every task type, the processing time per example is measured and added to the report:
`mean_ms`, `p50_ms`, `p95_ms`, `p99_ms`, `max_ms` and `examples_per_second`. The mean
hides a few slow examples; p95 shows them. In classification, the time is measured over
batched inference and shared equally among the examples in the batch. The comparison table
at the promotion gate also shows the latency difference, so you cannot promote without
seeing whether you gained quality at the cost of speed.

### Error analysis

The **Most wrong examples** table on the **Error analysis** tab:

- in classification, sorts the wrong predictions by the probability the model gave to the
  class it predicted: the most confident mistakes come first. These often hint at a
  labeling error or a shortcut the model learned;
- in `llm-sft`, lists the examples with the highest loss.

The list shows at most `error_analysis_top_n` examples (50 by default); each cell of the
confusion matrix keeps at most 20 examples.

## Uncertainty

An `accuracy 0.882353` measured on 51 examples carries an uncertainty of about ±0.09, even
when it is written with six decimals. That is why the platform never shows a metric on its
own: every number comes with a 95% confidence interval (CI) and the method used to compute
it.

### The evidence line

Under every metric card of the report there is a one-line record. For example:

```
n=51 samples · 95% CI [0.766, 0.945] · measured
```

Hovering over the line opens a tooltip with the denominator, the interval method, the
suite version and the split hash:

| Field                     | Meaning                                                                                                                     |
| ------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| `n` and unit              | How many units it was measured on: samples, utterances, queries or scored samples                                           |
| Denominator               | The metric's own denominator. For WER, `n` is the number of utterances and the denominator is the number of reference words |
| CI and method             | Wilson (proportions) or bootstrap (everything else)                                                                         |
| Suite version, split hash | Which suite definition and which split the result was measured with                                                         |
| Source                    | `measured` or `derived` (for example perplexity is derived from the loss)                                                   |

When a field is missing, a yellow **Incomplete evidence** badge appears instead of the
line. The context bar at the top of the report shows the suite version, the split hash,
and which split and how many of its rows were measured.

### Wilson interval for proportions

Accuracy (and micro F1, when the predictions are in the label set) is a proportion; the
platform uses the Wilson score interval for it:

```
p = successes / n,  z = 1.96 (95%)
center     = (p + z²/(2n)) / (1 + z²/n)
half-width = z × √( p(1−p)/n + z²/(4n²) ) / (1 + z²/n)
```

The simple `p ± z·√(p(1−p)/n)` (Wald) interval spills outside [0, 1] for small samples,
and its width becomes zero when p = 0 or 1; the Wilson interval stays meaningful in both
cases. Example: for 45 correct out of 51, the Wilson interval is [0.766, 0.945].

### Bootstrap interval for other metrics

For metrics that are not proportions, such as F1, ROC-AUC, PR-AUC, WER, ROUGE-L, the loss
and the judge score, a percentile bootstrap is used:

1. `n` rows are drawn with replacement from the `n` prediction rows.
2. The metric is computed again on this new sample.
3. This is repeated 1000 times (fixed seed 42).
4. The 2.5th and 97.5th percentiles of the values are the ends of the interval.

Because the seed is fixed, the same predictions always give the same interval. Related
metrics in the same report (for example macro and weighted F1, or the four WER and CER
forms of ASR) are computed on the same resamples, so they can be read together. When a
metric is undefined in more than half of the resamples (for example ROC on a single-class
resample), no interval is produced.

> **Technical detail:** For metrics that are a mean of per-example scores (exact match,
> ROUGE-L, the loss, the Brier score), resampling is done on the scores directly; the
> result is mathematically the same, but the LCS computation of ROUGE-L is not repeated
> 1000 times. Ratio-of-sums metrics such as WER are recomputed from scratch in each
> iteration.

### Intervals that collapse to a point

For a perfect result (for example F1 = 1.0), every resample also gives 1.0, and the
interval comes out as [1, 1]. That does not mean "zero uncertainty". In this case the
platform:

- puts in the Wilson boundary interval computed from `n` when the value is at the edge of
  the [0, 1] scale, and writes _Wilson (value at the edge of the scale)_ in the method
  column;
- leaves other collapses unchanged but flags them at the top of the report with the
  warning _"Some confidence intervals could not be computed properly"_.

### Too few samples and the smallest detectable difference

The uncertainty block carries two more pieces of information:

- Underpowered (`underpowered`): flagged when `n < 200`. It is a warning, not an error.
- Smallest detectable difference: the smallest difference that can be told apart from
  noise with this number of examples. For proportions it comes from a standard power
  calculation (95% confidence, 80% power, reference rate 0.85):

```
MDD = (1.96 + 0.8416) × √( 2 × 0.85 × 0.15 / n )
```

With this formula, MDD is about 0.20 for `n = 51`, about 0.10 for `n = 200` and about
0.045 for `n = 1000`. So on a 200-example gold set, a 3-point accuracy difference between
two models cannot be proven with this data.

### Deciding whether a difference is real

When the platform compares two results, it asks these questions in order
(`services/comparison.py`, `services/paired.py`):

1. Are they comparable? If the two results were not measured with the same suite version
   and the same split hash, the verdict is _not comparable_ and no winner is named.
2. Is the per-example difference told apart from zero? Both models answered the same
   examples, so the platform matches the two prediction files by example id, resamples the
   examples together (a paired bootstrap: 1000 draws, fixed seed) and computes the 95%
   interval of the difference. If that interval excludes zero, the verdict is _better_ or
   _worse_; otherwise it is _indistinguishable_. The comparison shows the interval under
   the verdict, for example `Δ +0.05 [+0.02 – +0.08]`.
3. Otherwise, do the intervals overlap? The paired test covers accuracy, F1 (macro, micro,
   weighted), exact match (raw and normalized), the judge score, eval loss and perplexity.
   For the other metrics (ROUGE-L, WER, ROC-AUC, nDCG and so on) and when the examples
   cannot be matched, the older rule decides: the verdict is _better_ or _worse_ only when
   the two intervals do not overlap, and _no interval_ when there are none. The verdict's
   tooltip says why the paired test was not possible.

Why paired: an example that is hard for one model is usually hard for the other. Two
separate intervals each carry that shared difficulty; the per-example difference cancels
it. In a simulation with 500 shared examples, a true gap of about 4.5 points and the two
models' correctness correlated at about 0.4, the overlap rule found the gap in 3.5% of 400
trials and the paired interval in 56%. With no true gap, the paired interval named a winner
in 3.3% of the trials, within the 5% its 95% level allows.

The examples are matched only when both prediction files hold exactly the same example ids
and the metric has a value for every example on both sides. A judge score with unreadable
answers on one side, or a run evaluated on only part of the suite, falls back to the overlap
rule. ROUGE-L also falls back: its per-example score is too slow to recompute while the page
loads.

Neither rule proves that there is no difference when it says _indistinguishable_; it only
says this data cannot tell them apart. To see which examples changed, use the [Example diff
tab](/app/docs/degerlendirme#the-example-diff-tab).

> **Tip:** When "indistinguishable" comes up often, building a larger gold set is usually
> worth more than trying more models.

## LLM as a judge

A generative model's answer can be correct but worded differently from the reference.
Exact match counts it as zero, and ROUGE-L partly punishes it. With **LLM-as-a-judge**, a
second language model (the judge) scores each answer against criteria you define. The
score sits next to the word metrics; it does not replace them.

The judge is a model too, with its own biases and errors. That it produces a number does
not mean the number measures anything. That is why the platform also measures the judge
itself and shows the result on the **Judge** tab, above the numbers.

### Configuration

The judge can only be turned on for `llm-sft` suites (classification already has right and
wrong; adding a rubric would only add noise). In the **Create suite** dialog, with the
task type set to `llm-sft`, the **LLM-as-a-judge** switch opens: you choose the judge
model from the text-generating models in the catalog, write 1–6 criteria (a key and a
description) for the rubric, and give the lower and upper ends of the scale. A missing
setting or one the server would refuse (no model, half a criterion, a repeated key, an
invalid scale) is pointed out in the dialog and blocks creation. The API equivalent is
`metric_config.judge`:

```json
{
  "project_id": "<project>",
  "name": "support-answers-with-judge",
  "task_type": "llm-sft",
  "dataset_version_id": "<dataset version>",
  "metric_config": {
    "primary_metric": "eval_loss",
    "split": "test",
    "judge": {
      "enabled": true,
      "base_model_id": "<id of the judge model in the catalog>",
      "rubric": [
        { "key": "correctness", "description": "Is the answer technically correct?" },
        { "key": "clarity", "description": "Is the answer short and clear?" }
      ],
      "scale": [1, 5]
    }
  }
}
```

| Field                          | Default  | Range                                          | What it does                                                      |
| ------------------------------ | -------- | ---------------------------------------------- | ----------------------------------------------------------------- |
| `base_model_id` or `model_ref` | Required | A catalog id or a Hub id                       | The judge model. If neither is given: `judge_model_required`      |
| `rubric`                       | Required | 1–6 criteria, each a `key` and a `description` | Each criterion is scored with a separate call                     |
| `scale`                        | `[1, 5]` | Integers, 1 ≤ low < high ≤ 10                  | 0 cannot be used; it would be confused with "could not be scored" |
| `reference_probe`              | 20       | ≥ 0                                            | Number of examples in the reference probe                         |
| `position_probe`               | 20       | ≥ 0                                            | Number of pairs in the position swap                              |
| `max_new_tokens`               | 8        | —                                              | Generation budget of a scoring call                               |
| `pairwise_max_new_tokens`      | 24       | —                                              | Generation budget of a position swap call                         |

The configuration is checked when the suite is created: a faulty rubric is refused when
you click, not after the model has loaded. When the suite is selected, the evaluation
dialog shows a **Judge** badge, the reference of the judge model and the note
_"LLM-as-judge is configured on the set."_

### Running the judge in an inference session

By default the judge is loaded with transformers in bf16 inside the evaluation container:
it is loaded again for every evaluation, and the calls are made one at a time. If you open
the judge model once as an inference session, the evaluation can use it:

1. On the [Inference](/app/inference) page, open a session with the suite's judge model
   (the same base model) and wait for it to be ready.
2. In the **Start evaluation** dialog, the session is preselected in **Where the judge
   runs**. To load the judge in the container instead, choose **Load in the evaluation
   container (transformers, bf16)**.
3. Scoring, the reference probe and the position swap go to the session's endpoint in
   parallel (8 requests at a time; `EVALUATION_JUDGE_SESSION_CONCURRENCY`). The
   temperature is 0 and thinking mode is off; the prompt is the same as for the local
   judge.

| Rule                                                                                     | Why                                                                                                  |
| ---------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| The session must be ready, must generate text and must serve the suite's judge model     | If another model scores, the suite's judge has not been measured (`judge_session_model_mismatch`)    |
| The session being measured cannot be its own judge                                       | The model would score its own answers (`judge_session_is_target`)                                    |
| A judge cataloged for inference only (for example Qwen3.6 35B-A3B NVFP4) needs a session | transformers cannot load this format in bf16 (`judge_session_required`)                              |
| The session must stay open until the evaluation ends                                     | If it closes, the judge does not count the calls as "unreadable"; the evaluation stops with an error |

The fingerprint of a judge running in a session includes the engine: the same model with
the same rubric counts as two different judges in the container and in a session, and
their scores are kept apart in the comparison chart. The **Runs in** row of the **Judge
identity** panel shows the session and the engine. vLLM may not compute the same prompt
bit for bit the same way inside a batch; at temperature 0 the score is usually the same,
but not as strictly as with the container judge.

### How the judge scores

For each example and each criterion, the judge gets a prompt with this structure: the
criterion and its description, the question, the expected answer (the reference), the
answer to evaluate, and the instruction "write a single integer between low and high". The
question, the reference and the answer are each limited to their last 1500 characters.

- Determinism: generation uses no sampling, and the temperature cannot be set. The same
  answer gets the same score every time; otherwise two people looking at the same report
  could see two different results.
- Thinking mode is off: models with a thinking mode, such as Qwen3, answer as a judge
  without thinking. If it stayed on, the judge would first write `<think>`, and the
  8-token score budget would run out before it reached a number.
- Parsing: the first integer in the answer is read; if it is outside the scale or there is
  no number, the call counts as unreadable.
- Averaging: an example's score is the mean of its readable criteria. Unreadable answers
  do not enter the mean as zero: zero means "very bad", while what we actually know is
  "the judge said nothing". That is why `n` in the evidence line of the judge score is the
  number of **scored samples**, not the total number of examples.
- Fingerprint: the judge carries a fingerprint of the judge model, the rubric, the scale
  and the prompt template (the **Judge identity** panel). If any of these changes, the
  scores cannot be compared with earlier ones.

> **Technical detail:** The judge is loaded in the evaluation container with
> `transformers` in bfloat16 and needs a GPU (in session-targeted evaluations, the GPU is
> reserved for the judge alone). The container writes the scores, but the backend
> recomputes the summary numbers from the prediction file; rates written by the container
> do not go into the report directly.

### Judge validity: a three-valued verdict

A verdict sits at the very top of the **Judge** tab:

| Verdict                      | Meaning                                       |
| ---------------------------- | --------------------------------------------- |
| **Judge is valid**           | Every check was measured and passed           |
| **Judge not fully verified** | No check failed, but some were never measured |
| **Judge is not trustworthy** | At least one check failed                     |

"Not measured" and "passed" are not the same thing, and the middle value is never rounded
up. The **Validity checks** list below it shows the five checks (**Passed**, **Failed** or
**Not measured**) with their reasons:

| Check                        | Fails when                                                                                                                               |
| ---------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| **Discrimination**           | Every example got the same score, or a criterion stayed constant across all examples (flagged **no discrimination**)                     |
| **Readability**              | The share of unreadable calls is 20% or more                                                                                             |
| **Reference discrimination** | The mean score of the reference answer is not higher than the model's mean by at least `0.05 × (high − low)` (0.2 points on a 1–5 scale) |
| **Position bias**            | See below                                                                                                                                |
| **Human agreement**          | Cohen's kappa is below the floor                                                                                                         |

The same tab shows the numeric figures: **Mean score** (with a 95% confidence interval),
**Scored examples**, **Unscored**, **Standard deviation**, **Distinct scores**,
**Unreadable rate** and **Mean per criterion**.

> **Warning:** A small judge model often fails these checks: a large share of its answers
> cannot be read, or it gives every example the same score. Do not decide on its average
> while the verdict is **Judge is not trustworthy**; choose a more capable judge model or
> simplify the rubric.

### Reference probe

For the first `reference_probe` examples (20 by default), the judge is given the reference
answer itself instead of the answer to evaluate. A good judge should score the reference
answer higher than the model's answer. When it does not, there are two explanations: the
judge does not discriminate, or the model really is at the level of the reference. Either
way, these scores cannot tell the model apart from the reference; look at a few examples
by hand. The **Reference probe** value on the tab is this mean.

### Position swap

A judge can be perfect on test–retest (the same score every time) and still look
systematically at the position of an answer. The position swap measures this:

1. For at most `position_probe` examples (20 by default), the model's answer and the
   reference answer are put side by side and the judge is asked "which one is better?
   write only 1 or 2" (there is deliberately no tie option).
2. The same pair is asked again in reverse order.
3. Pairs where the two answers are identical are skipped; there, any preference can only
   come from position.
4. The swap is run with the first criterion of the rubric only; bias is a property of the
   judge, not of the criterion.

```
first-slot rate = decisions that chose the answer in the first slot / (2 × number of pairs)
conflict rate   = pairs where it chose different content in the two orders / number of pairs
```

| Figure                 | Neutral value | Threshold                                                                                          |
| ---------------------- | ------------- | -------------------------------------------------------------------------------------------------- |
| **First-slot rate**    | 0.50          | `                                                                                                  | rate − 0.50 | > 0.10` → biased |
| **Conflict rate**      | 0.00          | `> 0.20` → inconsistent                                                                            |
| **Reference win rate** | —             | Among pairs with the same decision in both orders, the share where the reference answer was chosen |

With fewer than 20 readable pairs, or when 20% or more of the pairs could not be read, the
check counts as **Not measured**, not **Passed**. When bias shows up, it counts as
**Failed** even with few pairs: saying "passed" needs enough evidence, saying "failed"
does not. When no pair produced a readable preference, the tab says _"The judge did not
state a readable preference for any pair."_, and the evaluation's API response
(`results_json.judge.position.samples`) holds up to three examples of the judge's raw
answers. This lets you see whether the judge stayed silent or wrote something else.

### Agreement with a human reference

A judge can be consistent, unbiased and readable and still be consistently wrong. Only an
outside yardstick can show this: the score a person gives to the same examples.

1. On the **Judge** tab of a completed evaluation that used a judge, if agreement has not
   been measured yet, the **Create a human reference set (50 samples)** button builds the
   reference set and opens the labeling project (API:
   `POST /api/v1/labeling/judge-reference`, with `eval_run_id`, 50 examples by default and
   a fixed seed of 42). Only examples the judge scored are chosen.
2. The set opens as a labeling project. The labeler sees the criterion, the question, the
   expected answer and the model's answer, and picks a score on the same scale as the
   judge (keys 1–9 on the keyboard, 0 for 10); the labeler does not see the judge's score.
   If they did, their score would anchor on it, and the measurement would capture
   influence rather than agreement. Tasks the labeler cannot decide are marked with **Mark
   uncertain** and are left out of the agreement. For labeling, see [Datasets and
   labeling](/app/docs/veri).
3. When labeling is done, the **Compute judge agreement** button at the top of the project
   (API: `POST /api/v1/labeling/projects/<project>/judge-agreement`) computes the
   agreement, updates the verdict of the source evaluation and takes you back to it.

The **Agreement with human reference** panel shows three numbers:

| Number            | Meaning                                                                                                                                                                                      |
| ----------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Cohen kappa**   | Agreement corrected for chance: `κ = (observed − expected by chance) / (1 − expected by chance)`. 0 is "no better than chance", 1 is full agreement, a negative value is "worse than chance" |
| **Raw agreement** | The share of examples that got the same score; includes the agreement expected by chance                                                                                                     |
| **Inflation**     | Raw agreement minus kappa: how much of the raw rate comes from chance                                                                                                                        |

The scale is ordinal, so kappa is computed with linear weights: saying 5 instead of 4 is
not the same disagreement as saying 5 instead of 1. The judge's score is a mean over
criteria and can have decimals; it is rounded to the nearest integer before the
comparison. The floor is 0.60. A kappa computed from fewer than 20 examples counts as
**Not measured** even when it is above the floor, because at that size kappa itself is
noise.

> **Technical detail:** The human reference set shows the labeler the first criterion of
> the rubric, while kappa is compared with the judge's example score, that is the mean of
> all readable criteria. In a single-criterion rubric the two are the same. If you want to
> measure agreement for a multi-criterion rubric, choose the first criterion so that it
> stands for overall quality, or build a separate single-criterion suite for the agreement
> measurement.

> **Tip:** The literature suggests higher floors, such as 0.85, for critical domains. Keep
> the other direction in mind too: if two human labelers cannot reach about 0.70 with each
> other, the problem is the rubric, not the judge.

### Judge biases: measured and not measured

The main judge biases known in the literature, and what the platform does about them:

| Bias                   | What it means                                                             | In the platform                                                          |
| ---------------------- | ------------------------------------------------------------------------- | ------------------------------------------------------------------------ |
| Position bias          | Preferring the answer in the first (or second) slot regardless of content | **Measured** (position swap)                                             |
| Lack of discrimination | Giving every answer a similar score                                       | **Measured** (distinct scores, per-criterion constancy, reference probe) |
| Length bias            | Finding a long, detailed-looking answer better                            | Not measured                                                             |
| Self-preference        | The judge favoring text produced by its own model family                  | Not measured                                                             |

Practical steps for the two biases that are not measured (general advice): compare the
length of your reference answers with the length of the model's answers, and check whether
high-scoring examples are systematically longer; choose a judge model from a different
family than the model you evaluate; measure agreement with a human reference set, because
human agreement catches both biases indirectly.

### Why a local judge

In the platform, the judge is always a model chosen from the catalog or by Hugging Face id
and loaded locally in the evaluation container (or served by one of your own inference
sessions); there is no path that calls an external API as the judge. The reasons:

- Your data does not leave your machine: the judge sees each example's question, reference
  and the model's answer, and evaluation data is often as sensitive as training data.
- The judge's identity stays fixed: the fingerprint means something as long as the model
  id does not change. The model behind a remote API can change silently under the same
  name; the fingerprint cannot see that, and the trend chart would compare apples with
  oranges.
- Reproducibility: local generation without sampling gives the same score for the same
  input.

The cost: a local judge uses GPU memory, and small models are weak judges. The validity
checks make this visible instead of hiding it.

## Comparing and promoting

### The Trend tab

A single result is not a curve. The **Trend** tab plots the suite's latest 50 completed
evaluations from oldest to newest, on the primary metric (if there are more, the oldest
ones are left out); the x axis is the version, not the date. When a version was measured
more than once, the labels are told apart as `v1`, `v1 (2)`.

- The shaded band under the line is the confidence interval.
- The Δ column in the table shows each point's difference from the previous one. When the
  difference is smaller than the suite's smallest detectable difference, the row is marked
  _"This movement is below measurement uncertainty: noise."_
- Evaluations that derive from mock (demo) versions are left out of the curve, and the
  number left out is written.
- At least two completed evaluations are needed.

### The Example diff tab

A drop in the overall score does not tell you what broke. The average can even stay the
same while half of the examples get better and half get worse. On the **Example diff**
tab, choose another completed evaluation run on the same suite from the **Evaluation to
compare against** list; every example is matched one to one.

| Figure                       | What it tells you                                                                                                                                     |
| ---------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Moved** (`churn`)          | Regressed plus improved. If it is above zero, the model has changed, even when the average stayed the same                                            |
| **Regressed** / **Improved** | How many examples moved in which direction                                                                                                            |
| **Matched examples**         | How many examples could be compared; when some could not be matched, the card shows **Unmatched** with their number instead of dropping them silently |

The screen shows these four cards. The number of unchanged examples (for continuous
metrics, those whose difference is below 0.01) and, for classification, the counts of
examples right in both or wrong in both are only in the API response:
`GET /api/v1/evaluation-runs/<evaluation>/diff?against=<base>` → `counts.unchanged`,
`counts.both_correct`, `counts.both_wrong`.

The example score depends on the task type: right or wrong for classification, the
example's normalized WER for ASR, the example's loss for `llm-sft`. The 0.01 threshold is
a display threshold, not a statistical test. Below, the examples that regressed most and
improved most (at most 50) are listed with the **Base prediction** and the **New
prediction** side by side.

- Examples are matched by their `id` field; without ids they are matched by order, and the
  screen shows this assumption as a warning.
- Two evaluations on different suites cannot be compared (`suite_mismatch`); an evaluation
  cannot be compared with itself (`same_evaluation`).

> **Note:** In `llm-sft` the example score is the loss, so in session-targeted
> evaluations, where the loss is not measured, this tab finds no examples to compare.

### The run comparison page

The [Compare runs](/app/runs/compare) page puts 2–5 training runs side by side. Among the
completed evaluations of each run, it picks the newest suite version they all share; when
there is no shared version, the numbers are still shown but the verdict is _not
comparable_. For each metric, it gives [the three-step verdict described
above](/app/docs/degerlendirme#deciding-whether-a-difference-is-real) against the baseline
run. Metrics measured during training carry no confidence interval, so no verdict is given
on them.

### Promotion gate

The promotion gate on the model version page compares the gold set results of the
candidate and of the currently promoted version on the primary metric. If the candidate
was never evaluated on the gold set, promotion is blocked. If the candidate is better,
promotion is allowed; when the 95% interval of the paired, per-example difference holds
zero (or, without a paired result, when the difference is below the smallest detectable
difference or the confidence intervals overlap), a warning that "the difference is smaller
than the measurement uncertainty" is added to the justification. If the candidate is not better
(worse, exactly equal, or different only at the noise level), promotion is blocked and can
only go ahead with a written justification. Details are in [Models and
publishing](/app/docs/modeller).

## Common traps

- Overfitting the test set. If you keep choosing hyperparameters, fixing prompts or
  picking checkpoints by looking at the same gold set, that suite is no longer an
  independent yardstick, and its number comes out optimistic. Make your choices on the
  validation split and use the gold set only at decision time. If you have used a gold set
  for a long time, check it now and then against a new test split nobody has looked at.
- Leakage. When test examples are in the training data (as they are, or very similar),
  memorization and generalization cannot be told apart. During dataset validation the
  platform scans for near duplicates between the training and evaluation splits and, when
  it finds some, gives a `split_leakage` warning ([Datasets and
  labeling](/app/docs/veri)). Take the warning seriously. Subtler leakage (examples from
  the same customer, the same incident or the same time window landing on both sides) is
  not caught by text similarity; split by group or by time.
- Confidence intervals on small suites. On a 50-example suite, the 95% Wilson interval of
  accuracy is about ±9 to ±13 points wide, depending on the value, and the smallest
  detectable difference is about 0.20. On such a suite you cannot say "v3 is 4 points
  better than v2". Take the `underpowered` warning seriously.
- Measuring the wrong split. A suite measures the `test` split by default. If your dataset
  has no test split, the evaluation is refused with `split_not_found`; it never falls back
  to the training data. Set up the splits correctly when you create the dataset.
- Comparing under different conditions. Measuring two versions with different
  quantization, different `max_samples` or on different suites and putting the numbers
  side by side compares two different things. The suite version and the split hash catch
  the last two; you have to keep track of quantization differences yourself.
- Trusting the judge score blindly. The average of a judge with a high unreadable rate, no
  discrimination or a position bias measures nothing. Do not look at the number before you
  look at the verdict.
- A result without a baseline. Is "92% accuracy" good? If the majority class is 90%, the
  model has learned almost nothing.

## Checklist

- Is the gold set based on a test split that was never used in training, represents the
  real distribution and is large enough?
- Is the suite's task type the same as the model's task type?
- Was a baseline chosen, and does the candidate beat it by a meaningful margin?
- With class imbalance, did you look at macro F1, PR-AUC and FPR at a fixed TPR instead of
  accuracy?
- Did you read the confidence intervals and the `underpowered` warning? Is the difference
  larger than the smallest detectable difference?
- Were the results you compare measured with the same suite version, the same split hash
  and the same quantization?
- Did you look at the regressed examples one by one on the **Example diff** tab?
- If a judge was used, is the verdict **Judge is valid**? If not, which check was not
  measured or failed?
- Is the latency difference acceptable?
