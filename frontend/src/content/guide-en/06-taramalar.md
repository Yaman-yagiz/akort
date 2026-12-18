# Hyperparameter sweeps

A sweep runs the same template several times with different settings and puts the results
side by side in one table. This chapter explains the idea behind hyperparameter search,
the grid and random strategies, the limits, how to read the results and the traps in
choosing the best trial. Sweep recipes you can reuse are at the end.

## Hyperparameters and why to sweep them

A model's parameters (its weights) are learned from the data during training.
Hyperparameters are the settings you choose that steer the training itself: learning rate,
number of epochs, LoRA rank, class weighting, number of trees. Their right values depend
on the data, the model and the task, and you usually cannot know them in advance.

A sweep settles this by trying: you pick a few candidate values, train once with each
combination, measure each run on a split that was not used for training (validation) and
choose the best. In general ML practice the learning rate has the largest effect, followed
by capacity (LoRA rank, the number of leaves in a tree) and regularization (weight decay,
dropout, label smoothing).

> **Note:** What each setting does is explained in [Training
> parameters](/app/docs/egitim-parametreleri) and [Training
> templates](/app/docs/sablonlar). This chapter covers only how to sweep them.

## How a sweep works

There is no separate sweep runner: every trial is an ordinary training job. The sweep
creates a normal training job for each combination in the search space. Each trial
therefore passes through preflight, the memory check, the disk threshold, the queue and
the checkpoint retention policy exactly like a run you start yourself, and behaves no
differently.

What follows from this:

- Trials run as slots in the GPU queue allow; a sweep has no parallelism setting of its
  own. With the NVIDIA and Mac install profiles the GPU worker has one slot by default
  (`GPU_WORKER_MAX_JOBS=1`): trials run one after another, and an 8-trial sweep takes at
  least as long as 8 training runs back to back. With the DGX Spark profile there are up
  to 6 slots (`GPU_WORKER_MAX_JOBS=6`), and the memory ledger accepts each trial whose
  estimated memory fits the budget. Trials that fit run side by side; the rest start when
  memory frees up. Other jobs in the queue share the same slots and budget.
- Trials also appear on the **Training** page, named `<sweep name> #1`, `#2` and so on,
  and tagged `sweep`.
- Every trial that finishes successfully creates a draft model version under **Name of the
  model to produce** (or under the sweep name when that field is empty). The winner's
  version is ready as soon as the sweep ends.
- The value the sweep ranks by is the last value the trial reported for that metric. This
  is the validation measurement at the end of training. If early stopping restored the
  best checkpoint, it is the measurement of the restored model.

Start a new sweep from the **Sweeps** page in the left menu, with the **Start sweep**
button that opens the form ([Sweeps](/app/sweeps), [New sweep](/app/sweeps/new)). Starting
a sweep needs the `training:run` permission (Contributor and above); deleting one needs
`training:delete` (Maintainer, Owner). A Viewer can only see the results.

## Grid or random

The **Strategy** field has two options.

**Grid (every combination)** (`grid`) tries every value of every field with every value of
the other fields (the full cartesian product). 3 learning rates × 2 class weightings = 6
trials. The search space decides the number of trials.

**Random (seeded)** (`random`) builds the same full cartesian product, shuffles it with
the **Seed** and takes the first **Max trials**. The same combination is never picked
twice. The same seed and the same search space always give the same trials.

> **Technical detail:** The platform's random strategy samples without repetition from the
> discrete values you define; it does not draw numbers from a continuous range. The
> advantage of random search in the literature (Bergstra and Bengio, 2012) is that it
> tries more distinct values of the few parameters that matter. To get that advantage
> here, give more values to the field you believe matters (at most 10 per field) and cap
> the total number of trials with **Max trials**.

Which one to use (general practice):

- Grid, when there are few fields (1–2) and you want to see every combination. The result
  table is a complete grid, so it is easy to read which field had an effect.
- Random, when the cartesian product exceeds the limit or you want to explore 3 or more
  fields together.

### Why there is no Bayesian search

Bayesian methods such as Optuna (TPE) build a surrogate model from earlier trials and
choose the next trial with it; they usually reach a good result in fewer trials. The
platform leaves this out on purpose. A surrogate model makes a guess, and adding one would
mean separately measuring how far that guess can be trusted. A separate search loop would
also have to apply the platform's gates (preflight, memory, queue) through a second path.
Grid and random search can explain what they found and how.

## Defining the search space

In the **Search space** panel of the form, each row is one field. **Add field** opens a
new row; the suggestions start with the learning rate (`learning_rate`, `lora_r`,
`lora_alpha`, `lora_dropout`, `per_device_batch_size`, `num_epochs` and so on).

Ways to give values:

| Field type         | How to enter it                                                           | Example                                  |
| ------------------ | ------------------------------------------------------------------------- | ---------------------------------------- |
| Numeric, **List**  | Values separated by commas or spaces                                      | `2e-5, 5e-5, 1e-4`                       |
| Numeric, **Range** | **Min**, **Max**, **Count** (2–10, default 3); optionally **Logarithmic** | Min 1e-5, Max 1e-3, Count 3, Logarithmic |
| Choice or on/off   | Tick the options one by one                                               | `none` and `balanced`                    |

How range values are generated:

- Linear: `value_i = min + i × (max − min) / (count − 1)`.
- Logarithmic: `value_i = min × (max / min)^(i / (count − 1))`, rounded to 6 significant
  digits. Three values from 1e-5 to 1e-3 give `1e-5, 1e-4, 1e-3`; a linear split would put
  5.05e-4 in the middle and never try anything near 1e-4. Use a logarithmic range for
  learning rates. In a logarithmic range **Min** must be greater than zero.
- When both bounds are integers, the generated values are rounded to integers and
  duplicates are dropped.

> **Warning:** This rule looks at how the bounds are written, not at the type of the
> field. If you give a decimal field (for example `weight_decay` or `color_jitter`)
> a **Range** with two integer bounds (0 to 1, count 3), the values are rounded and only 0
> and 1 are tried instead of 0, 0.5 and 1. Use a **List** for such a range (`0, 0.5, 1`).
> The number of trials in the **Trial plan** gives this away.

The JSON that goes to the server is shown under the panel, in **Search space sent to the
server (JSON)**. If you work with the API, you use the same form:

```json
{
  "learning_rate": { "min": 1e-5, "max": 1e-3, "count": 3, "scale": "log" },
  "class_weighting": ["none", "balanced"]
}
```

Fields that cannot be swept:

- Text fields (for example the language code in ASR) and list or object fields
  (`retention`, `sample_prompts`, `target_modules`, `modules_to_save`) do not appear in
  the search space picker. Give list fields in the fixed settings.
- In LLM templates that need a tokenization preview, the fields that decide the preview
  cannot be swept: `dataset_format`, `chat_template_source`, `custom_chat_template`,
  `system_prompt`, `train_on_completions_only`, `pad_token`, `eos_token`, `padding_side`,
  `append_eos`, `packing`. Set them in **Fixed settings**; one approved preview then
  covers every trial (server error code: `sweep_preview_bound_field`).

The **Fixed settings** panel holds the settings that stay the same in every trial (epochs,
`max_steps`, `metric_for_best_model` and so on). Swept fields are hidden there. When a
field is both in the fixed settings and in the search space, the search space value wins.

The search space is checked when you click, and when the problem is in a value itself, the
sweep is not created at all:

| Situation                                                                      | Error code                                             |
| ------------------------------------------------------------------------------ | ------------------------------------------------------ |
| A field the template does not have                                             | `sweep_unknown_field` (the accepted fields are listed) |
| A value that does not fit the field's type or bounds (for example `lora_r: 0`) | `sweep_value_invalid`                                  |
| The same value twice                                                           | `sweep_duplicate_values`                               |
| More than 10 values for one field                                              | `sweep_space_too_wide`                                 |
| In a range, `min ≥ max`, a bound that is not a number, or `count` below 2      | `sweep_range_invalid`                                  |
| A field in the fixed settings that the template does not have                  | `sweep_base_config_invalid`                            |

> **Warning:** Rules between fields break in a combination, not in a single value. For
> example, in LoRA `lora_alpha` cannot be smaller than `lora_r`: the combination
> `lora_r = 32` with `lora_alpha = 16` is refused. Such combinations do not stop the
> sweep. They appear in the **Refused combinations** panel with their reason, and the
> valid trials run.

## Limits

| Limit                   | Value                                                                             | What happens                                                                                                                                                                                                                                                                                          |
| ----------------------- | --------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Trials per sweep        | 50                                                                                | In the form, the grid limit is 50. If the cartesian product exceeds it, the sweep is refused, not cut short (`sweep_grid_too_large`): describing 24 combinations and running 6 of them would not be the sweep you asked for. In the API, `max_trials` (default 8) also applies to a grid as its limit |
| **Max trials** (random) | default 8, 1–50                                                                   | This many combinations are picked from the cartesian product                                                                                                                                                                                                                                          |
| Values per field        | at most 10                                                                        | Three fields × 5 values = 125 combinations; the product grows fast                                                                                                                                                                                                                                    |
| **Count** in a range    | 2–10                                                                              | —                                                                                                                                                                                                                                                                                                     |
| Trials at the same time | 1 by default with the NVIDIA and Mac profiles; up to 6 with the DGX Spark profile | A sweep has no limit of its own. The number of GPU queue slots (`GPU_WORKER_MAX_JOBS`) decides, and with the DGX Spark profile the memory ledger's budget as well                                                                                                                                     |
| Disk threshold          | 85% (default configuration)                                                       | Above it, the sweep is not created (`disk_threshold_exceeded`)                                                                                                                                                                                                                                        |
| Project quota (if set)  | Monthly GPU hours and storage                                                     | Above it, the sweep is not created                                                                                                                                                                                                                                                                    |

There is no separate time budget field. You control the budget with the number of trials
and with `num_epochs` or `max_steps` in the fixed settings. The trial plan shows an
estimated time based on runs already measured on this hardware. Without a measurement it
does not invent an estimate; it says "No time estimate".

> **Tip:** Every trial keeps checkpoints according to the retention policy (default: best
> 1 and last 2) and, when it succeeds, creates a model version. Check the free disk space
> before a large LLM sweep.

### Trial plan

Each time the form changes, the server plans the sweep without creating it and shows, in
the **Trial plan** panel, for each combination:

- **Will be queued** or **Refused** (with the reason),
- the estimated memory and capacity,
- the estimated time, when there is measured history.

When one reason stops every trial (for example, no dataset is selected), it is written
once at the top of the panel. When no trial can be queued, **Start sweep** is locked and
the reason is written under the button. If something changes between planning and starting
(for example, another job filled the memory) and the server cannot queue any trial when it
starts the sweep, the sweep is not created; above the button you see the shared reason and
the list **Combinations rejected for their own reason** (each combination's values and
reason). Combinations that cannot be queued are not dropped silently after the sweep is
created either; they stay in the **Refused combinations** panel.

In LLM templates, the **Tokenization and label-mask preview** panel needs **Generate
preview** and then **Approve preview**.

## The metric

The **Metric** field lists only metrics the template actually reports. When you leave it
empty, the template's natural metric is used:

| Template                                        | Default ranking metric    | Other options                                                |
| ----------------------------------------------- | ------------------------- | ------------------------------------------------------------ |
| `text-classification`                           | `eval/f1_macro`           | f1_micro, accuracy, pr_auc, loss                             |
| `token-classification`                          | `eval/f1_micro`           | f1_macro, precision, recall, accuracy, loss                  |
| `vision-classification`, `audio-classification` | `eval/f1_macro`           | accuracy, loss                                               |
| `tabular-classification`                        | `eval/pr_auc`             | f1_macro, roc_auc, accuracy, f1_micro, logloss               |
| `asr-whisper-lora`                              | `eval/wer_normalized`     | cer_normalized, wer_raw, cer_raw, loss                       |
| `cross-encoder-rerank`                          | `eval/ndcg_at_10`         | mrr_at_10, ndcg_at_5, mrr_at_5, pair_accuracy, pair_f1, loss |
| `embedding-finetune`                            | `eval/mrr`                | recall@10, recall@5, recall@1, loss                          |
| `llm-sft-lora`                                  | `eval/loss`               | perplexity                                                   |
| `llm-continued-pretrain`                        | `eval/perplexity`         | loss                                                         |
| `llm-orpo-lora`                                 | `eval/rewards/accuracies` | rewards/margins, loss, nll_loss                              |

- You do not choose the direction of the metric. The platform reads it from the metric
  name and shows it in the form ("Lower is better for this metric."). For `loss`,
  `logloss`, `perplexity`, `wer` and `cer`, lower is better; for F1, accuracy, AUC, nDCG,
  MRR and recall, higher is better.
- `f1_macro`, `eval_f1_macro` and `eval/f1_macro` are the same metric. A name the template
  does not report is refused (`sweep_metric_unknown`).
- You can change the metric after the sweep has finished: the **Ranking metric** in the
  details re-ranks the trials without running them again.
- When none of the finished trials produced the chosen metric, a warning appears above the
  table and lists the metrics the trials did produce.

> **Warning:** `eval/perplexity` appears in the list for `llm-sft-lora`, but the SFT
> training script does not write this metric during training. If you choose it, the trials
> are not ranked and the "none produced" warning appears. For SFT, use `eval/loss`
> (perplexity is the exponential of the loss, so the ranking is the same).

> **Tip:** When the template has a **Best-model metric** (`metric_for_best_model`) field
> (text, NER, image, audio and tabular classification), set it in **Fixed settings** to
> the same metric the sweep ranks by. Otherwise the trials are ranked by one metric while
> each trial's model version comes from a checkpoint chosen by another. In templates
> without this field the checkpoint metric is fixed (for example `ndcg_at_10` for the
> cross-encoder and normalized WER for ASR).

## Reading the results

At the top of the [Sweeps](/app/sweeps) page is the list of sweeps (**Name**,
**Template**, **Strategy**, **Trials** = queued / requested, **Status**). The status is
**Running**, **Completed** (at least one trial finished) or **No result** (none finished).
Click a sweep to open its details below.

The summary figures:

| Field              | Meaning                                      |
| ------------------ | -------------------------------------------- |
| **Best value**     | The metric value of the first trial          |
| **Winning margin** | The gap between first and second             |
| **Spread**         | The gap between the best and the worst trial |
| **Scored trials**  | Trials that produced the metric / total      |

The **Leaderboard** ranks the trials by the metric. It shows only the fields the sweep
varied; clicking a row opens that trial's training details. A trial without a metric is
not dropped from the list: it goes last, gets no rank and shows "no result". A bad result
and no result are not the same thing.

**The winning margin is narrow** appears when the gap between first and second is smaller
than 10% of the spread. It also says how many trials are closer to the winner than that
gap. The ranking may then change with the next seed; repeat before you make a lasting
decision (see the seed recipe below).

The **Budget and reproduction** panel shows the total time, the average per trial, the
longest trial, the strategy, the seed and the number of trials queued out of those
requested. Failed trials are counted by error code.

> **Warning:** When half of a sweep failed with out-of-memory errors (OOM), its winner is
> the winner of the trials that survived, not of the search. Look at where the failed
> trials cluster (for example large batch sizes or large ranks). A trial that fails with
> OOM can also be queued once more with a configuration the platform shrinks after an OOM.
> That retry is part of the sweep: it shows up on the leaderboard with the **downscaled
> retry** tag and its result counts in the ranking. Its configuration is the shrunk one,
> not the one the sweep generated (for example a halved batch size with doubled
> accumulation). The first, failed trial stays in the table too. Until the retry finishes
> the sweep shows as **Running**, and a sweep that was already counted as finished opens
> again. On the Training page the retry carries the suffix `(auto-downscaled)`.

The **Hyperparameter effect** chart is a parallel-coordinates plot: each line is a trial,
each vertical axis is a swept field, and the last axis is the metric. Positive ranges
wider than a factor of ten (such as the learning rate) are drawn on a log axis. Color
carries the size of the metric; a trial without a metric is drawn dashed. Look at the axes
where the good trials pass through the same region: that field had an effect.

**Stop sweep** cancels the queued trials at once; the running trial finishes its current
step, writes a checkpoint and stops. Finished trials are kept. A stopped sweep shows
**Delete sweep**, which asks you to type the sweep name. Trials that never ran are
deleted; trials that ran stay on the Training page as ordinary runs, with their
checkpoints, metrics and model versions.

## The Compare page

The leaderboard looks at one number. To compare trials in detail, use the **Compare** page
([Compare runs](/app/runs/compare)):

1. On the [Training](/app/runs) page, type the sweep name in the search box; the trials
   are listed as `<sweep name> #n`.
2. Select 2 to 5 trials and press the compare button (for example **Compare 3 runs**). The
   **Compare** button on a trial's detail page also opens the page with that trial
   selected.

On the page:

- **Parameter differences**: **Only differences** is on by default, so parameters that
  stay the same are hidden.
- **Charts**: the curves of the quality metrics drawn on top of each other. **System
  metrics** such as time, speed and FLOPs are kept separate.
- The **Metric curves** table: the last values measured during training. These values
  carry no confidence interval, and no verdict is given on them.
- **Generation samples**: for LLM trials, the answers to the same prompts side by side,
  step by step.
- **Is the difference real?**: when the runs were evaluated on the same evaluation suite
  version, it gives a verdict for each metric against the baseline run, using 95%
  confidence intervals (**better**, **worse**, **indistinguishable**, **not comparable**,
  **no interval**). **Make baseline** changes the baseline run. Details:
  [Evaluation](/app/docs/degerlendirme).

In the curves, check whether the winner's validation loss rises at the end (overfitting)
or is still falling (longer training might help). When two trials end up in the same
place, prefer the cheaper one (smaller rank, shorter sequence).

## Choosing the best trial

1. Look at the leaderboard, but do not decide on it alone. If **The winning margin is
   narrow** is shown, the first few trials cannot really be told apart.
2. Count the failed trials. Which part of the search space was never measured?
3. Study the curves on the **Compare** page. Is the winner unstable at the end, or does it
   converge smoothly?
4. If the margin is narrow, repeat with seeds. Run the top 2–3 configurations again with
   different seeds and look at the average.
5. Evaluate the winner once on the test split. The winner's draft model version is ready;
   evaluate it on the [Evaluations](/app/evaluations) page and take it into the approval
   process ([Models and publishing](/app/docs/modeller)).

## Avoiding a lucky winner

General ML knowledge: when you choose the best of many configurations by looking at the
same data split, the winner's score on that split is optimistic. With 50 trials, some look
good only by chance, and choosing the best also chooses that luck. The effect grows when
the split is small and the trials are close to each other.

How the platform keeps the splits apart:

- Sweep trials are ranked on the validation split. Training scripts never touch the test
  split.
- [Evaluations](/app/evaluations) use the test split by default.

The typical mistake that breaks this separation: evaluating every trial of the sweep on
the test split and choosing the best one in the **Is the difference real?** panel. At that
moment the test split becomes a second validation split used for selection, and the test
score you report is no longer unbiased.

The right flow:

1. Choose with the validation metric (the sweep already does this).
2. Evaluate only the winner (or the final 2–3 candidates you picked in advance) on the
   test split.
3. If you look at the test result, adjust and test again, treat the test split as "used".
   For an unbiased number you need new test data that nobody has looked at.

> **Warning:** When the validation split is small (for example a few dozen examples), most
> of the differences between trials are noise. Review the split ratios and stratification
> before you sweep ([Datasets and labeling](/app/docs/veri)). When the dataset has no
> validation split at all, the trials produce no validation metric and none of them is
> ranked.

## Sweep recipes

The values below are starting suggestions (general practice); adapt them to your data.
When the template has a **Best-model metric**, keep it equal to the sweep metric in every
recipe.

### 1. Learning rate first

This is the first field to sweep in almost every template.

- **Search space**: `learning_rate`, **Range**, **Logarithmic**. For LLM LoRA (SFT), min
  5e-5, max 5e-4, count 4. For the encoder templates (text, NER, embedding,
  cross-encoder), the list `1e-5, 2e-5, 5e-5`.
- **Fixed settings**: a short but meaningful training, for example `num_epochs: 1` or a
  `max_steps` value.
- **Strategy**: **Grid (every combination)**.

> **Note:** Short trials tend to favor a high learning rate: a loss that falls fast can
> become unstable in a long training. Run the winner once more with the full training
> length.

### 2. Then LoRA capacity

Fix the learning rate at the winning value.

- Option A (simple): the `lora_r` list `8, 16, 32`, with `lora_alpha: 64` in **Fixed
  settings**. Every r value is smaller than or equal to alpha, so no combination is
  refused. General LoRA knowledge: the scale of the update is proportional to `alpha / r`;
  with alpha fixed, the scale shrinks as r grows, so in this sweep capacity and scale
  change together.
- Option B (grid): `lora_r` = `8, 16, 32` and `lora_alpha` = `16, 32, 64` → 9
  combinations. `lora_r = 32, lora_alpha = 16` is refused and shows up in **Refused
  combinations**; 8 trials run.

### 3. Class imbalance in classification

For `text-classification`, `vision-classification` and `audio-classification`:

- **Search space**: a `learning_rate` list (for example `1e-5, 2e-5, 5e-5`) ×
  `class_weighting` = `none`, `balanced` → 6 trials.
- **Metric**: `eval/pr_auc` for an imbalanced binary text problem, `eval/f1_macro` for
  multi-class.
- An optional third field (text and image; audio classification does not have it):
  `label_smoothing` = `0, 0.1`.

### 4. Tabular data

`tabular-classification` does not use the GPU (its trials still pass through the GPU queue
and share its slots). Gradient boosting trials are usually shorter than neural network
training, so a wider grid is often reasonable (general practice).

- **Search space**: `num_leaves` = `15, 31, 63` × `min_child_samples` = `10, 20, 50` → 9
  trials.
- **Fixed settings**: `learning_rate: 0.05`, `n_estimators: 2000`,
  `early_stopping_rounds: 50`. Early stopping finds the number of trees by itself;
  `n_estimators` is only a ceiling.
- **Metric**: `eval/pr_auc`.

### 5. Confirming the winner with seeds

When the winning margin is narrow:

- **Fixed settings**: all of the winner's values.
- **Search space**: only `seed`, the list `1, 2, 3`.
- **Strategy**: **Grid (every combination)**.

The spread of these three trials gives you a rough size of the noise that comes from the
seed. If the margin in the first sweep is smaller than this spread, you cannot say that
one configuration is really better than the other.

> **Note:** The `seed` here is the random seed of the training. The **Seed** field in the
> form (shown for the random strategy) only decides which combinations are picked; the two
> are different things.

### 6. Random strategy for a large space

Example: 6 `learning_rate` values × 3 `weight_decay` values × 3 `warmup_ratio` values = 54
combinations. As a grid this exceeds the limit of 50 and is refused. Choose **Random
(seeded)** and set **Max trials** to 12; write down the seed. Then narrow the space to the
region where the good trials cluster and run a second, small grid.

## Common mistakes

- Declaring a winner on a narrow margin. Do not ignore the warning; confirm with the seed
  recipe.
- Mismatched metrics. When the sweep ranks by F1 while the **Best-model metric** is the
  loss, the winner's model version may not be the checkpoint that carries the value in the
  ranking.
- A dataset without a validation split: every trial ends with "no result".
- Turning on early stopping and leaving `eval_every_n_steps` at 0: every trial is refused
  when you click.
- A grid that is too large: a product above 50 is refused. Reduce the number of fields or
  switch to the random strategy.
- Trying to sweep the chat template or `packing` in an LLM: the fields that decide the
  preview cannot be swept. Set up separate sweeps instead.

## Checklist

- The dataset has a validation split of a sufficient size.
- When the template has one, the sweep metric and the **Best-model metric** are the same.
- The learning rate was swept first, capacity after it.
- The reasons for refused combinations in the **Trial plan** were read.
- Disk space and the project quota are enough for the sweep's size.
- The winning margin is not narrow, or it was confirmed with seeds.
- Only the winner (or a few candidates chosen in advance) was evaluated on the test split.
