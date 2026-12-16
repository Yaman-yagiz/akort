# Hyperparameter sweeps

A sweep runs the same template several times with different settings and puts the results
side by side. Use it when you do not know a good learning rate, LoRA rank or class
weighting yet, which is most of the time.

## How a sweep works

There is no separate sweep runner: **every trial is an ordinary training job**. Each one
passes through preflight, the memory check, the disk threshold, the queue and the
checkpoint retention policy exactly like a run you start yourself.

- Trials run as GPU queue slots allow. On a single-slot machine (NVIDIA workstation, Mac)
  they run one after another; on a DGX Spark several run side by side within the memory
  budget.
- Trials also appear on the **Training** page, named `<sweep name> #1`, `#2`… and tagged
  `sweep`.
- Every successful trial creates a draft model version, so the winner is ready to use as
  soon as the sweep ends.

Start one in [Sweeps](/app/sweeps) → **Start sweep**. You need the Contributor role.

## Grid or random

| Strategy | What it does | When |
|---|---|---|
| **Grid (every combination)** | Tries every value of every field with every other | One or two fields, and you want the full table |
| **Random (seeded)** | Shuffles the same combinations with the **Seed** and takes the first **Max trials** | Three or more fields, or a grid that is too large |

The same seed and the same search space always give the same trials.

> **Technical detail:** Random search samples without repetition from the discrete values
> you list; it does not draw numbers from a continuous range. Give more values to the field
> you believe matters most, and cap the total with **Max trials**.

## Defining the search space

In **Search space** each row is one field (**Add field**):

| Field type | Entry | Example |
|---|---|---|
| Numeric, **List** | values separated by commas | `2e-5, 5e-5, 1e-4` |
| Numeric, **Range** | min, max, count (2–10), optionally **Logarithmic** | 1e-5 … 1e-3, 3 values, logarithmic → `1e-5, 1e-4, 1e-3` |
| Choice or on/off | tick the options | `none` and `balanced` |

Use a logarithmic range for learning rates: a linear range from 1e-5 to 1e-3 would never
try anything near 1e-4. The JSON sent to the server is shown under the panel, in the same
form the API accepts:

```json
{
  "learning_rate": {"min": 1e-5, "max": 1e-3, "count": 3, "scale": "log"},
  "class_weighting": ["none", "balanced"]
}
```

**Fixed settings** apply to every trial (epochs, `max_steps`, the best-model metric).
Fields that decide the tokenization preview of an LLM template (chat template, packing,
completion-only loss and similar) cannot be swept: set them in fixed settings, and one
approved preview covers every trial.

## Limits

| Limit | Value |
|---|---|
| Trials per sweep | 50. A grid larger than **Max trials** is **refused, not truncated** |
| Values per field | 10 |
| Range count | 2–10 |
| Disk threshold, project quota | A sweep is not created above them |

The **Trial plan** panel plans the sweep without creating it: for each combination it shows
whether it will be queued or refused (and why), the estimated memory and, if this machine
has measured similar runs, the estimated time. A combination that breaks a rule between
fields (for example `lora_alpha` smaller than `lora_r`) does not stop the sweep; it is
listed under **Refused combinations** with its reason and the valid trials run.

## The metric

**Metric** lists only metrics the template actually reports; leave it empty for the
template's natural one (macro F1 for classification, normalised WER for ASR, nDCG@10 for
reranking, evaluation loss for SFT). The platform decides whether higher or lower is
better. You can change the **Ranking metric** after the sweep; it re-ranks without
rerunning anything.

> **Tip:** If the template has a best-model metric (`metric_for_best_model`), set it to the
> same metric in fixed settings. Otherwise trials are ranked by one metric while each
> trial's model version comes from a checkpoint chosen by another.

## Reading the results

- The **Leaderboard** ranks trials. Trials without a metric go last and get no rank: a bad
  result and no result are not the same thing.
- **Winning margin** is the gap between first and second; **Spread** the gap between best
  and worst. When the margin is under 10% of the spread, the ranking may change with the
  next seed. Repeat before you decide.
- **Hyperparameter effect** draws one line per trial across the swept fields, coloured by
  the metric, so you can see which field mattered.
- The value used for ranking is the last value the trial reported, which is the evaluation
  at the end of training (or of the restored best checkpoint).

## Avoiding a lucky winner

The sweep chooses on the validation split. Evaluate the winner once on the **test split**
before you report it: the more trials you run, the more likely the best validation score is
partly luck. When two trials are close, rerun both with another seed.

**Stop sweep** cancels queued trials and lets the running one save a checkpoint. **Delete
sweep** removes only trials that never ran; finished trials stay on the Training page.
