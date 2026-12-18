# Training parameters

This chapter goes through the LLM training parameters you see in the **Settings** panel of the
[New run](/app/runs/new) form one by one: what each does, its default and allowed range on the
platform, what happens when you change it, and exactly how the training container applies it.
It starts with the basic ideas: loss, batch, learning rate and LoRA. Then it covers the fields
one by one and shows the help the platform gives around them (defaults, VRAM and time
estimates, automatic fixes). It ends with recipes for common situations and with how to read
the metric charts.

> **Note:** The defaults and ranges are taken directly from the template configurations
> (`backend/app/templates/`), and the behavior from the training code that runs in the
> container (`training/`). Advice marked "general knowledge" is common practice in the
> literature, not a rule the platform enforces.

## Basic ideas

This part is for readers who have never trained a model. If you already know the
parameters, skip to [Parameters in the Settings panel](#parameters-in-the-settings-panel).

### Loss and gradient descent

The intuition: the loss is a single number that measures how far the model's prediction is
from the right answer. Training means changing the model's weights in many small steps to make
this number smaller.

For language models the loss is _cross-entropy_. At every position the model produces a
probability distribution for the next token; the loss is the average, over the tokens that are
counted in the loss, of the negative logarithm of the probability given to the right token:

```
loss = − (1 / N) × Σ log p(right token | previous tokens)
```

If the model gives the right token a probability close to 1, the term approaches 0; if it gives
a probability close to 0, the term grows. **Perplexity** is the exponential of this loss:
`perplexity = exp(loss)`. Roughly, it answers "how many options is the model torn between at
each step?"

Gradient descent: at every step, the derivative of the loss with respect to every weight (the
gradient) is computed, and the weights are moved a small amount in the opposite direction:

```
w_new = w_old − learning_rate × gradient
```

Most of the platform's optimizer choices belong to the AdamW family (one is Adafactor). They
scale the raw gradient with moving averages of past gradients, but the idea is the same: a
step in the direction that lowers the loss, limited by the learning rate.

### Batch, step and epoch

- Example: one line of your dataset, such as an instruction-answer pair, a chat, a document or
  a preference pair.
- Batch: the examples processed together in one forward and backward pass. On the platform:
  `per_device_batch_size`.
- Gradient accumulation: the gradients of several small batches are added up, and the weights
  are updated only after that. You keep a small batch in memory but get the statistical
  effect of a large one. On the platform: `gradient_accumulation_steps`.
- Effective batch: the number of examples one update sees:
  `effective batch = per_device_batch_size × gradient_accumulation_steps`. The platform's LLM
  default is `1 × 8 = 8`.
- Step: one optimizer update, that is, one effective batch. All the "every N steps" settings
  on the platform (evaluation, checkpoints, logging, sample generation) count these steps, not
  micro-batches.
- Epoch: one pass over the whole training split.

```
steps per epoch ≈ training rows ÷ effective batch   (rounded up)
total steps     ≈ steps per epoch × num_epochs      (at most max_steps if it is set)
```

Example: with 300 training rows and an effective batch of 8, an epoch is ⌈300 / 8⌉ = 38
steps, and 3 epochs are 114 steps.

### Learning rate

The intuition: how far the weights are moved at each update. If it is too large, the model
"jumps over" the good point: the loss jumps around and can even break numerically (NaN). If it
is too small, the loss falls very slowly and the budget runs out before the model learns.

The learning rate is not constant during training. The platform uses a _scheduler_: the rate
first climbs from zero to its peak (warmup), then falls along the chosen curve. The **Learning
rate** on the form is this peak value.

### Training loss and validation loss

- Training loss (`train/loss`): the loss on the batches the model is being updated on at that
  moment. It is optimistic, because the model is being tuned to exactly this data.
- Validation loss (`eval/loss`): the loss measured on the dataset's validation split, on
  examples the model is never updated on. This is the real information about generalization.

The train, validation and test splits are computed once on the platform when the dataset
version is validated; the training container does not compute them again, it only applies
them. For the split settings, see [Datasets and labeling](/app/docs/veri).

### Overfitting and underfitting

| Situation    | What you see in the curves                                           | What it means                                                                                    |
| ------------ | -------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| Underfitting | Training and validation loss are both high and still falling         | Too little budget or capacity: more steps, a higher learning rate, a larger rank                 |
| Good fit     | Both fall together, then flatten; the gap between them is small      | This is where you want to stop                                                                   |
| Overfitting  | Training loss keeps falling; validation loss rises after a low point | The model is memorizing the examples: fewer epochs, early stopping, a smaller rank, more dropout |

General knowledge: on instruction sets of a few hundred to a few thousand rows, overfitting
usually starts in the 2nd or 3rd epoch.

### Fine-tuning versus training from scratch

Training from scratch means starting from random weights and training a language model on a
very large body of text; for an LLM, that is not realistic on a single workstation or a small
server. **Fine-tuning** means adapting a _base model_ that already knows the language to your
own data, with a small budget.

All three LLM templates on the platform start from a base model you choose from the catalog,
and produce a **LoRA adapter**, not a full model. Pretraining a language model from scratch is
not offered.

### Full fine-tuning, LoRA and QLoRA

Full fine-tuning: all the model's weights are updated. The weights, the gradients and the
optimizer state are held together, so memory needs are several times the size of the model.

LoRA (Low-Rank Adaptation): the base weights are frozen. Two small matrices are added next to
the chosen linear layers, and only they are trained:

```
W' = W + (lora_alpha / lora_r) × B · A

W : d_out × d_in   frozen base weight
A : r × d_in       trained
B : d_out × r      trained
```

- The rank `r` is the adapter's capacity. In a layer with d_in = d_out = 4096 and r = 16, A and
  B hold 2 × 16 × 4096 = 131,072 parameters together; that is about 0.8% of W's roughly 16.8
  million parameters.
- The scale `lora_alpha / lora_r`: the adapter's output is multiplied by this factor. The
  platform uses the standard scale (rsLoRA off); the default is `32 / 16 = 2`.
- General knowledge: PEFT initializes the B matrix with zeros. So at the first step the model
  is identical to the base model, and the adapter's effect grows from zero with training.
- Which layers: the adapter is attached to the attention projections (`q_proj`, `k_proj`,
  `v_proj`, `o_proj`) and optionally the MLP projections (`gate_proj`, `up_proj`,
  `down_proj`). You choose with the **Adapter layers** field.

QLoRA: the same LoRA, but the frozen base model is loaded in 4-bit (NF4). During computation the
4-bit weights are unpacked to 16-bit on the fly; the adapter and its gradients stay in high
precision. The base model's share of memory drops to roughly a quarter of 16-bit. On the
platform, the `4bit-nf4` value of the **Quantization** field means QLoRA, and `none` means
16-bit LoRA. The default for the LLM templates, `auto`, picks one of the two at preflight by
looking at the memory estimate: 16-bit LoRA if the model fits in bf16, QLoRA if it does not.

> **Technical detail:** On the Hugging Face path the adapter is built with
> `peft.LoraConfig(r, lora_alpha, lora_dropout, bias="none", task_type="CAUSAL_LM", target_modules, modules_to_save)`;
> with quantization on, `prepare_model_for_kbit_training` is applied first. On the Unsloth path
> the same values go to `FastLanguageModel.get_peft_model` (`use_rslora=False`). The saved
> adapter is in the standard PEFT format on both paths.

### SFT, preference tuning or continued pretraining

| Template (name in the interface)                                    | What it teaches                                                        | Data format                                   | When                                                                                                           |
| ------------------------------------------------------------------- | ---------------------------------------------------------------------- | --------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| **LLM SFT (QLoRA/LoRA)**, `llm-sft-lora`                            | To answer a prompt in a given format and with given content            | `instruction`, `messages`, `sharegpt`         | Almost always the first step: task, format, style, domain terms                                                |
| **LLM Preference Optimization (ORPO / DPO / KTO)**, `llm-orpo-lora` | Which of two answers is preferred                                      | `preference` (`prompt`, `chosen`, `rejected`) | When the model answers in the right format but its style, safety or quality is inconsistent; usually after SFT |
| **LLM Continued Pre-training (CPT)**, `llm-continued-pretrain`      | The language of the domain: word distribution, terms, writing patterns | `raw-text` (raw documents)                    | When you have a lot of unlabeled domain text; usually followed by SFT                                          |

Chaining: you can use a model version trained with SFT as the starting point of preference
optimization (the **Start from a previous version** field). This takes only the weights; the
optimizer is built from scratch and the step counter starts at 0. Details:
[How training works](/app/docs/egitim-nasil-calisir).

> **Warning:** In a job started from a previous version, the adapter is loaded with the source
> version's own `r`, `alpha`, dropout and target layer settings. The **LoRA rank (r)**, **LoRA
> alpha**, **LoRA dropout** and **Adapter layers** fields on the form do not build a new adapter
> in that case.

## Parameters in the Settings panel

- The form is generated from the chosen template's configuration schema. Every field shows its
  name together with its technical name (for example `learning_rate`), and a line under it
  with a short description and the allowed range. The (i) button (**what this does**) opens a
  detailed explanation and the **Effect** line.
- By default only the basic fields are shown: **Max sequence length (tokens)**, **Epochs**,
  **Max steps**, **Learning rate**, **Batch size per device**, **Gradient accumulation
  steps**, **Quantization**, **Optimizer**, **LoRA rank (r)**, **LoRA alpha** and **Seed**;
  for the preference template also **Method** and **Beta (preference weight)**. The rest appear
  when you tick **Advanced settings (N)**.
- **Dataset format** (`dataset_format`) is not shown on the form: it is filled in from the
  recorded format of the dataset you chose, and a note below says "The data format (...) was
  written to the configuration automatically."
- List fields (`sample_prompts`, `target_modules`, `modules_to_save`) are text boxes in the
  advanced settings where you enter one value per line; empty lines are not sent.
  `target_modules` appears only when **Adapter layers** is `custom`.
- The only field not shown on the form is `retention` (checkpoint retention); it can be given
  only through the API. The **Get code** button gives the exact body of the request the form
  would send.
- Changing any setting resets the approval of the tokenization preview. For the LLM templates
  the job is not queued until you repeat **Generate preview** and **Approve preview**; the
  server also ties the approval to the dataset, the base model and the chat template and
  format settings.
- The **What actually runs** panel at the bottom of the page shows the `config.json` that will
  go to the container, with the defaults filled in, as the server resolved it. If you are not
  sure which value a setting will really run with, look there.

## The core settings

These fields are shared by all neural network templates. The defaults below are for the LLM
templates; the non-LLM templates replace some of them with their own values (for example
**Batch size per device** 16 and **Learning rate** 2e-5 for text classification). For those,
see [Training templates](/app/docs/sablonlar).

| Name in the interface             | Field                                            | Default (SFT / ORPO / CPT)             | Allowed range                                          |
| --------------------------------- | ------------------------------------------------ | -------------------------------------- | ------------------------------------------------------ |
| **Epochs**                        | `num_epochs`                                     | 3.0 / 1.0 / 1.0                        | 0.1–20 (ORPO and CPT: 0.1–10)                          |
| **Max steps**                     | `max_steps`                                      | empty                                  | 1–1,000,000                                            |
| **Learning rate**                 | `learning_rate`                                  | 2e-4 / 5e-6 / 1e-4                     | 1e-6–1e-3 (ORPO and CPT: 1e-7–1e-3)                    |
| **Learning-rate schedule**        | `lr_scheduler`                                   | `cosine`                               | `linear`, `cosine`, `constant`, `constant_with_warmup` |
| **Warmup ratio**                  | `warmup_ratio`                                   | 0.03 / 0.03 / 0.02                     | 0–0.5                                                  |
| **Batch size per device**         | `per_device_batch_size`                          | 1                                      | 1–8                                                    |
| **Gradient accumulation steps**   | `gradient_accumulation_steps`                    | 8                                      | 1–64                                                   |
| **Weight decay**                  | `weight_decay`                                   | 0.0                                    | 0–1                                                    |
| **Gradient clipping norm**        | `max_grad_norm`                                  | 1.0                                    | greater than 0, at most 10                             |
| **Gradient checkpointing**        | `gradient_checkpointing`                         | on                                     | on / off                                               |
| **bf16 compute**                  | `bf16`                                           | on                                     | on / off                                               |
| **Evaluate every (steps)**        | `eval_every_n_steps`                             | 50                                     | 0–10,000 (0 = no periodic evaluation)                  |
| **Save checkpoint every (steps)** | `save_every_n_steps`                             | 100                                    | 1–10,000                                               |
| **Log every (steps)**             | `logging_every_n_steps`                          | 5                                      | 1–1000                                                 |
| **Early stopping patience**       | `early_stopping_patience`                        | 0 (off)                                | 0–50                                                   |
| **Early stopping threshold**      | `early_stopping_threshold`                       | 0.0                                    | 0–1                                                    |
| **Seed**                          | `seed`                                           | 42                                     | 0–2,147,483,647                                        |
| **Deterministic execution**       | `deterministic`                                  | off                                    | on / off                                               |
| **VRAM soft limit (MB)**          | `max_vram_mb`                                    | the installation's `GPU_VRAM_TOTAL_MB` | 1024 – `TRAINING_MAX_VRAM_MB_LIMIT`                    |
| not on the form                   | `retention.keep_best_n`, `retention.keep_last_n` | 1, 2                                   | 0–10                                                   |

> **Tip:** To lower memory without changing what the model learns, halve the batch size and
> double the accumulation. The effective batch stays the same, and so does the training.

### Epochs (`num_epochs`) and max steps (`max_steps`)

What it does: **Epochs** is how many times the training split is gone through; a fractional
value is valid (0.5 = half of the data). If **Max steps** is given, the number of epochs is
ignored and training ends after exactly that many optimizer steps. Both values go directly to
the Hugging Face `TrainingArguments` (`num_train_epochs`, `max_steps`).

If you raise it: the training loss keeps falling; the validation loss rises after some point.
If you lower it: the risk of underfitting grows.

Typical values (general knowledge): for SFT, 2–3 epochs on small sets and 1 on large ones. For
preference optimization and continued pretraining, 1 epoch is common; the platform's defaults
follow this.

When to change it: if the validation loss reaches its low point and rises before the last
epoch, use fewer epochs or turn on
[early stopping](#early-stopping-early-stopping-patience-early-stopping-threshold). Give **Max
steps** for a short smoke test (for example 20 steps) or to use only part of a large dataset.

Common mistake: the scheduler's curve is built from the total number of steps. Changing **Max
steps** changes not only the duration but also when, and how fast, the learning rate falls.

### Learning rate (`learning_rate`)

What it does: the optimizer's peak learning rate; the scheduler warms up to this value, then
lowers it. The value goes directly to `TrainingArguments(learning_rate)`.

Values on the platform: SFT 2e-4, preference optimization 5e-6, continued pretraining 1e-4. The
range is 1e-6–1e-3 for SFT, and 1e-7–1e-3 for preference optimization and continued
pretraining.

If you raise it: the model learns faster. Too much leads to jumps in the loss, an exploding
gradient norm and NaN. If you lower it: training is more stable but slower, and may not learn
enough within the budget.

Typical values (general knowledge): 1e-4–3e-4 for SFT with LoRA. The 1e-5–2e-5 range common in
full fine-tuning is usually too slow for LoRA, because the trained matrices are small and B
starts from zero. Preference optimization uses much lower rates (on the order of 1e-6–1e-5):
the aim is not to retrain the model but to shift behavior that is already good a little.
Continued pretraining is usually kept a little below SFT.

Interaction with the effective batch: if you change the effective batch, review the learning
rate too. General knowledge: for the Adam family, a common starting rule is to raise the
learning rate by about √k when the effective batch grows k times.

When to change it: raise it if the loss falls very slowly and the gradient norm is small and
stable; lower it if you see jumps or NaN. The most reliable way is a small sweep:
[Hyperparameter sweeps](/app/docs/taramalar).

Common mistake: carrying the low rate of preference optimization (5e-6) over to SFT. With that
value the SFT loss barely moves.

### Schedule (`lr_scheduler`) and warmup ratio (`warmup_ratio`)

What it does: sets the curve the learning rate follows during training. The values go directly
to Hugging Face's `lr_scheduler_type` and `warmup_ratio` settings.

| Value                  | Curve                                                  |
| ---------------------- | ------------------------------------------------------ |
| `cosine` (default)     | After warmup, falls smoothly to 0 along a cosine curve |
| `linear`               | After warmup, falls linearly to 0                      |
| `constant`             | Constant from start to end; no warmup is applied       |
| `constant_with_warmup` | Stays constant after warmup                            |

The **Warmup ratio** is the share of all steps during which the learning rate climbs linearly
from 0 to its peak. In a run of 114 steps, 0.03 means a warmup of about 4 steps.

Why warm up (general knowledge): in the first steps, Adam's moment estimates have not settled
yet and the gradients can be large. Warmup smooths this unstable start; on a 4-bit base model,
the quantization error is an extra source of noise anyway.

Typical values (general knowledge): 0.03–0.05 for runs of a few hundred steps. For very short
runs (under 100 steps), raising the ratio to 0.1 gives at least a few steps of real warmup.

When to change it: `cosine` is a good default in most cases. `constant_with_warmup` helps when
you train the same model in parts, or in a short probing run where you do not want the
learning rate to fade toward the end.

> **Warning:** The `constant` scheduler does not apply warmup. If you choose `constant` while
> the **Warmup ratio** is greater than 0, the platform refuses the configuration: if you want
> warmup, choose `constant_with_warmup`, or set the **Warmup ratio** to 0.

### Batch size and gradient accumulation (`per_device_batch_size`, `gradient_accumulation_steps`)

What it does: **Batch size per device** is the number of examples in one forward and backward
pass. **Gradient accumulation steps** is how many passes are added up into one update. The
effective batch is their product. Evaluation uses the same batch size.

Effect on memory: activation memory grows roughly linearly with the batch. Accumulation
barely changes memory; it only makes each step take longer.

If you make the effective batch larger: the gradient is less noisy, there are fewer steps per
epoch, and each step takes longer. On a small dataset a very large effective batch may not
leave enough steps to learn. If you make it smaller: there are more, noisier steps.

Typical values: the platform default is 1 × 8. General knowledge: if memory allows, raising the
batch and lowering accumulation by the same factor (for example 4 × 2 instead of 1 × 8) keeps
the effective batch while keeping the GPU busier, which is usually faster.

Platform-specific notes:

- In SFT, the sequences in a batch are padded up to the longest example in that batch (dynamic
  padding); padding tokens do not enter the loss. When examples of very different lengths land
  in the same batch, more is wasted on padding; examples are not grouped by length.
- With the KTO method of preference optimization, **Batch size per device** must be at least 2;
  gradient accumulation does not satisfy this condition.

Common mistake: lowering the batch to 1 when memory runs out without raising accumulation. The
effective batch, and with it the learning dynamics, change silently; the learning rate may no
longer be a good fit.

### Weight decay (`weight_decay`)

What it does: AdamW's weight decay. At every step it pulls the trained weights a little toward
zero, much like L2 regularization. The value goes directly to `TrainingArguments(weight_decay)`.
The default is 0.0, the range 0–1.

If you raise it: the weights are kept small; overfitting may drop a little, but convergence
slows down.

Typical values (general knowledge): 0, or 0.01–0.1, for LoRA. The set of trained parameters is
already small and low-rank, so the effect is weaker than in full fine-tuning.

When to change it: it is not the first setting to reach for against overfitting; try the
number of epochs, **LoRA dropout** and the rank first.

### Gradient clipping (`max_grad_norm`)

What it does: if the total (L2) norm of the gradients of all trained parameters exceeds this
threshold, the gradient vector is scaled down to the threshold; the direction is kept and the
length shortened. The value goes directly to `TrainingArguments(max_grad_norm)`. The default is
1.0; greater than 0, at most 10.

If you lower it: loss jumps caused by outlier batches are damped, at the cost of possibly
slower progress. If you raise it: values above 5 turn clipping off in practice.

When to change it: if you see occasional large jumps in the training loss together with peaks
in `train/grad_norm`, try 0.5; this is usually a cheaper fix than lowering the learning rate. To
read the chart, see [Gradient norm](#gradient-norm).

### Gradient checkpointing (`gradient_checkpointing`)

What it does: does not keep most of the intermediate activations of the forward pass, and
recomputes them during the backward pass. Memory goes down, and each step takes longer.

How the platform applies it: on the Hugging Face path it is turned on with
`TrainingArguments(gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False})`;
with quantization on, it is also passed to `prepare_model_for_kbit_training`. On the Unsloth
path the Trainer's own checkpointing is turned off and Unsloth's mechanism
(`use_gradient_checkpointing="unsloth"`) is used; if you turn the field off, both are off.

Effect (general knowledge): activation memory drops sharply; in return, part of the forward pass
is redone at every step, and each step takes roughly 20–35% longer. The platform's VRAM formula
reflects this difference too: with the field on, it computes the activation term with a factor
of `number_of_layers + 36` (the layer boundaries plus the one layer being recomputed); with it
off, `36 × number_of_layers`. For the encoder templates the factor is 22 instead of 36. The
factors were set by measurement; details: [Hardware](/app/docs/donanim).

When to change it: if memory is plentiful, turn it off to gain speed. If memory is short, it is
one of the first settings to turn on.

### bf16 compute (`bf16`)

What it does: on CUDA, loads the model in bfloat16 and turns on mixed-precision training.

How the platform applies it:

- On CUDA with the field on, the model is loaded in bfloat16 and `TrainingArguments(bf16=True)`
  is given.
- On CUDA with the field off, the model is loaded in float16 and bf16 mixed precision stays off.
- Without CUDA (MPS on Apple Silicon, or CPU), the model is loaded in float32 whatever this field
  says, and mixed precision is not turned on. The reason: most CPU kernels do not support fp16,
  and on MPS, without autocast, small updates get lost in bf16 weights.

Typical value: leave it on. General knowledge: bfloat16 has the same exponent range as float32,
so the overflow problems of float16 do not occur. NVIDIA GPUs from Ampere on support it.

### Evaluation, logging and checkpoint intervals

**Evaluate every (steps)** (`eval_every_n_steps`, 50 by default): every N steps the loss is
measured on the whole validation split and recorded as `eval/loss`. 0 means no periodic
evaluation. If the dataset has no validation split, no evaluation happens at all. If there is a
validation split and the run was not cancelled, a final evaluation always happens at the end of
training (even when the interval is 0); if the last step was already measured, it is not
repeated.

**Log every (steps)** (`logging_every_n_steps`, 5 by default): the training loss, learning rate,
gradient norm, progress and speed are reported at this interval. General knowledge: the `loss`
Hugging Face reports at this interval is the average of the steps since the last log; a larger
interval smooths the curve but hides detail.

**Save checkpoint every (steps)** (`save_every_n_steps`, 100 by default): every N steps the
adapter weights and the optimizer and scheduler state needed to resume are written, uploaded to
the object store, and listed on the run page's **Checkpoints** tab. Each checkpoint shows only
the validation loss measured **at its own step**; if no evaluation ran at that step, the value
stays empty.

**Checkpoint retention** (`retention`, not on the form): when a run completes or is cancelled,
every checkpoint is deleted except the protected ones, the best `keep_best_n` (1 by default)
and the latest `keep_last_n` (2 by default).

> **Tip:** Keep the checkpoint interval a multiple of the evaluation interval (the defaults, 100
> and 50, are). The model version created from a run is linked to the checkpoint with the lowest
> `eval_loss` measured at its own step; if no checkpoint has a measurement, to the last
> checkpoint. If the intervals do not line up, most checkpoints have no measurement and the
> "best" is chosen from only a few candidates.

Cost: every evaluation goes through the whole validation split; frequent evaluation with a large
validation split makes the total time noticeably longer. Frequent checkpoints fill the disk; if
disk usage goes above the threshold, new jobs are not queued.

In small runs: in a run of 114 steps, the default 50 means only two intermediate measurements.
To see the shape of the curve, lower the interval to 10–20, and set the checkpoint interval to
match.

### Early stopping (`early_stopping_patience`, `early_stopping_threshold`)

What it does: if the validation loss does not improve for **Early stopping patience**
evaluations in a row, training stops and the best checkpoint is restored at the end of
training. 0 means off.

How the platform applies it: Hugging Face `EarlyStoppingCallback` is used, with
`load_best_model_at_end=True` and `metric_for_best_model="eval_loss"`. For the LLM templates the
watched metric is fixed: `eval_loss`, where lower is better. With early stopping on, if the
checkpoint interval is not a multiple of the evaluation interval, the platform sets the
checkpoint interval equal to the evaluation interval; Hugging Face needs this alignment to be
able to restore the best model.

**Early stopping threshold:** the absolute drop needed for an evaluation to count as an
"improvement". At 0, every drop is an improvement; at 0.01, `eval_loss` must fall more than 0.01
below the best value so far.

Preconditions (checked when you click):

- With patience greater than 0, **Evaluate every (steps)** cannot be 0; the schema refuses the
  configuration.
- The dataset version's validation split cannot be empty; preflight gives an
  `early_stopping_without_validation` error, and the **Apply** button sets the patience to 0.

Typical values (general knowledge): a patience of 2–3 evaluations, and a threshold of 0 or a
value about as small as the noise in the loss.

Common mistake: combining very frequent evaluation with a patience of 1. A small wobble in the
validation loss stops training too early.

> **Note:** Early stopping looks only at the validation loss. A model trained on single-pattern
> domain data can forget how to follow instructions while its validation loss keeps improving.
> In an SFT experiment with Turkish legal question-answer data, on the Apple Silicon test machine
> (see [Test environments](https://github.com/Yaman-yagiz/akort/blob/main/docs/test-environments.md)),
> the validation loss fell to the end, while the number of instruction probes passed dropped
> from 5 of 12 to 0. To catch this, the text generation LLM templates (SFT, preference
> optimization, continued pretraining) have the
> [Instruction-following guard](#instruction-following-guard-instruction-guard).

### Seed (`seed`) and deterministic execution (`deterministic`)

**Seed** (42 by default): the Python `random`, NumPy and PyTorch seeds and
`TrainingArguments(seed)` are fixed with this value; on the Unsloth path, the adapter's
initialization (`random_state`) uses the same value. The seed does not change the data splits;
they were fixed once in the dataset version. Periodic generation samples save and restore the
random state, so sampling does not change the training's random number stream.

**Deterministic execution** (off by default):
`torch.use_deterministic_algorithms(True, warn_only=True)` and `cudnn.deterministic=True` are
applied. Because of `warn_only`, an operation with no deterministic version does not raise an
error, it only prints a warning; so bit-for-bit identical results are not guaranteed. It slows
the run down.

When to change it: when comparing two settings, run the same setting with a few seeds to see
whether the difference is real or seed noise. General knowledge: on small datasets, a different
seed alone can move a metric noticeably.

### VRAM soft limit (`max_vram_mb`)

What it does: it is only a warning threshold in preflight. If the estimated VRAM exceeds this
value, a `soft_vram_limit_exceeded` warning appears; the job can still be queued. The real
blocker is the capacity: if the estimate exceeds the machine's usable memory, the job is not
queued. It does not put a memory limit on the container.

Default and range: the default is the installation's `GPU_VRAM_TOTAL_MB` value (the
configuration default is 8188). The lower bound is 1024, the upper bound
`TRAINING_MAX_VRAM_MB_LIMIT` (1,048,576 by default).

When to change it: lower it if you want to leave room on the same machine for something else,
for example an inference session; preflight then warns you.

## LoRA

LoRA trains small adapter matrices next to the frozen base weights; QLoRA does the same on a
4-bit base. Compared with full fine-tuning, both cut memory by an order of magnitude.

| Name in the interface                   | Field                   | Default                                   | Allowed range                                        |
| --------------------------------------- | ----------------------- | ----------------------------------------- | ---------------------------------------------------- |
| **LoRA rank (r)**                       | `lora_r`                | 16                                        | 4–128                                                |
| **LoRA alpha**                          | `lora_alpha`            | 32                                        | 4–512; cannot be smaller than `lora_r`               |
| **LoRA dropout**                        | `lora_dropout`          | empty: 0 on Unsloth, 0.05 on Hugging Face | 0–0.5                                                |
| **Adapter layers**                      | `target_modules_preset` | `attention+mlp`                           | `attention`, `attention+mlp`, `all-linear`, `custom` |
| **Target modules** (only with `custom`) | `target_modules`        | empty                                     | at most 32 module names                              |
| **Modules to save**                     | `modules_to_save`       | empty                                     | at most 8 module names                               |

### LoRA rank (`lora_r`)

What it does: the adapter's capacity. The number of trained parameters grows linearly with the
rank.

If you raise it: the adapter can represent more complex changes; memory and time grow, and the
tendency to overfit on small datasets rises. If you lower it: a lighter, more regular adapter
that may fall short on complex tasks.

Typical values (general knowledge): 8–16 for adapting format and style; 32–64 for a new skill or
dense domain knowledge. The rank interacts more with the amount of data than with the size of
the model: a set of a few hundred rows rarely justifies more than 16.

Platform note: when the VRAM estimate is in the **Tight** or **Over capacity** zone and the rank
is above 16, preflight lists lowering the rank to 16 among its suggestions.

> **Tip:** When you change the rank, keep the **LoRA alpha / LoRA rank** ratio constant (for
> example from 16/32 to 32/64). Otherwise you change not only the capacity but also the size of
> the update, and you cannot tell the two effects apart.

### LoRA alpha (`lora_alpha`)

What it does: sets the scale of the adapter's output; the factor applied is
`lora_alpha / lora_r`.

If you raise it: the adapter's effect grows; this behaves largely like raising the learning
rate for the adapter. If you lower it: the updates become smaller.

Platform rule: **LoRA alpha** cannot be smaller than **LoRA rank (r)**; such a configuration is
refused. That combination would scale the update below its own rank budget.

Typical values (general knowledge): `alpha = 2 × r` (the platform default) or `alpha = r`.

### LoRA dropout (`lora_dropout`)

What it does: applies dropout to the adapter's input during training; it is off at inference and
does not affect the exported weights.

If you raise it: more regularization, less overfitting; above 0.2 it slows convergence
noticeably (general knowledge). If you lower it: faster fitting, higher risk of memorizing.

Typical values (general knowledge): 0.05–0.1 on small datasets, 0–0.05 on large ones.

Platform note: the field is empty by default (**Automatic**). If you leave it empty, preflight
chooses the value according to the backend that will run the training: 0 on Unsloth, 0.05 on
Hugging Face. Unsloth's fast LoRA path is used only when dropout is 0. LoRA layers with dropout
run more slowly and hold about 3 times as much GPU memory per token (see
[VRAM estimate](#vram-estimate)). The chosen value is written to the job record and to the
`config.json` that goes to the container. A value you enter is used as it is; if you enter a
value greater than 0 on Unsloth, preflight shows an info note.

### Adapter layers (`target_modules_preset`)

What it does: chooses which linear layers the adapter is attached to.

| Value                     | Layers                                          | Note                                                                                                           |
| ------------------------- | ----------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| `attention`               | `q_proj`, `k_proj`, `v_proj`, `o_proj`          | The lightest; often enough for style and format                                                                |
| `attention+mlp` (default) | the above + `gate_proj`, `up_proj`, `down_proj` | General knowledge: much of a model's factual capacity is in the MLP layers                                     |
| `all-linear`              | PEFT's "all linear layers" key                  | Except the output head (`lm_head`); on the Unsloth path it becomes the explicit list of the seven layers above |
| `custom`                  | the `target_modules` list                       | One module name per line in the **Target modules** box                                                         |

General knowledge: going from `attention` to `attention+mlp` roughly doubles the trained
parameters, and is often a better use of them than raising the rank.

Things to watch:

- The names in the preset lists follow the naming of the Llama, Qwen, Mistral and Gemma
  families. An architecture that names its layers differently needs `all-linear` or `custom`.
- If you choose `custom` and leave `target_modules` empty, the configuration is refused.

### Modules to save (`modules_to_save`)

What it does: modules that are trained _in full_ together with the adapter and saved inside the
adapter; typically the embedding layer (`embed_tokens`) and the output head (`lm_head`). It is a
list field in the advanced settings (one module name per line), with at most 8 modules; you can
also give it through the API.

When (general knowledge): when new tokens were added to the tokenizer, or when the domain's
vocabulary consists of terms the base model splits very badly. Full parameter memory and
optimizer state are spent on these modules; with large-vocabulary models this is a serious
cost. The **Train embeddings** field of continued pretraining adds these two modules
automatically.

## Quantization and optimizer

| Name in the interface   | Field                       | Default                                                                                   | Choices                                                                                                         |
| ----------------------- | --------------------------- | ----------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| **Quantization**        | `quantization`              | `auto` (bf16 LoRA if it fits, 4-bit NF4 if not; `none` on a machine without bitsandbytes) | **automatic (bf16 LoRA if it fits, otherwise 4-bit QLoRA)**, **4-bit NF4**, **8-bit**, **none (not quantized)** |
| **4-bit compute dtype** | `bnb_4bit_compute_dtype`    | `bfloat16`                                                                                | `bfloat16`, `float16`                                                                                           |
| **Double quantization** | `bnb_4bit_use_double_quant` | on                                                                                        | on / off                                                                                                        |
| **Optimizer**           | `optim`                     | `paged_adamw_8bit` (`adamw_torch` on a machine without bitsandbytes)                      | `paged_adamw_8bit`, `adamw_torch`, `adamw_8bit`, `adafactor`                                                    |
| **Training backend**    | `training_backend`          | `auto`                                                                                    | `auto`, `hf`, `unsloth`                                                                                         |

### Quantization (`quantization`)

What it does: sets the precision the frozen base model's weights are loaded in. The adapter is
always trained in high precision.

| Value            | Base weights                                                    | Per parameter in the VRAM formula | Needs                          |
| ---------------- | --------------------------------------------------------------- | --------------------------------- | ------------------------------ |
| `auto` (default) | Chosen by preflight: `none`, or `4bit-nf4` if that does not fit | the chosen value's                | —                              |
| `4bit-nf4`       | 4-bit NormalFloat (bitsandbytes)                                | 0.55 bytes                        | CUDA                           |
| `8bit`           | 8-bit (bitsandbytes)                                            | 1.05 bytes                        | CUDA; not supported by Unsloth |
| `none`           | bf16 on CUDA (fp16 if bf16 is off); fp32 outside CUDA           | 2.0 bytes                         | —                              |

If you go to a lower precision: memory drops noticeably. General knowledge: QLoRA studies report
that adapters trained on a 4-bit NF4 base come close to 16-bit LoRA; but that result is measured
when the adapter is used with the 4-bit base. Unpacking the 4-bit weights for every computation
also slows each step a little. If you go to a higher precision: memory grows, fidelity improves
a little, and each step is usually faster.

Platform behavior:

- bitsandbytes depends on CUDA kernels. On a node whose compute backend is not `cuda` or `rocm`
  (Apple Silicon, CPU), choosing `4bit-nf4` or `8bit` is blocked at preflight with a
  `bitsandbytes_unavailable` error (as are the 8-bit and `paged_` optimizers); the **Apply**
  button moves the offending fields to `none` and `adamw_torch`.
- How `auto` decides: preflight first estimates the VRAM of bf16 LoRA. If the estimate is **Over
  capacity**, it switches to QLoRA and estimates again with 4-bit; if it is **Tight**, it stays
  with bf16 LoRA (if OOM happens, the automatic retry lowers the batch). If a model is catalogued
  only as quantized (for example Mistral 7B), 4-bit is chosen without looking at the estimate,
  and `none` on a machine without bitsandbytes. The decision is written as an info line at
  preflight (`quantization_auto`, with the estimate and the capacity), and the job record gets
  the chosen value, not `auto`. The preview shows the same decision.
- The quantizations each base model supports are recorded in the catalog. If your choice is not
  available for that model, preflight gives a `quantization_unsupported` error and suggests the
  first option, in the order 4-bit, 8-bit, `none`, that both the model supports and this machine
  can run. If a model is catalogued only for 4-bit/8-bit and the machine has no bitsandbytes,
  no configuration solves it; you need to choose a smaller model.

> **Warning:** When the model is served (inference session, merged safetensors, GGUF), the
> adapter is attached to a **bf16** base. A QLoRA adapter also learns the rounding error of the
> 4-bit base, and on a bf16 base those corrections no longer fit. On the 8 GB reference card
> (RTX 4060, see
> [Test environments](https://github.com/Yaman-yagiz/akort/blob/main/docs/test-environments.md)),
> adapters trained with the same recipe on Qwen2.5 1.5B scored these ROUGE-L values on the gold
> set: QLoRA 1.000 on the 4-bit base, 0.470 on the bf16 base and 0.408 in a vLLM session; bf16
> LoRA 1.000 on all three paths. 8-bit LoRA landed in between (0.951 on bf16). This is why the
> default is `auto`.

When to change it: in most cases, leave `auto`. If you want QLoRA even though memory is
enough (for example for a larger batch or context), choose `4bit-nf4` by hand; evaluation then
measures with the served bf16 base, and the result may come out lower than on the 4-bit base.
On the same reference card, bf16 LoRA on the 1.5B model was also faster than QLoRA (96 s instead
of 116 s): unpacking 4-bit weights for every computation takes time too.

> **Technical detail:** Outside CUDA the model is loaded in fp32, but the analytic VRAM formula
> still assumes 2 bytes per parameter for `none` (unless the model's memory profile overrides
> it). On those machines, read the weights' share as a lower bound. For the details of Apple
> Silicon's unified memory, see [Hardware, memory and capacity](/app/docs/donanim).

### 4-bit compute dtype (`bnb_4bit_compute_dtype`) and double quantization (`bnb_4bit_use_double_quant`)

**4-bit compute dtype:** the precision used when the 4-bit weights are unpacked for matrix
multiplication. General knowledge: `bfloat16`, with its wide exponent range, tolerates the
outlier activations seen in transformers; `float16` carries more mantissa but has a narrow
range and can overflow. Leave it at `bfloat16` except on old cards without bf16 support.

**Double quantization:** also quantizes the per-block quantization constants. General
knowledge: it saves about 0.4 bits per parameter with a negligible effect on quality; there is
no strong reason to turn it off.

> **Note:** These two fields have an effect only with `4bit-nf4` on the Hugging Face backend.
> On the Unsloth path, 4-bit loading uses Unsloth's own settings, and these two fields are not
> used.

### Optimizer (`optim`)

What it does: chooses the algorithm that turns gradients into weight updates, and the precision
of its state. The value goes directly to `TrainingArguments(optim)`.

| Value                        | State memory (in the VRAM formula, per trained parameter) | Needs               | Note                                                                           |
| ---------------------------- | --------------------------------------------------------- | ------------------- | ------------------------------------------------------------------------------ |
| `paged_adamw_8bit` (default) | 2 bytes                                                   | bitsandbytes (CUDA) | Adam's moments in 8-bit; the state is paged out under memory pressure          |
| `adamw_8bit`                 | 2 bytes                                                   | bitsandbytes (CUDA) | No paging                                                                      |
| `adamw_torch`                | 8 bytes                                                   | —                   | fp32 moments; the default on a machine without bitsandbytes                    |
| `adafactor`                  | 4 bytes                                                   | —                   | Saves memory by factorizing the second moment; converges differently from Adam |

Effect: with LoRA few parameters are trained, so the optimizer choice usually changes total
memory by hundreds of MB; the big items are the base weights and the activations. With the
platform's formula: on a 7B-class model (hidden size 4096, 32 layers), `attention+mlp` with
r = 16 comes to about 40 million trained parameters, and the difference between `adamw_torch`
and an 8-bit optimizer is about 230 MB.

When to change it: on CUDA, leave the default. On a machine without bitsandbytes, the platform
already chooses `adamw_torch`.

### Training backend (`training_backend`)

What it does: chooses the engine that loads the base model and builds the LoRA layers:
**Hugging Face (Transformers + PEFT)**, or **Unsloth**, which speeds up LoRA/QLoRA training on
NVIDIA GPUs with its own kernels.

| Value     | Name in the interface                      | Behavior                                                                                                     |
| --------- | ------------------------------------------ | ------------------------------------------------------------------------------------------------------------ |
| `auto`    | **auto (Unsloth on NVIDIA when possible)** | Unsloth if all the conditions below hold, Hugging Face otherwise; the reasons are shown as info at preflight |
| `hf`      | **Hugging Face (Transformers + PEFT)**     | Always Hugging Face                                                                                          |
| `unsloth` | **Unsloth (NVIDIA only)**                  | If any condition fails, the job is not queued                                                                |

For Unsloth to be chosen:

1. The compute provider must be the container one (`local-docker`). The macOS host worker does
   not meet this condition; `auto` quietly chooses Hugging Face.
2. The node that will take the job must be known, and its compute backend must be `cuda`.
3. The GPU's compute capability must be 7.0 (Volta) or later.
4. The Unsloth image must be on the node (`make build-training-unsloth`).
5. **Quantization** must be `4bit-nf4` or `none`; choosing `8bit` together with `unsloth` is
   refused.
6. The base model's architecture must be one of `llama`, `mistral`, `qwen2`, `qwen3`, `gemma`,
   `gemma2`, `gemma3_text`, `phi3`, `cohere`.

What stays the same: the tokenizer, data handling and loss mask, the Trainer, metrics,
checkpoints, early stopping, generation samples, and the PEFT format of the saved adapter are
the same on both backends; evaluation and export work the same way. Only the loading of the
model and the building of the LoRA layers change. Unsloth loads the catalog model by its full
name; it is not redirected to Unsloth's own pre-quantized repositories. The only default that
depends on the backend is **LoRA dropout**: left empty, it becomes 0 on Unsloth and 0.05 on
Hugging Face.

On the summary card: the **Training backend** row shows what `auto` resolved to for this job,
and the decision is also written to the job record. When Unsloth is chosen, the VRAM estimate
uses Unsloth's own formula, and the card also shows an **Estimated host RAM (Unsloth)** row (see
[VRAM estimate](#vram-estimate)). With long contexts, Unsloth's limit is usually host RAM, not
the GPU.

## LLM settings

Template: **LLM SFT (QLoRA/LoRA)**, `llm-sft-lora`.

| Name in the interface            | Field                       | Default            | Allowed range                                     |
| -------------------------------- | --------------------------- | ------------------ | ------------------------------------------------- |
| **Dataset format**               | `dataset_format`            | from the dataset   | `instruction`, `messages`, `sharegpt`             |
| **Max sequence length (tokens)** | `max_seq_length`            | 1024               | 128–1,048,576                                     |
| **Train on completions only**    | `train_on_completions_only` | on                 | on / off                                          |
| **Pack samples**                 | `packing`                   | off                | on / off                                          |
| **System prompt**                | `system_prompt`             | empty              | at most 4000 characters                           |
| **Chat template source**         | `chat_template_source`      | `base_model`       | `base_model`, `custom`                            |
| **Custom chat template**         | `custom_chat_template`      | empty              | at most 8000 characters                           |
| **Pad token** / **EOS token**    | `pad_token` / `eos_token`   | empty              | at most 64 characters                             |
| **Padding side**                 | `padding_side`              | `right`            | `right`, `left`                                   |
| **NEFTune noise**                | `neftune_noise_alpha`       | empty (off)        | 0–20                                              |
| **Sample every (steps)**         | `sample_every_n_steps`      | 100                | 0–10,000 (0 = off)                                |
| **Sample length (tokens)**       | `sample_max_new_tokens`     | 128                | 16–1024                                           |
| **Sample temperature**           | `sample_temperature`        | 0.7                | 0–2                                               |
| **Sample prompts**               | `sample_prompts`            | 3 built-in prompts | no limit on lines; at least 1 when sampling is on |

### Dataset format (`dataset_format`) and system prompt (`system_prompt`)

The **Dataset format** comes from the dataset's recorded format, and that is the only source of
truth. If you send a different value through the API, preflight gives a
`dataset_format_config_mismatch` error; the **Apply** button writes the dataset's format. If the
two values still differ, the container stops with an error rather than reading the lines
wrongly.

Lines are turned into chat messages like this:

- `instruction`: [system prompt, if any] → user: `instruction` (with `input` appended after a
  blank line, if present) → assistant: `output`. If the line has its own `system` field (it can
  be mapped in an import), it takes precedence over the template's **System prompt**, like an
  inline system message in the `messages` format. Training and the tokenization preview use the
  same rule.
- `messages` and `sharegpt`: the messages are taken in order; ShareGPT roles are mapped
  (`human` → `user`, `gpt` → `assistant`, `function`/`tool` → `tool`). The **System prompt** is
  added at the start only if the conversation has no system message at all.

The **System prompt** is also used in the periodic generation samples.

Common mistake: training the model with one system prompt and using a different one (or none)
at inference. The model works best with the context it saw in training; see
[Inference sessions](/app/docs/cikarim).

### Instruction-retention mix (`instruction_mix`)

A model trained for many epochs on single-pattern domain data can forget to follow language and
format instructions (_catastrophic forgetting_). A measured example: Qwen2.5 1.5B, trained for 3
epochs on 11,143 Turkish legal question-answer pairs, did not follow the instruction _"Answer in
English."_, neither in the system prompt nor inside the message. The base model followed the
instruction in the message.

The **Instruction-retention mix** panel prevents this by mixing general instruction examples into
the domain data:

| Field                                   | Default | Range                                                                     | Meaning                                                  |
| --------------------------------------- | ------- | ------------------------------------------------------------------------- | -------------------------------------------------------- |
| **General instruction dataset**         | off     | a validated version in the `instruction`, `messages` or `sharegpt` format | The examples to mix in. Only the **train** split is used |
| **Mix ratio** (`instruction_mix_ratio`) | 0.15    | 0.01 – 0.5                                                                | The share of general examples in the training set        |

- How many examples: the number of general examples is
  `round(domain examples × ratio / (1 − ratio))`. If the dataset does not have that many, all of
  them are taken and preflight warns with `instruction_mix_small`. Sampling and shuffling use the
  training seed (`seed`); the same settings give the same set.
- The general examples are not changed: each keeps its own format and system prompt; the
  template's **System prompt** is applied only to the domain data. The variety you want to keep,
  different answers to different system prompts, is therefore not lost.
- The measurement is not affected: the validation loss is measured only on the validation split
  of the domain data.
- Lineage: the mix dataset is one of the training run's sources. Once used in a run, it cannot be
  deleted, in the same way as the training dataset.
- Warning without a mix: when training with 3 or more epochs and 5,000 or more examples without a
  mix, preflight gives an `instruction_forgetting_risk` warning. If the
  [Instruction-following guard](#instruction-following-guard-instruction-guard) is in `stop`
  mode, no warning is given: forgetting is measured during the run and training is stopped.

#### Measured result: which mix did not help

The same legal training (Qwen2.5 1.5B, LoRA r16, 3 epochs, same seed) was run twice; the only
difference was a 15% mix. The mix was the first 4,000 rows of `Open-Orca/OpenOrca` (English, with
system prompts). The instruction probe has 12 probes. ROUGE-L is the normalized value on 200 test
questions. These runs were made on the Apple Silicon test machine (see
[Test environments](https://github.com/Yaman-yagiz/akort/blob/main/docs/test-environments.md)).

| Model                                          | Instruction probe | Validation loss (final) | ROUGE-L, with RAG | ROUGE-L, closed book |
| ---------------------------------------------- | ----------------- | ----------------------- | ----------------- | -------------------- |
| Base (untrained)                               | 5/12              | —                       | 0.301             | 0.107                |
| No mix                                         | 0/12              | 1.0666                  | 0.309             | 0.243                |
| 15% OpenOrca mix                               | 1/12              | 1.0628                  | 0.314             | 0.247                |
| 30% OpenOrca mix                               | 2/12              | 1.0600                  | 0.309             | 0.241                |
| 15% Turkish mix (`merve/turkish_instructions`) | 3/12              | 1.0651                  | 0.300             | 0.239                |

No mix hurt domain quality: the ROUGE-L differences are within noise, and the 95% confidence
intervals include zero. No mix brought instruction following back to the base level either. The
Turkish mix with constraints did best: 3/12, and 2/9 in the system prompt. It was the only full
training run that followed instructions in the system prompt. The probe has only 12 questions, so
a difference of one or two probes shows a direction, not a certainty. The broken output the
unmixed model produced when given a system prompt ("Su, 1000000…") disappeared, but the model
still ignored instructions in the system prompt.

The likely cause is a data mismatch. The probe measures Turkish format and length constraints on
Turkish questions ("only items starting with '-'", "at most 10 words"). OpenOrca's system prompts,
however, are almost all a few patterns of English role sentences ("You are an AI assistant…").
About 3% of its examples are in Turkish, and about 2% contain an explicit format constraint. A mix
must contain the behavior you want to keep.

> **Tip:** For the general instruction dataset, look on Hugging Face for instruction and chat data
> in your domain's language; a multilingual set (for example instruction-answer pairs in many
> languages) also protects language instructions. Check the license on the dataset's card. If you
> also want to protect format instructions, add examples that carry system prompts such as
> _"answer as a bulleted list"_ and whose target answers are written in that format. To measure
> the effect, run the **Instruction probe** in a session after training.

### Instruction-following guard (`instruction_guard`)

Where: in the `llm-sft-lora`, `llm-orpo-lora` (ORPO, DPO, KTO) and `llm-continued-pretrain`
templates, with the same fields. On a base model without a chat template (one that is not
instruction-tuned), the guard cannot be turned on; it turns off at the start of training with an
`instruction_guard_unavailable` warning.

What it does: at every check step, it runs the same test as the session's
[Instruction probe](/app/docs/cikarim#instruction-probe) with the current model: 12 language,
format and length instructions, temperature 0, the same rules. The baseline for comparison is
**the base model itself**, with the adapter turned off. A resumed run is therefore compared with
the same baseline.

| Field                                                                      | Default     | Range                    | Meaning                                                                           |
| -------------------------------------------------------------------------- | ----------- | ------------------------ | --------------------------------------------------------------------------------- |
| **Instruction-following guard** (`instruction_guard`)                      | off (`off`) | `off`, `measure`, `stop` | `measure`: measures and records. `stop`: measures, and stops when the score falls |
| **Instruction check interval (steps)** (`instruction_guard_every_n_steps`) | 0           | 0–10,000                 | How often the probe runs. 0: the **Evaluate every (steps)** interval is used      |
| **Allowed instruction drop** (`instruction_guard_max_drop`)                | 2           | 0–11                     | In `stop` mode, the most probes that can be lost compared with the baseline       |

What it records: every measurement goes to the `eval/instruction_pass_rate` metric (probes
passed / 12) and to a log line. The log line counts the measurement, the baseline and the probes
that failed, for example _"Instruction following, step 1500: 1/12 (base 5/12). Failed:
lang-en-system, …"_. The first point is the baseline. On the run page, the metric appears on the
chart. If instruction following drops below the baseline, a warning appears on the page.

The check interval is separate from evaluation: at a check step, the validation loss is not
measured; only the 12 probes run. This way you can measure the validation loss every 500 steps
while checking instruction following every 50.

What happens in `stop` mode: at every check that passes the guard, a copy of the adapter weights
is kept **in memory**. For the LoRA weights of a 1.5B model this is about 74 MB. If the number of
probes passed falls below `baseline − allowed drop`, training stops at that step:

1. The checkpoint of that step is **not saved**, and the validation loss is not measured at that
   step. Hugging Face could otherwise treat a step that was measured but not saved as the "best".
2. At the end of training, the last state that passed the guard is restored: the copy in memory,
   or, if there is none, the last checkpoint that passed the guard. If that step was not saved
   before (because saving is sparse), it is saved as a checkpoint. Its metric is the end-of-training
   validation loss of the restored model. The version and the session open from this checkpoint.
3. If early stopping is also on, Hugging Face loads the best of the saved checkpoints. All of
   them are checkpoints that passed the guard.
4. If the score dropped at the very first check, there is no good state to return to. That step
   is saved even if it is not a save step, so that a model remains. If there is a validation
   split, it is evaluated before saving, which gives the checkpoint its metric. An
   `instruction_guard_no_good_checkpoint` warning is written to the log.

In `stop` mode, if the checkpoint interval is not a multiple of the check interval, it is set
equal to the check interval. If early stopping is on too, it is set to a common multiple of the
evaluation interval and the check interval. This way every saved checkpoint is a check step that
passed the guard.

Cost: every check generates 12 answers (at most 256 tokens each). On the Apple Silicon test
machine (M5 Pro, see
[Test environments](https://github.com/Yaman-yagiz/akort/blob/main/docs/test-environments.md)),
this took about 40 seconds with a 1.5B model. Taking the copy in memory takes a negligible time.
The check does not change the training's random number stream.

Precondition: **Instruction check interval (steps)** and **Evaluate every (steps)** cannot both
be 0; the schema refuses the configuration.

Measured result (SFT with Turkish legal data, Qwen2.5 1.5B, Apple Silicon test machine):
instruction following collapsed within the first 100 steps of training. That is about 800
examples; the learning rate was still in its warmup phase at that point.

| Check / evaluation / save interval | What happened                                                                                                                                                                                                                                                           |
| ---------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 500 / 500 / 500                    | 0/12 at the first check (step 500). There was no good state to return to; that step was saved and the warning written                                                                                                                                                   |
| 50 / 50 / 50                       | 3/12 at step 50, 0/12 at step 100. Training stopped and step 50 was restored; 4/12 in a session (baseline 5/12). 100 steps took 8.7 minutes                                                                                                                             |
| 50 / 500 / 500                     | The same result: step 50 was restored from memory and saved as a checkpoint. The validation loss (1.7312) and all 12 of the 12 answers in the session were the same as in the previous row. 100 steps took 5.5 minutes; the validation loss was not measured at step 50 |

With RAG, the step-50 model answered at the same level as the fully trained model (ROUGE-L 0.312
against 0.309). Closed book, it fell behind (0.210 against 0.243). With this data, no checkpoint
was found that kept both instruction following and closed-book domain knowledge.

When you use `stop` mode: the collapse can be early, so keep the **Instruction check interval
(steps)** small (for example 50). Leave the evaluation and checkpoint intervals at their usual
values. If you only want to see the curve, use `measure` mode.

Limits: the measurement during training can differ from the session's probe by one or two probes.
In this experiment the same base model scored 4/12 in training and 5/12 in a session: during
training the model is loaded with a different data type (fp32 on Apple Silicon), while the session
uses bf16. The guard always compares with its own baseline, under the same conditions. The probe
has only 12 questions. The number passed can move by one or two probes with small weight changes;
that is why the default allowed drop is 2. The guard measures instruction following, not domain
quality. A stopped model has seen less domain data than the model at the end of an unmixed run;
compare the two with an end-to-end evaluation. The copy in memory is taken only for adapter (LoRA)
training; for a model without an adapter, the last checkpoint that passed the guard is used.

### Max sequence length (`max_seq_length`)

What it does: the token budget per example. In all three LLM templates the schema's upper bound
is 1,048,576; the real limit is set by the model's context and by memory. For a value longer than
the model's context, preflight gives a `seq_exceeds_model_context` warning.

How the platform applies it (SFT): the whole conversation is turned into text with the chat
template and tokenized, then cut **from the right** at `max_seq_length`; the inputs and the labels
are shortened together. As a result, in a long example the end of the answer is lost, including
the token that marks the end of the turn. If the prompt itself exceeds the limit, no token of the
example is left in the loss.

Examples whose answer is cut off entirely: with **Train on completions only** on, an example whose
prompt fills the limit has a loss of 0/0, which gives NaN; with batch 1, one such example makes
the gradient NaN and breaks the LoRA weights for good. So the training script **leaves these
examples out** of the dataset and writes their number to the log (_"In … examples the prompt fills
the max_seq_length (…) limit and no answer token is left; these examples were removed."_). If
**more than half** of the training split is like this, training stops before it starts with
`data_error`: the setting or the data is wrong.

> **Warning:** The most common cause is mapping a field that makes the prompt long (for example a
> long context text) to `input`. A real example: in a Turkish law dataset, mapping the law text to
> `input` made the median prompt 2,338 tokens; at a limit of 1024 tokens, the answer was cut off
> entirely in 81% of the examples. If the context is needed for the model to find the answer, use
> [RAG](/app/docs/rag) instead of putting the long text in the prompt.

What you see in the preview: the **Tokenization and label-mask preview** shows the **Will be
truncated** mark on every example, the **Token length distribution** for the dataset's first
2,000 rows (min, p50, p90, p95, max), and the share of examples **Over max_seq_length**. If more
than 10% of the examples exceed the limit, a `many_truncated_samples` warning appears; for an
example with no token in the loss, a `no_loss_tokens` warning. A separate box also says how many of
the inspected rows would have their whole answer cut off; if this share is above 50%, the job is not
queued even if the preview is approved.

Memory: activation and logit memory grow with the sequence length. When the VRAM estimate is
tight, preflight suggests lowering the value: to 512 if it is above 1024, to about three quarters
(at least 256) if it is between 513 and 1024; at 512 and below this suggestion does not appear.

How to choose: a value a little above the p95 in the preview is usually a good start. In SFT,
padding goes only up to the longest example in a batch, so a limit much larger than your data does
not waste computation; but the VRAM estimate and the reported tokens/s assume every sequence is
filled up to the limit.

Common mistake: cutting below the real length of the data. Answers get shorter without any
notice, and the model learns to stop halfway through an answer.

### Train on completions only (`train_on_completions_only`)

What it does: leaves the prompt tokens (system and user) out of the loss; only the assistant's
answers are learned. On by default.

How the platform applies it: for every assistant message, two texts are produced: the
conversation up to that message plus the "assistant starts" marker
(`add_generation_prompt=True`), and the conversation including that message. The range between
their token lengths enters the loss. In multi-turn conversations, all assistant turns are learned.
If the chat template adds an end-of-turn token after the answer, that token enters the loss too;
this is how the model learns where to end its answer. The preview and training use the same
logic.

If you turn it off: all tokens, including the system prompt and user messages, enter the loss.
General knowledge: the model also learns to produce user questions; capacity is spent on this, and
loss values can no longer be compared between the two settings.

Platform rule: it cannot be on together with **Pack samples**.

### Pack samples (`packing`)

What it does: instead of padding short examples one by one, joins them and cuts them into
full-length blocks. Off by default in SFT.

How the platform applies it: every example is tokenized (and cut at `max_seq_length`), they are
appended to a single stream with an EOS token between them, and the stream is cut into blocks of
`max_seq_length`. The remaining tokens that cannot fill a last block are dropped. The labels are
the same as the inputs, so everything enters the loss; that is why **Train on completions only**
must be off. The attention mask is one across the whole block: examples in the same block can see
each other, and there is no separate mask at document boundaries. If the total number of tokens
does not fill even one block, training stops with a data error.

When: for throughput, when there are many short examples and you accept that the prompts are
learned too. General knowledge: on instruction data, the benefit of learning only from answers
usually outweighs the speed gain of packing; leave it off for SFT.

> **Note:** **Estimated steps** at preflight is computed from the number of rows; with packing on,
> the real number of steps depends on the number of blocks.

### Chat template and token settings

**Chat template source** (`chat_template_source`):

- `base_model` (default): the chat template in the base model's tokenizer.
- `custom`: the **Custom chat template** (Jinja) is used; with this option the field is
  required. The custom template is used in data handling, in the generation samples, and in the
  tokenizer saved with the model, so inference sees the same format.

The `dataset` value that may appear in old configurations no longer exists: a dataset could not
carry its own template, so it gave the same result as `base_model`. That value is read as
`base_model`.

If the base model has no chat template, the preview gives a `missing_chat_template` error; you need
to choose `custom` and enter a template.

**Pad token:** if left empty, the tokenizer's own pad token is used; if it has none, the EOS token
is used for padding and the preview shows the `pad_token_defaulted` warning. In SFT, the labels of
padding positions are kept out of the loss, so this is safe.

**EOS token:** changes the tokenizer's end-of-sequence token. Touch it only if the tokenizer's
value is wrong; a value that does not match the chat template's own end token can stop the model
from learning to stop (general knowledge).

**Padding side:** `right` by default. Training with batch 1 creates no padding, so it has no
effect then. General knowledge: left padding matters more in batched generation.

### NEFTune noise (`neftune_noise_alpha`)

What it does: adds small, uniformly distributed noise to the output of the embedding layer during
training (NEFTune). The value goes to `TrainingArguments(neftune_noise_alpha)`; when it is empty or
0, no noise is added. It has no effect at inference.

General knowledge: it acts like a regularizer; it has been reported to improve the fluency and
variety of answers on small instruction sets. Typical values are 5–10; very high values can harm
factual accuracy. On the platform it exists only in the SFT template.

### Generation samples (`sample_every_n_steps`, `sample_max_new_tokens`, `sample_temperature`)

What it does: while training runs, every **Sample every (steps)** steps, it generates answers from
the model for a few prompts; the results appear step by step on the **Generation samples** tab of
the run page. The loss is a number; where the model's style is heading shows in its output.

How the platform applies it: each prompt is formatted as [system prompt, if any] + user message
with the chat template used in training (`add_generation_prompt=True`), and at most **Sample
length (tokens)** tokens are generated. If the **Sample temperature** is 0, greedy (deterministic)
generation is used; above 0, sampling with that temperature. The random state is saved before
generation and restored afterward, so sampling does not change the training itself.

Prompts: **Sample prompts** (`sample_prompts`) is in the advanced settings, one prompt per line.
By default SFT generates samples with three built-in English cybersecurity prompts; you can write
prompts in your own domain and language. While sampling is on, the prompt list cannot be empty.

Cost: every sampling round means extra generation equal to the number of prompts × the generation
length; in short runs, a larger interval, or 0, shortens the total time.

> **Tip:** If you are going to compare steps, set the **Sample temperature** to 0. At 0.7 two
> answers from the same model can differ too, and you cannot tell whether a change came from
> training or from chance.

## Preference tuning settings

Template: **LLM Preference Optimization (ORPO / DPO / KTO)**, `llm-orpo-lora`. The data is in the
`preference` format: each line has `prompt`, `chosen` (the preferred answer) and `rejected` (the
rejected answer); an optional line-level `system` field takes precedence over the **System
prompt**.

| Name in the interface              | Field                      | Default      | Allowed range          |
| ---------------------------------- | -------------------------- | ------------ | ---------------------- |
| **Method**                         | `method`                   | `orpo`       | `orpo`, `dpo`, `kto`   |
| **Beta (preference weight)**       | `beta`                     | 0.1          | 0.001–1.0              |
| **Precompute reference log-probs** | `precompute_ref_log_probs` | on           | on / off               |
| **Label smoothing**                | `label_smoothing`          | 0.0          | 0–0.5                  |
| **Max sequence length (tokens)**   | `max_seq_length`           | 1024         | 128–1,048,576          |
| **Chat template source**           | `chat_template_source`     | `base_model` | `base_model`, `custom` |
| **Sample every (steps)**           | `sample_every_n_steps`     | 0 (off)      | 0–10,000               |

Differences in the core settings: **Learning rate** 5e-6 (1e-7–1e-3), **Epochs** 1 (0.1–10).

How the data is handled: if the tokenizer (or a custom template) has a chat template, the lines are
given as messages and the prompt is formatted with the template. If there is no template, the
prompt and the answers are used as plain text, the system text is added at the start of the
prompt, and the run writes a `chat_template_missing` warning. The prompt is always outside the
loss; the loss is computed only over the answers. The padding side is always `left` in this
template.

### Method (`method`)

- **`orpo`** (default): needs no reference model. General knowledge: ORPO adds, to the usual SFT
  loss on the preferred answer, a term that pushes the odds of the preferred answer above those of
  the rejected one; in a single stage it teaches both the format and the preference. If you want
  preference training without a reference, this is the method.
- **`dpo`**: general knowledge: it widens the gap between the log-probabilities the model gives to
  the preferred and the rejected answer, relative to a reference model's gap. The reference is the
  same base model with the adapter turned off; no separate second model is loaded. TRL 1.x removed
  reference-free DPO. If you send a configuration that carries the reference-free DPO setting
  (`reference_free`), preflight says so and the job runs with the reference; for preference
  training without a reference, choose ORPO.
- **`kto`**: works with single "desirable / undesirable" labels instead of pairs. The platform
  turns every preference pair into two examples: (prompt, preferred, desirable) and (prompt,
  rejected, undesirable). **Batch size per device** must be at least 2; KTO's KL term is computed
  against the other examples in the batch.

> **Note:** In KTO every pair becomes two examples, so the real number of steps is about
> twice the **Estimated steps** at preflight.

### Beta (`beta`)

What it does: in ORPO, the weight of the odds-ratio term relative to the SFT loss. In DPO and KTO,
the "temperature" of the implicit reward.

General knowledge:

- In ORPO, a larger beta makes the preference term heavier: the model moves away from the rejected
  answer more sharply, but the risk of losing fluency grows. A smaller beta keeps the model close
  to its SFT behavior.
- In DPO, beta controls how far the model can move from the reference: a large beta keeps the
  model closer to the reference, and a small beta allows larger departures.
- For both families, 0.1 is a common starting value (the platform default).

### Reference settings (`precompute_ref_log_probs`, `label_smoothing`)

- **Precompute reference log-probs:** DPO only; the reference's log-probabilities are computed in
  one pass before training, so the training loop does not need an extra forward pass for the
  reference.
- **Label smoothing:** passed only to DPO; it has no effect in ORPO and KTO. General knowledge: it
  gives a more cautious DPO loss that assumes some of the preference labels may be wrong; if your
  labels are noisy, around 0.1 is worth trying.

### Length (`max_seq_length`)

**Max sequence length (tokens)** is the total budget for the prompt and the answer (`max_length`
in TRL). TRL trims an example that exceeds the budget from the end: the prompt is kept and the end
of the answer is cut. If your prompts are long, raise this value; otherwise much of the answer is
left out of the loss. TRL 1.x does not take a separate prompt budget (`max_prompt_length`); for a
configuration that carries this field, preflight gives an info note.

Memory (general knowledge): TRL's preference trainers process both the preferred and the rejected
answer for every prompt; compared with an SFT example of the same length, activation memory grows
noticeably. The platform's VRAM formula does not model this difference separately; read the
estimate for this template as optimistic.

### Other differences

- **Chat template source** offers only the `base_model` and `custom` options.
- Generation samples are off by default and the prompt list is empty. If you turn sampling on,
  write at least one prompt in **Sample prompts**; with an empty list the configuration is refused.
  In the preference template the list takes at most 20 prompts (SFT has no such limit).
- At the end of training, the method and beta used are written next to the adapter as
  `preference_method.json`.

## Continued pretraining settings

Template: **LLM Continued Pre-training (CPT)**, `llm-continued-pretrain`. The data is in the
`raw-text` format: the `text` field of each line is a document. No chat template is used and
**all tokens enter the loss**; the preview says so with the `all_tokens_in_loss` warning.

| Name in the interface            | Field              | Default | Allowed range |
| -------------------------------- | ------------------ | ------- | ------------- |
| **Max sequence length (tokens)** | `max_seq_length`   | 1024    | 128–1,048,576 |
| **Pack samples**                 | `packing`          | on      | on / off      |
| **Append EOS to documents**      | `append_eos`       | on      | on / off      |
| **Train embeddings**             | `train_embeddings` | off     | on / off      |

Differences in the core settings: **Learning rate** 1e-4 (1e-7–1e-3), **Epochs** 1 (0.1–10),
**Warmup ratio** 0.02.

### Pack samples (`packing`) in continued pretraining

When it is on (the default): all documents are tokenized, an EOS is added at the end of each (if
that setting is on), they are joined into a single stream and cut into blocks of `max_seq_length`.
The remaining tokens that cannot fill a last block are dropped. No padding is created at all; the
GPU works with full blocks at every step. Continued pretraining has no loss mask anyway, so
packing is safe.

When it is off: every document is a separate example and is cut at `max_seq_length`.

> **Warning:** With packing off, the rest of every document longer than `max_seq_length` **never
> enters** training. If you have long documents, leave packing on.

Preview: with packing on, the lengths in the preview are per document, not per block, so the
truncation warnings may not apply (the `packing_enabled` warning). **Estimated steps** at
preflight is computed from the number of documents; the real number of steps depends on the
number of blocks.

> **Warning:** Packing is applied to the validation split too. If the validation split's total
> number of tokens does not fill a single block, no evaluation happens; if early stopping is on,
> training stops as it starts.

### Append EOS to documents (`append_eos`)

What it does: appends the end-of-sequence token to the end of every document. The labels are built
from the attention mask, not from the pad id, so the appended EOS enters the loss too, even when
the pad token is the same as EOS.

If you turn it off: packed documents run into each other and the model does not learn where a
document ends; as general knowledge, its outputs then tend to go on without stopping.

### Train embeddings (`train_embeddings`)

What it does: trains the `embed_tokens` and `lm_head` layers in full together with the adapter
(these two are added to `modules_to_save`; modules you wrote there are kept too).

When (general knowledge): when your domain has many terms the base tokenizer splits badly and the
model needs to learn their representations. Full parameter memory and optimizer state are spent
on these two large matrices, and the risk of forgetting grows. It is not worth it for adapting
style.

### Measuring continued pretraining

At the end of training, if there is a validation split, `eval/perplexity = exp(eval_loss)` is
computed once and becomes the template's primary metric. General knowledge: continued pretraining
can wear down instruction following; after CPT on an instruction-tuned (instruct) model, SFT is
usually needed again.

## Validation rules

Values outside their range and combinations that contradict each other are refused when the
template configuration is validated. In that case the form gets no preflight result and **Queue
run** is not enabled; generating a preview, or sending the job through the API, returns the error
"The configuration for the … template is not valid." (`template_config_invalid`). Use this table
to find the reason:

| Rule                                                                       | Templates                          | Fix                                                           |
| -------------------------------------------------------------------------- | ---------------------------------- | ------------------------------------------------------------- |
| **LoRA alpha** smaller than **LoRA rank (r)**                              | templates that use LoRA            | Make alpha at least as large as the rank                      |
| **Adapter layers** is `custom` but `target_modules` is empty               | templates that use LoRA            | Choose a preset, or write module names in **Target modules**  |
| **Learning-rate schedule** is `constant` and **Warmup ratio** is above 0   | all templates with the core fields | Choose `constant_with_warmup`, or set the warmup to 0         |
| **Early stopping patience** above 0 and **Evaluate every (steps)** is 0    | all templates with the core fields | Give an evaluation interval, or set the patience to 0         |
| **Pack samples** and **Train on completions only** both on                 | SFT                                | Turn one off                                                  |
| **Chat template source** is `custom` but **Custom chat template** is empty | SFT, preference                    | Enter the template                                            |
| **Sample every (steps)** above 0 but `sample_prompts` is empty             | SFT, preference                    | Write prompts in **Sample prompts**, or set the interval to 0 |
| **Method** is `kto` and **Batch size per device** is below 2               | preference                         | Make the batch at least 2                                     |
| **Training backend** is `unsloth` and **Quantization** is `8bit`           | LLM templates                      | Choose `4bit-nf4` or `none`, or `hf`                          |
| A field name that is not in the schema                                     | all templates (API)                | Fix the field name; an unknown field is not silently ignored  |

A configuration that passes the schema is also checked at preflight. The preflight findings about
parameters:

| Code                                | Severity                                       | What it says                                                                                                           | What **Apply** does                                                                                                                               |
| ----------------------------------- | ---------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| `early_stopping_without_validation` | error                                          | Early stopping is on but the validation split is empty                                                                 | Sets the patience to 0                                                                                                                            |
| `dataset_format_config_mismatch`    | error                                          | The format in the configuration is not the dataset's                                                                   | Writes the dataset's format                                                                                                                       |
| `quantization_unsupported`          | error                                          | The chosen quantization is not available for this base model                                                           | Switches to the first suitable quantization (if any)                                                                                              |
| `bitsandbytes_unavailable`          | error                                          | 4-bit/8-bit, or an 8-bit/paged optimizer, does not run on this machine                                                 | Switches to `none` and `adamw_torch` (if possible)                                                                                                |
| `vram_exceeded`                     | error                                          | The estimated VRAM exceeds the capacity; the job is not queued                                                         | Applies the first suggestion that can be applied                                                                                                  |
| `vram_tight`                        | warning                                        | The estimate is 85% of the capacity or more                                                                            | Applies the first suggestion that can be applied                                                                                                  |
| `soft_vram_limit_exceeded`          | warning                                        | The estimate is above the **VRAM soft limit (MB)**                                                                     | —                                                                                                                                                 |
| `host_ram_exceeded`                 | error                                          | Training's host RAM need exceeds the job container's fixed limit; the job would be stopped for running out of host RAM | On Unsloth, lowers `max_seq_length` to the longest value that fits in host RAM; there is no fix on the Hugging Face path                          |
| `host_ram_tight`                    | warning                                        | Training's host RAM need exceeds the limit computed from the current free memory                                       | On Unsloth, lowers `max_seq_length` to the longest value that fits in host RAM; on the Hugging Face path, close other applications to free memory |
| `seq_exceeds_model_context`         | warning                                        | `max_seq_length` is longer than the context the model was trained with                                                 | Lowers it to the model's context length                                                                                                           |
| `unsloth_*`                         | error if `unsloth` is chosen, info with `auto` | Why Unsloth cannot be used for this job                                                                                | If `unsloth` was chosen explicitly and the reason is quantization, switches to `4bit-nf4`; info notes have no button                              |

## Guardrails that come with the form

Around the parameters, the platform helps in several ways: it picks defaults that suit the
machine, estimates the steps, memory and time before you queue, explains why it refuses a
combination of settings (for example a quantization the machine cannot run, or a template that
does not accept the dataset's format), and retries once with a smaller configuration when memory
runs out.

### Where the defaults come from

1. Every template's schema carries its own defaults. For the LLM templates, quantization is
   `auto` (preflight picks bf16 LoRA or QLoRA from the memory estimate) and the optimizer is
   `paged_adamw_8bit`.
2. If the node that will take the job has no bitsandbytes (its compute backend is not `cuda` or
   `rocm`; for example Apple Silicon or CPU), the server corrects these two defaults for the node:
   **Quantization** `none`, **Optimizer** `adamw_torch`, that is, bf16 LoRA. The form says so in
   an info box: "This machine is … (…): no bitsandbytes. Defaults were adjusted for it: …".
3. Requests that come through the API with missing fields get the same node defaults; the same
   request runs with the same configuration from the form and from the API.
4. A value you send explicitly is never changed silently. If it does not fit, preflight shows an
   error and a suggested fix; applying it is your click.
5. If the node is not known yet, no default is changed.
6. When you open a new run by cloning a run (the `/app/runs/new?from=...` link; for example from a
   failed run's error card), the form opens with that run's configuration written over the
   defaults.

### Effective batch and step estimate

**Estimated steps** on the summary card:

```
effective batch = per_device_batch_size × gradient_accumulation_steps
estimated steps = ⌈training rows ÷ effective batch⌉ × num_epochs   (at most max_steps if it is set)
```

Training rows are only the **train** split of the dataset version; validation and test are not
included. The estimate is based on the number of rows: with packing, the real number of steps
depends on the number of blocks, and with KTO on twice the number of pairs.

### VRAM estimate

The summary card shows the **Estimated VRAM**, the **Capacity**, a fill bar, the zone (**Safe**,
**Tight**, **Over capacity**), the method (**analytic estimate** or **calibrated by
measurement**), and the **VRAM breakdown** (**Weights**, **Activations**, **Optimizer**,
**Gradients**, **LoRA**, **Overhead**). The zones: below 85% use it is **Safe**, from 85% it is
**Tight** (a warning), and above 100% it is **Over capacity** (the job is not queued).

> **Technical detail:** The analytic formula (`backend/app/services/vram.py`), in MB:
>
> ```
> total       = (weights + lora + gradients + optimizer + activations + overhead) × 1.15
> weights     = parameter_count × bytes_per_param      4bit-nf4: 0.55 · 8bit: 1.05 · none: 2.0
>             + vocab × hidden × (6 − bytes_per_param)  (4/8-bit, Hugging Face: fp32 embedding + bf16 copy)
> lora_params = layers × Σ_module r × (d_in + d_out)    the MLP intermediate size is taken as ≈ 2.7 × hidden
> lora        = lora_params × 2 bytes;  gradients = lora_params × 2 bytes
> optimizer   = lora_params × (paged_adamw_8bit / adamw_8bit: 2 · adafactor: 4 · adamw_torch: 8)
> activations = batch × positions × hidden × 2 × (checkpointing on: layers + k · off: k × layers)
>             + batch × logit_positions × vocab × 12 bytes      (the logit tensor)
>               SFT and continued pretraining on Hugging Face: min(batch × logit_positions, 256) × vocab × 12
>             k = 36 (language model) · 22 (encoder); positions is seq for language models and
>             text encoders, and comes from the input for image, audio and Whisper
> overhead    = 800 MB
> ```
>
> The logit term can dominate for models with a large vocabulary: for a model with a vocabulary
> around 150,000, the full tensor at batch 1 and 1024 tokens is ~1.8 GB. In SFT and continued
> pretraining, the Hugging Face path computes the loss in chunks: `lm_head` runs only on the tokens
> that enter the loss, in chunks of 256, and the peak logit memory stays at ~445 MB
> (`training/common/chunked_loss.py`; the loss and gradients are the same as with the standard
> loss). Preference training (ORPO, DPO, KTO) uses the full tensor with TRL's own loss; there,
> lowering the **Max sequence length (tokens)** has a large effect on VRAM.

**On the Unsloth backend** the formula is different, because Unsloth's gradient checkpointing
(`use_gradient_checkpointing="unsloth"`) keeps the layer boundaries in **host RAM** instead of on
the GPU, and computes the loss in chunks without the full logit tensor. The Hugging Face formula
overestimates Unsloth jobs 4–16 times: the 8 GB reference card (RTX 4060, see
[Test environments](https://github.com/Yaman-yagiz/akort/blob/main/docs/test-environments.md))
can train Qwen3-1.7B at 16,384 tokens, yet with that formula preflight would refuse even 3,072
tokens.

> **Technical detail:** The Unsloth formula (language model LoRA only):
>
> ```
> embedding_params = vocab × hidden × (1 if shared, 2 if not or unknown)
> weights          = (parameter_count − embedding_params) × bytes_per_param + embedding_params × 2   (embedding and output in bf16)
> layer_width      = (parameter_count − embedding_params) ÷ layers ÷ hidden
> activations      = batch × seq × k × layer_width                 (checkpointing on)
>                  + min(batch × seq, 1024) × vocab × 4 bytes       (one chunk of the loss)
>                  k = 3.6 (lora_dropout 0) · 9 (dropout > 0 or unknown)
> host_RAM         = 2,300 MB + layers × 2^⌈log2(batch × seq × hidden × 2 bytes)⌉   (checkpointing on)
> ```
>
> LoRA, gradients, optimizer and overhead are as on Hugging Face; the total is again multiplied by
> 1.15. With checkpointing off, the layers stay on the GPU: the activations follow the Hugging Face
> formula (with the loss chunk instead of the logit term), and host RAM is only 2,300 MB. Whether
> the embedding and the output layer are shared (`tie_word_embeddings`) comes from the model record.
> In an import from Hugging Face it is read from `config.json`; if it is not written there, the
> architecture's default is used.
>
> `lora_dropout` decides memory more than anything else: at 0, Unsloth uses its fused LoRA kernels.
> With dropout above 0 (for example the Hugging Face default of 0.05), the kernels turn off and the
> GPU cost per token rises 2.5–3.6 times. Measured on the 8 GB reference card (RTX 4060):
> Qwen3-1.7B at 16,384 tokens used 3.0 GB with dropout 0 and 5.2 GB with 0.05. A dropout left empty
> is already 0 on Unsloth. If you set it above 0 by hand and the estimate is tight, the first
> suggestion is to set `lora_dropout` to 0. The factors were measured on the same card (batch 1,
> sequences at full length). In 10-step jobs run through the platform, the estimate was 1.5–1.7
> times the peak seen on the card; it never came out below it.
>
> In host RAM, the layer boundaries are kept in one pinned memory buffer per layer. PyTorch rounds
> each buffer up to the next power of 2: with Qwen3-4B, 4,096 and 6,144 tokens hold the same 32 MB
> buffer. The 2.3 GB is the base process itself (torch, Unsloth, compiled kernels, data). Tested
> with platform jobs on the same reference workstation: all four jobs for which preflight gave the
> host RAM warning were stopped for running out of host RAM. The two jobs below the estimate
> completed; the estimate was 4–6% above the real peak.
>
> On the Hugging Face path, the host RAM of language model LoRA training does not depend on the
> context: the process (torch, the CUDA context, the tokenizer, the data in memory), evaluation and
> sampling come to ~2,400 MB (`HF_LLM_HOST_BASE_MB`; measured on the reference workstation with
> Qwen2.5 1.5B: 1,914 MB in 40 steps, 2,344 MB in a full run). The host RAM peaks of runs calibrate
> this estimate too, only ever upward. On a machine with a desktop open, the automatic limit can
> fall below this; preflight then gives a `host_ram_tight` warning.
>
> On unified-memory machines (DGX Spark), the layer boundaries moved to the host are in the same
> memory pool and are added to the activations. On a machine with a discrete GPU, preflight compares
> the host RAM need with the job container's limit (`training_job_memory_limit_mb`). If a fixed
> limit is exceeded, a `host_ram_exceeded` error appears. The automatic limit depends on the free
> memory when the job starts; if it is exceeded, a `host_ram_tight` warning appears. In both cases
> the longest `max_seq_length` that fits in host RAM is suggested as the fix. The **Estimated host
> RAM (Unsloth)** row on the summary card shows this number.

Calibration: when a run completes, its measured peak VRAM is written to the base model's profile
(with the quantization, sequence length, batch and training backend; the last 20 measurements).
The next estimate looks for the measurement made with the same quantization and backend whose
sequence length and batch are closest; the formula is computed again under that measurement's
conditions, and the ratio (limited to 1.0–1.6: a measurement only ever raises the estimate,
because a run's peak depends on the data) is applied to the new estimate. The measurement record
does not hold the template; SFT and preference runs share the same model's profile. On Unsloth,
the job's measured host RAM peak (the container's cgroup) is written to the same record too and
calibrates the host RAM estimate by the same rule: ratio 1.0–1.6, only upward. The suggested
`max_seq_length` that fits is computed from the calibrated estimate.

Capacity: the usable memory computed from the measured memory of the node that will take the job
(a share of the total on unified-memory machines); if the node is not known, the active hardware
profile is used. Details: [Hardware, memory and capacity](/app/docs/donanim).

Suggestions: when the zone is **Tight** or **Over capacity**, the suggestions that can be applied
in this template and on this machine are listed in this order: switch to 4-bit NF4, turn on
gradient checkpointing, lower the batch to 1 and raise accumulation, lower `max_seq_length`,
switch to an 8-bit optimizer, lower `lora_r` to 16. If none can be applied, the suggestion is
"choose a smaller base model". On a machine without bitsandbytes, the 4-bit and 8-bit optimizer
suggestions are not shown.

> **Warning:** The **Apply** button of the batch suggestion in the VRAM gauge's **Suggestions**
> list only sets **Batch size per device** to 1. To keep the effective batch, raise **Gradient
> accumulation steps** by the same factor by hand, or use the **Apply** button of the
> `vram_exceeded` / `vram_tight` row in the preflight list, which changes both together
> (accumulation at most 64).

### Time estimate

**Estimated time** on the summary card comes only from measurement; no theoretical speed is
computed:

1. The last 20 completed, non-demo runs with the same template, the same base model and the same
   GPU model are looked up.
2. The median of their measured average steps per second is taken.
3. If there are runs whose speed-defining settings (`max_seq_length`, `per_device_batch_size`,
   `gradient_accumulation_steps`, `quantization`, `gradient_checkpointing`) are the same as this
   job's, only those are used. Otherwise the speed is scaled by the effective batch ratio, and the
   card says so: "Past runs used different settings; scaled by the effective batch difference."
4. Time outside the steps, such as model loading, tokenization and evaluation, is added as a median
   from past runs; a range is given from the fastest and the slowest run.

If there is no history, no number is made up: the card says **Not measured** and gives the reason
("No completed run with this template + model + hardware yet; the first run will measure it.").

### Automatic downscale after OOM

If training ends because it ran out of memory (exit code 2), the platform queues the job **once**
more with a smaller configuration:

1. If **Batch size per device** is greater than 1, it is halved and **Gradient accumulation
   steps** is raised by the same factor (at most 64); the effective batch is kept.
2. If the batch is already 1 and **Max sequence length (tokens)** is 256 or more, it is lowered to
   about three quarters (rounded to a multiple of 8, at least 128).
3. The new job is created with "(auto-downscaled)" added to its name and the `auto-downscaled`
   tag; its starting point (the checkpoint it resumes, or the previous version) is kept. In the
   [Training](/app/runs) list the new job shows the **Auto-downscale applied** badge; the page of
   the run that ran out of memory shows a warning with the same title. To see which value changed,
   put the two runs side by side with **Parameter differences** on the
   [compare](/app/runs/compare) page.
4. If the retry itself runs out of memory, it is not tried again.

If memory ran out **while the model was loading** (before the first step), the batch and the
sequence length do not make loading smaller. In that case the retry only turns quantization on:
`quantization` `none` becomes `4bit-nf4`, and the other settings are kept. If the model is already
quantized, or the node does not support 4-bit, no retry is opened; choose a smaller model. An
example: on the DGX Spark used for testing (see
[Test environments](https://github.com/Yaman-yagiz/akort/blob/main/docs/test-environments.md)),
with a 12 GB CUDA ceiling, memory ran out while a 7B model was loading in bf16; in that situation,
shortening the sequence length would only repeat the same error.

> **Warning:** The platform's default batch is already 1, so the automatic downscale usually
> shortens the **Max sequence length (tokens)**. That means more examples get cut. Before you
> interpret the results of a retried job, check in the preview that the new length is enough for
> your data.

## Practical recipes

Each recipe says first what to look at, then which parameter to touch, how, and why. The numbers
in the suggestions are general knowledge; confirm them on your own data with a sweep
([Hyperparameter sweeps](/app/docs/taramalar)).

### Adapting an LLM to a domain with a few hundred examples

1. Make sure there is a validation split. Evaluation and early stopping depend on it. Even with a
   few hundred rows, a few dozen validation examples make the curve meaningful.
2. Start with a small model. The loop gets faster; once the settings are right, move to the large
   model.
3. Read the preview. Check that only the answers enter the loss and that examples are not cut; set
   **Max sequence length (tokens)** a little above p95.
4. Settings:

| Field                              | Suggestion                                       | Why                                                                                |
| ---------------------------------- | ------------------------------------------------ | ---------------------------------------------------------------------------------- |
| **Epochs**                         | 3 (default)                                      | With little data the model needs a few passes; more is memorizing                  |
| **Learning rate**                  | 2e-4 (default)                                   | The middle of the typical range for LoRA                                           |
| **LoRA rank (r)** / **LoRA alpha** | 16 / 32 or 8 / 16                                | Little data does not justify a large capacity                                      |
| **LoRA dropout**                   | 0.05–0.1                                         | Cheap regularization against memorizing                                            |
| **Evaluate every (steps)**         | 10                                               | To see the shape of the curve in a short run                                       |
| **Save checkpoint every (steps)**  | 10 or 20                                         | A multiple of the evaluation interval, so every checkpoint has its own measurement |
| **Early stopping patience**        | 2–3                                              | Stop once the validation loss starts to rise                                       |
| **Warmup ratio**                   | 0.1 (if there are fewer than 100 steps in total) | A real warmup of a few steps                                                       |

5. Work out the number of steps. For example, with 320 training rows and an effective batch of 8,
   an epoch is 40 steps, and three epochs are 120. Compare this number with **Estimated steps**.
6. Look at the samples. Write prompts from your own domain in **Sample prompts** (the defaults are
   about cybersecurity), and set the **Sample temperature** to 0.
7. Evaluate. The validation loss on its own does not tell you the quality; see
   [Evaluation](/app/docs/degerlendirme).

### The loss does not go down

1. Rule out the data first. If the preview shows the `no_loss_tokens`, `empty_content` or
   `uniform_token_length` warnings, the problem is the data, not the parameters: the field names do
   not match the format, or the answers are being cut.
2. Is the loss low and flat from the start? The model may already know this task, or the answers
   are very short and easy. Look at the generation samples; if they are fine, training may not be
   needed.
3. Look at the learning-rate curve. Does the rate really reach its peak? If the warmup is too long,
   most of the run passes at a low rate.
4. Is the learning rate too low? In SFT, 1e-5 and below is often not enough for LoRA; try
   1e-4–2e-4. The intuition: the adapter starts from zero and cannot reach a meaningful size with
   tiny steps.
5. Are there enough steps? On small data, a large effective batch leaves very few steps per epoch;
   lower the accumulation or raise the epochs.
6. Is the capacity enough? Try `attention+mlp` instead of `attention`, or rank 32.
7. Does the loss jump, or turn NaN? That is the opposite case: lower the learning rate, set the
   **Gradient clipping norm** to 0.5, and on CUDA make sure **bf16 compute** is on.

### Validation loss is rising (overfitting)

The run page notices this itself: if, after its best value, the validation loss fails to improve
for at least two evaluations in a row, is at least 0.5% worse than the best, and the training loss
fell over the same period, a **Sign of overfitting** warning appears. The warning shows while the
run is still going, too. A one-off rise does not produce a warning: in a real SFT run with Turkish
legal data (on the Apple Silicon test machine, see
[Test environments](https://github.com/Yaman-yagiz/akort/blob/main/docs/test-environments.md)),
the validation loss rose from 1.074 to 1.082 at step 3000, then fell to a new low of 1.069; that
rise was noise.

1. Turn on early stopping (patience 2–3). The model version is already linked to the checkpoint
   with the lowest `eval_loss` measured at its own step; early stopping also cuts the GPU hours
   that would be wasted.
2. Use fewer epochs. The step where the validation loss reaches its low point tells you how many
   epochs are enough.
3. Lower the learning rate. The model approaches the same point more slowly and more smoothly.
4. Cut the capacity. A smaller rank, `attention` layers. The intuition: memorizing needs capacity
   too.
5. Regularize. **LoRA dropout** 0.1; in SFT, **NEFTune noise** 5.
6. Review the data. More, and more varied, examples is the most lasting fix. A `split_leakage`
   warning at preflight means there are near duplicates between train and validation; in that case
   the validation loss is more optimistic than the truth.

> **Note:** General knowledge: in SFT, generation quality can keep improving for a while as the
> validation loss rises slightly. Do not decide by the loss alone; look at the generation samples
> and at a separate evaluation.

### Out of memory

The platform already tries one automatic downscale. If you adjust things yourself, go from cheap to
expensive, in this order:

1. Lower the batch to 1 and raise the accumulation by the same factor. The effective batch and the
   learning dynamics are kept; each step only takes a little longer.
2. Lower **Max sequence length (tokens)** to the p95 in the preview. Activation and logit memory drop
   directly.
3. Turn on **Gradient checkpointing**. Activation memory drops sharply, at the cost of time.
4. On CUDA, switch to 4-bit NF4. The base weights' share drops to roughly a quarter of 16-bit.
   `auto` does this itself when bf16 does not fit; on a bf16 configuration that is only tight, you
   can switch by hand (the quality of the served bf16 model may drop).
5. On CUDA, use an 8-bit optimizer (`paged_adamw_8bit`).
6. Make the adapter smaller. `attention` layers, or rank 8–16.
7. On NVIDIA, try Unsloth (`auto` or `unsloth`); it works with less memory.
8. Choose a smaller base model.

Template-specific: in preference optimization, lower **Max sequence length (tokens)**; in KTO the
batch cannot go below 2. In continued pretraining, turn off **Train embeddings**. For memory
behavior on unified-memory machines such as Apple Silicon and the DGX Spark, see
[Hardware, memory and capacity](/app/docs/donanim).

### The model did not learn the answer format

1. Follow the generation samples step by step. Does the format never appear, or does it appear but
   inconsistently?
2. In the preview, confirm that the whole answer enters the loss, including the end-of-turn token.
   In examples that get cut, the model cannot learn the end of the answer or how to stop.
3. Keep **Train on completions only** on. Otherwise part of the capacity goes into learning the
   questions.
4. The format in training and at inference must be the same: the same chat template and the same
   system prompt. If you trained with a custom template, it is saved with the model; do not use
   another template at inference.
5. Is the data consistent? General knowledge: if some examples use one format and others another,
   the model produces an average of the two.
6. Did it learn enough? If the loss is still falling, raise the epochs or the learning rate.
7. Does the model not stop? If the ends of the answers are being cut, raise the length; in continued
   pretraining keep **Append EOS to documents** on; if the base model has no chat template (a raw
   base model), give a custom template.

### Training is too slow

1. If memory allows, turn off **Gradient checkpointing**.
2. Raise the batch and lower the accumulation (keeping the effective batch the same).
3. On NVIDIA, use Unsloth; on CUDA, if memory is enough, `none` (16-bit LoRA) avoids the cost of
   unpacking 4-bit weights.
4. Evaluate and sample less often. Going through a large validation split very often and taking
   frequent generation samples can eat a large part of the total time.
5. Fit **Max sequence length (tokens)** to the data. In continued pretraining, keep packing on.

## Reading the charts

### Where the charts are and how they are grouped

The metric panels on the run page:

- The **Primary metric** panel comes first, with a **Primary** badge. For the LLM templates: in SFT
  `eval/loss`; in continued pretraining `eval/perplexity` (computed only at the end of training, so
  `eval/loss` until then); in preference optimization `eval/rewards/accuracies`. All three need a
  validation split.
- The **Loss** panel shows `train/loss` and `eval/loss` on the same chart; if the primary metric is
  a loss, these series are added to its chart.
- The **Evaluation**, **Training** and **System** groups are separate collapsible panels. **System**
  is collapsed by default ("Durations, speeds, counters and optimizer state — not quality
  measures."): `train/learning_rate`, `train/grad_norm`, `train/epoch`, the run times and the
  per-second counters are there.
- A series with a single point is shown as a value instead of a line ("single measurement · step
  N").
- The **VRAM usage over time** panel on the same tab shows the real memory use; use it to compare
  with the estimate at preflight, and to decide whether you can raise the batch in the next run.

Naming rule: the Trainer's keys with the `eval_` prefix are recorded with the `eval/` prefix, the
others with `train/`. The horizontal axis is the optimizer step.

### Training and validation loss curves

| What you see                                       | Likely meaning                                                                                 | What to do                                                                         |
| -------------------------------------------------- | ---------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| Both fall together and flatten, with a small gap   | Healthy                                                                                        | Do not add epochs beyond where it flattens                                         |
| Training falls, validation rises after a low point | Overfitting                                                                                    | See the [Validation loss is rising](#validation-loss-is-rising-overfitting) recipe |
| Both are high and fall slowly                      | Underfitting                                                                                   | More steps, or a higher learning rate                                              |
| The training loss looks like a saw blade           | The natural noise of a small batch                                                             | Look at the trend; raise the accumulation if needed                                |
| Sudden jumps                                       | An outlier batch or a high learning rate                                                       | Look at the gradient norm; tighten clipping                                        |
| Stepwise drops at epoch boundaries                 | General knowledge: the model is seeing the same examples again, and memorizing may be starting | Watch the validation loss                                                          |

While reading, keep in mind:

- `train/loss` is the average of the steps in the last logging interval; `eval/loss` is computed on
  the whole validation split. A validation loss a little higher than the training loss is normal.
- In SFT with **Train on completions only** on, both losses are computed only over answer tokens.
  When this setting, the chat template or packing changes, absolute loss values cannot be compared
  between runs; look at the trend.
- In continued pretraining, `eval/perplexity` is the exponential of the end-of-training `eval_loss`;
  it can be compared between runs that use the same tokenizer.
- The loss jumps, or shows 0 with a `nan` gradient norm: training has diverged, and Akort stops the
  run (`non_finite_loss`). Lower the learning rate, and check the tokenization preview for rows
  whose answer is cut off entirely by `max_seq_length`.

### Learning-rate curve

The `train/learning_rate` series shows what the scheduler really did. The expected shape: a short
linear rise (warmup), then a smooth fall with `cosine` or a straight fall with `linear`; both
approach zero at the end. With `constant_with_warmup` you see a flat line after the rise.

What to look for: is the warmup longer than you expected? Is the peak value the **Learning rate**
on the form? If you shortened the run with **Max steps**, the fall should be compressed to that
number too.

### Gradient norm

`train/grad_norm` is the total gradient norm at each logging step. General knowledge: the Hugging
Face Trainer reports the norm before clipping.

- It is normal for it to be high in the first steps and then settle into a lower band.
- Peaks that line up with jumps in the loss point to outlier batches or a high learning rate;
  lowering the **Gradient clipping norm** to 0.5, or lowering the learning rate, helps.
- A norm that keeps climbing is an early sign of instability.
- If the norm stays above the **Gradient clipping norm** all the time, clipping is active at every
  step; the effective step size is smaller than the learning rate on the form suggests.

### Throughput (tokens/s)

**Throughput** on the run page is shown in tokens per second for the LLM templates and is computed
like this:

```
tokens/s = effective batch × max_seq_length × average steps/s
```

The average steps/s is the average measured since this process started (the speed of the last
window is kept separately); the estimated time left is computed from this average too.

> **Warning:** This number is _nominal_: it assumes every sequence is filled up to `max_seq_length`.
> In SFT with packing off, examples are usually shorter, and the real token rate is lower. In
> continued pretraining with packing on, the blocks are full, so it is close to reality. **Total
> tokens** in the **Resource usage** panel is also an estimate derived from this average. Compare
> the speed of two runs only when they use the same `max_seq_length`.

### Preference metrics

TRL's preference trainers report reward metrics in addition to the loss; the platform records them
with the `train/` and `eval/` prefixes too. General knowledge (the names can change with the TRL
version):

- `rewards/accuracies`: the share of pairs in which the preferred answer got a higher implicit
  reward than the rejected one. It is the preference template's primary metric; 0.5 is the level of
  a random guess.
- `rewards/margins`: the average difference between the rewards of the preferred and the rejected
  answer; when it grows, the model is telling the two apart more and more clearly.
- `nll_loss` in ORPO: the SFT loss on the preferred answer. If this value rises while the accuracy
  grows, the model may be losing fluency while it learns the preferences; consider lowering **Beta
  (preference weight)** and look at the generation samples.

## Checklist

Before you queue:

1. The dataset has a validation split, and **Evaluate every (steps)** suits the length of the run
   (10–20 in a short run).
2. **Save checkpoint every (steps)** is a multiple of **Evaluate every (steps)**.
3. In the tokenization preview the right tokens enter the loss, few examples are cut, and **Max
   sequence length (tokens)** is a little above p95.
4. The **Learning rate** suits the template (on the order of 1e-4 for LoRA SFT, 1e-6–1e-5 for
   preference optimization).
5. The **LoRA alpha / LoRA rank** ratio was chosen on purpose, and the rank fits the amount of data.
6. If you changed the effective batch, you reviewed the learning rate too.
7. **Estimated VRAM** is in the **Safe** zone; if not, the suggestions were applied while keeping
   the effective batch.
8. The **Training backend** row shows the engine you expect.
9. You wrote your own prompts for the generation samples, or chose on purpose to keep the default
   prompts.
10. You are not resting the result on a single run: for important decisions, use a few seeds or a
    sweep ([Hyperparameter sweeps](/app/docs/taramalar)) and a separate
    [evaluation](/app/docs/degerlendirme).
