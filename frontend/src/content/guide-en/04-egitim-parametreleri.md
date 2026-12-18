# Training parameters

Every template validates its settings before a job is queued: an unknown field is
refused, and every number has a range. The **Summary and preflight** panel shows the
effect of each change on memory as you type. This chapter explains the settings you will
change most often and the defaults behind them.

## The core settings

| Setting | Default | What it does |
|---|---|---|
| `learning_rate` | 2e-4 (LoRA) | Step size. LoRA tolerates 1e-4–3e-4; full fine-tuning of an encoder usually needs 1e-5–5e-5 |
| `num_epochs` | 3 | Passes over the training split. `max_steps` overrides it |
| `per_device_batch_size` | 1 | Examples per step on the GPU (1–8). Memory grows with it |
| `gradient_accumulation_steps` | 8 | Steps added up before one update. Effective batch = batch size × accumulation |
| `warmup_ratio` | 0.03 | Share of steps that ramp the learning rate up from zero |
| `weight_decay` | 0 | L2-style regularisation |
| `max_grad_norm` | 1.0 | Gradient clipping |
| `gradient_checkpointing` | on | Recomputes activations instead of storing them: less memory, ~20–30% slower |
| `seed` | 42 | Same seed, same data, same config: same result |
| `eval_every_n_steps` / `save_every_n_steps` | 50 / 100 | How often to evaluate and checkpoint |

> **Tip:** To lower memory without changing what the model learns, halve the batch size and
> double the accumulation. The effective batch, and so the training, stays the same.

## LoRA

LoRA trains small adapter matrices next to frozen base weights; QLoRA does the same on a
4-bit base. Both cut memory by an order of magnitude.

| Setting | Default | Notes |
|---|---|---|
| `lora_r` | 16 | Adapter rank (4–128). Higher learns more, needs more memory |
| `lora_alpha` | 32 | Scaling; `2 × r` is a good start |
| `lora_dropout` | template default | 0–0.5 |
| `target_modules_preset` | template default | `attention`, `attention+mlp`, `all-linear`, or `custom` with your own list |

## Quantization and optimizer

| Setting | Choices | Notes |
|---|---|---|
| `quantization` | `auto`, `4bit-nf4`, `8bit`, `none` | `auto` uses bf16 LoRA when the model fits and 4-bit QLoRA when it does not. 4-bit and 8-bit need CUDA (bitsandbytes); not available on Apple Silicon |
| `bnb_4bit_compute_dtype` | `bfloat16`, `float16` | Compute precision for 4-bit weights |
| `optim` | `paged_adamw_8bit`, `adamw_torch`, `adamw_8bit`, `adafactor` | Paged 8-bit Adam keeps optimizer state small on CUDA |
| `training_backend` | `auto`, `hf`, `unsloth` | Unsloth is faster on NVIDIA when its images are built; `auto` picks it only then |

## LLM settings

| Setting | Default | Notes |
|---|---|---|
| `max_seq_length` | 1024 | Longer sequences cost memory roughly linearly; the tokenization preview shows how many rows are cut |
| `train_on_completions_only` | on | Loss only on the assistant's answers, not on the prompt |
| `chat_template_source` | `base_model` | Or `custom` with your own Jinja template |
| `packing` | off | Packs short examples into one sequence; faster, but examples can see each other's context |
| `sample_prompts` | three cybersecurity prompts | Generated during training so you can read the model's answers as it learns; write prompts in your own domain and language |

Preference tuning adds the method (ORPO, DPO or KTO) and its beta; KTO needs a batch size
of at least 2. Continued pretraining trains on `raw-text`.

## Guardrails that come with the form

- **Instruction-following guard** (LLM templates): measures how well the model still follows
  instructions during training and can stop a run that forgets them.
- **Retention:** `keep_best_n` (1) and `keep_last_n` (2) decide which checkpoints stay.
- **Validation rules** explain a refused combination in the form itself, for example a
  quantization the machine cannot run or a template that does not accept the dataset's
  format.

## Reading the charts

- Training loss falls and evaluation loss falls with it: the model is learning.
- Training loss keeps falling while evaluation loss rises: it is overfitting. Use the
  checkpoint with the best evaluation loss (`keep_best_n` keeps it), train fewer epochs or
  add data.
- Loss jumps, or the loss shows 0 with a `nan` gradient norm: training has diverged, and Akort
  stops the run (`non_finite_loss`). Lower the learning rate, and check the tokenization
  preview for rows whose answer is cut off entirely by `max_seq_length`.
