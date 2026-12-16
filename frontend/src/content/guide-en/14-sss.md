# FAQ and troubleshooting

Short answers to the questions people ask most, with a pointer to the chapter that explains
the details.

## Getting started

### Where do I start?

The path of a model is always the same: project → dataset → validation → training →
evaluation → model version → promotion and export. [Getting started](/app/docs/baslangic)
walks through it with a small text classifier.

### What does the DEMO badge mean?

The record came from the `mock` compute provider: no real training ran, and a recorded run's
events were replayed to show the interface on a machine without a GPU. Demo versions cannot be
promoted, exported or published. **Settings** shows which compute provider is active.

### Why can't I see some buttons or pages?

- Your project role is too low: Viewers and Approvers cannot write; Contributors cannot delete,
  promote or approve.
- The page needs a global role: the audit log is for administrators and security auditors;
  users, webhooks, credentials and the model catalog for administrators (and platform
  operators).
- You are not a member of the project. Ask its owner to add you.

A refused action names the missing permission.

### What is different on a Mac and on a DGX Spark?

| | Mac | NVIDIA / DGX Spark |
|---|---|---|
| Training runs | as a host process (MPS) | in a container (CUDA) |
| 4-bit / 8-bit | no | yes |
| Inference engine | transformers, one request at a time | vLLM |
| vLLM-ready export | no | yes |
| Network isolation of jobs | not possible | yes |

## Data

### How many examples do I need?

Akort sets no minimum for training. For evaluation, the report shows the smallest difference
your test set can detect: with 100 examples, two models 5 points apart cannot be told apart.
Start with a few dozen examples per class, and grow the test split before you compare models.

### Why is my dataset not listed in the training form?

The form lists only **ready** versions in a format the chosen template accepts. Check the active
project, that the version passed validation, and the format (for example `llm-sft-lora` accepts
only `instruction`, `messages` and `sharegpt`).

### Why is my dataset invalid?

Validation could not read a line or a required field is missing. The version page lists every
error with its line number. Fix the file and upload a new version.

### Can I fix data after uploading it?

Not in the same version: versions are immutable, so a model's origin cannot change under it.
Upload the corrected file as a **New version**.

## Training

### Which base model should I choose?

Match the task (text generation needs a causal LM; classification an encoder), check
**Model compatibility** on the [Hardware & Capacity](/app/hardware) page, prefer multilingual
or Turkish-pretrained models for Turkish text, and check the licence. Start small (0.5–1.5B).
For chat models choose the "Instruct" variant.

### Why is my run waiting in the queue?

The GPU queue runs one job at a time by default. Another run, an evaluation or a loading
inference session may be ahead of you; on a DGX Spark the job may be **Waiting for memory**. If
the GPU worker is offline, [Infrastructure](/app/infrastructure) shows it; on a Mac, start it
with `make worker-host q=gpu`.

### How do I use a gated model such as Llama?

Accept the model's terms on Hugging Face with your account, create a **read** token, and have an
administrator save it as the **Hugging Face download token** in **Settings → Credentials**. Akort
checks access before queuing the job, so a missing approval fails at once.

### The run failed with out of memory

Akort retries once with a smaller configuration. If that fails too, use **Clone and fix**: lower
`max_seq_length`, use batch 1 with more gradient accumulation, turn on gradient checkpointing,
use 4-bit on CUDA, or pick a smaller model. See
[Hardware, memory and capacity](/app/docs/donanim).

### The run lost its worker

Its state becomes orphaned when the worker stops sending heartbeats (a restart, a crash). Your
checkpoints are kept: **Resume from checkpoint** continues from the last one.

## Evaluation

### The comparison says the results are indistinguishable

The confidence intervals overlap, so this data cannot show which model is better. It does not
mean they are equal. Grow the gold set, read the **Example diff**, or decide on a second
criterion such as latency.

### The judge is not trustworthy

At least one of the judge's own checks failed. Do not decide on its scores; use a stronger judge
model or a simpler rubric. See [Evaluation](/app/docs/degerlendirme).

## Inference

### Why did the chat refuse my message?

Prompt tokens (system prompt, the whole conversation and the new message) plus the maximum
tokens must fit in the session's context length. **Clear** the conversation, lower the maximum
tokens, or open a session with a longer context.

### The session will not open because of memory

Other sessions already hold memory. Stop one, or lower the **Memory share**. If the message says
the model needs that share, lowering it will not help.

### How do I call a session from my code?

The session's **API access** tab gives the `base_url`, the model name and examples. Use an API
token with the `training:write` scope. See [Inference sessions](/app/docs/cikarim).

## Models and publishing

### Why can't I promote a version?

It is still a draft (mark it as validated first), it is not better than the promoted version on
the gold set, its dossier is incomplete, it is a demo version, or the project requires a second
person's approval. See [Models](/app/docs/modeller).

### Why can't I publish to the Hugging Face Hub?

No publish token is set, the dossier is incomplete (this cannot be overridden for publishing),
the base model's licence is unknown, or the merged or GGUF export you want to upload has not
finished.

### Why was the GGUF export refused?

On a Mac, the export runs on the host and needs `LLAMA_CPP_DIR` and `LLAMA_QUANTIZE` in `.env`.
GGUF is only for text-generation models; use the packaged archive (zip) for others.

## Account and security

### I lost my two-step verification device

Sign in with one of your recovery codes, or ask an administrator to reset your two-step
verification.

### "Too many sign-in attempts"

Wait a few minutes; sign-in is rate-limited per email and per address.

### How do I replace a token?

API tokens cannot be edited: create a new one, update your scripts, then revoke the old one.
Hugging Face and Kaggle tokens are replaced in **Settings → Credentials**.

## Asking for help

When you report a problem, include:

- the page address (it contains the run, evaluation or session ID);
- the error message and code, and the `request_id` if you used the API;
- the last lines of the raw output, especially the last exception;
- the template, base model, dataset version and the settings you changed;
- the run's report or reproduction bundle, or the session's **Report (zip)**. These contain no
  secrets, but they do contain your configuration, so read them first.

Never share passwords, two-step codes, recovery codes, API or Hugging Face tokens, the contents
of `.env`, download links, or rows from restricted datasets.
