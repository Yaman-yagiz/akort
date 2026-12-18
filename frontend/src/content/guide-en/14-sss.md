# FAQ and troubleshooting

This chapter gathers the questions people ask most while using Akort, and what the errors they
meet mean. The first part groups questions by topic; the second is a table of the error codes you
see in the interface and the API; the last explains how to read logs and what to share when you
ask for help.

The answers are short; for details, follow the chapter linked at the end of each one. Error codes
(such as `gated_repo_access_denied`) are fixed names the server returns; the interface shows a
plain-language explanation next to them.

## Getting started

### Where do I start?

The path of a model is always the same: project → dataset → validation → training → evaluation →
model version → promotion and export.

1. Create a project on the [Projects](/app/projects) page and choose it in the project selector in
   the sidebar.
2. Upload your JSONL file on the [Datasets](/app/datasets) page and click **Start validation**.
3. In the [new training run](/app/runs/new) form, choose the template, the dataset and the base
   model; check that the preflight check is green, and click **Queue run**.
4. When the run ends, measure it on an evaluation suite with **Evaluate**.

[Getting started](/app/docs/baslangic) walks through it step by step with a small text
classifier.

### What does the DEMO badge mean?

The record was produced by the `mock` compute provider. That installation does no real training:
it replays the event stream of an earlier real run, sped up. It is for trying the interface and
the workflow on a machine without a GPU. A DEMO version cannot be promoted, exported, published to
the Hub, indexed in RAG or used as the starting point of another training run; a DEMO installation
cannot run evaluations or open inference sessions either. The **Compute provider** line in the
**Settings → System** panel says which provider is active.

### Why can't I see some buttons or pages?

There are three likely reasons:

- Your project role is not enough. Viewers and Approvers cannot write; Contributors cannot delete,
  promote or approve. The project owner changes your role on the **Governance → Members** tab. If
  your account is read-only (**Viewer**, **Security auditor**), you cannot write whatever your
  project role is.
- The area needs a global permission. The [Audit Log](/app/audit) is open to administrators and
  security auditors, user management only to administrators; webhooks, saving credentials, the
  model catalog and infrastructure operations are open to administrators and platform operators.
- You may not be a member of the project. You see only the projects you are a member of; the
  project owner or an administrator adds you on the project's **Governance → Members** tab.

The error message of a refused action names the missing permission (for example _"You do not have
permission for this: Promote stages (production)."_).

See [Administration and security](/app/docs/yonetim).

### What is different on a Mac and on a DGX Spark?

| Topic                      | Mac (`local-process`)                                 | NVIDIA / DGX Spark (`local-docker`)             |
| -------------------------- | ----------------------------------------------------- | ----------------------------------------------- |
| Where training runs        | A process on the host (MPS)                           | A Docker container (CUDA)                       |
| 4-bit / 8-bit quantization | No (bitsandbytes needs CUDA)                          | Yes                                             |
| Inference engine           | transformers: requests one at a time, no memory share | vLLM: concurrency, memory share, prefix caching |
| vLLM-ready export          | No (`target_not_supported_on_host`)                   | Yes                                             |
| GGUF export                | If llama.cpp is configured on the host                | Inside the image                                |
| Unsloth                    | No                                                    | If the image is built                           |
| Network isolation of jobs  | Not possible                                          | With `ALLOW_TRAINING_EGRESS=false`              |

On a DGX Spark, memory is shared between CPU and GPU. That is why Akort starts container jobs only
when they fit the shared memory budget (the memory ledger), and limits the total memory share of
sessions. See [Hardware, memory and capacity](/app/docs/donanim).

## Data

### How many examples do I need?

Akort sets no fixed minimum for training data; the task and the quality decide what is enough. The
following are common starting points in practice, not platform rules:

- Text classification: at least a few hundred examples per class. For data with a rare class, turn
  on **Stratify by label**.
- LLM SFT (LoRA): a few hundred to a few thousand careful examples. A few clean examples beat many
  noisy ones. As the hint in the interface says, on instruction sets below about 2,000 rows
  overfitting usually shows up in the 2nd or 3rd epoch.
- Preference (ORPO, DPO, KTO): a few hundred to a few thousand pairs.

How many examples an evaluation suite needs is something Akort computes for you. The report and
the promotion gate work out the smallest difference the suite can detect for its size (95%
confidence, 80% power, for a score around 0.85). With that formula:

| Examples | Smallest difference that can be detected |
| -------- | ---------------------------------------- |
| 50       | 0.20                                     |
| 100      | 0.14                                     |
| 200      | 0.10                                     |
| 500      | 0.06                                     |
| 1000     | 0.045                                    |
| 2000     | 0.03                                     |

So on a gold set of 100 examples, a difference of 0.05 (5 points) between two models cannot be
told apart from noise. See [Evaluation](/app/docs/degerlendirme).

### Why is my dataset not listed in the training form?

The form lists only versions that are **Ready** and in a format the chosen template accepts. If no
data is compatible, the form says so and names the accepted formats. Check that the right project
is selected, that the version passed validation, and that the format fits the template (for
example, `llm-sft-lora` accepts only `instruction`, `messages` and `sharegpt`). See
[Training templates](/app/docs/sablonlar).

### Why is my dataset invalid?

Validation could not read a line, or a required field is missing. The version page lists the
errors line by line (line number, code, description). Common causes: invalid UTF-8, a required
field of the format missing, or an audio or image file named in the manifest that was not uploaded.
Fix the file and create a new version; a version stuck in validation or marked invalid also shows a
**Revalidate** button. See [Datasets and labeling](/app/docs/veri).

### Can I fix data after uploading it?

Not the version itself. Dataset versions are immutable (`version_immutable`), so the lineage of a
model trained on a version never changes under it. Upload the corrected data as a **New version**;
the old version and the runs tied to it stay as they are.

### The leakage warning

Near-duplicate rows were found between the training split and the validation or test split
(`split_leakage`). The model sees examples during testing that it memorized in training, and the
results look better than they are. The warning does not block training, but take it seriously:
remove the duplicates and create a new version, or use a grouped split. See
[Datasets and labeling](/app/docs/veri).

## Training

### Which base model should I choose?

Answer these four questions in order:

1. The task: what kind of model does the template need? LLM templates need a text-generating
   (causal LM) model; classification templates use encoder (BERT-style) models. If you choose a
   model that does not generate text for an LLM template, preflight blocks it with
   `model_template_mismatch`.
2. The hardware: the **Model compatibility** tab of the [Hardware](/app/hardware) page shows
   whether each catalog model can be trained on this machine; the preflight VRAM estimate has the
   final word. Make your first attempt with a small model (0.5B to 1.5B).
3. Language and domain: for Turkish work, prefer multilingual or Turkish-pretrained models (the
   catalog has BERTurk for Turkish classification).
4. License and access: in the catalog that comes with the installation, Qwen2.5 and Mistral are
   Apache-2.0; Llama 3.2 comes with its own community license and is in a gated repository (see the
   question below).

The **Only models verified on this machine** checkbox limits the list to models that have really
run on this GPU. If you are training a chat or instruction model, choose the version with
"Instruct" in its name: its chat template is ready. See [Training templates](/app/docs/sablonlar).

### Why is my run waiting in the queue?

In the default installation the GPU queue runs one job at a time; on a DGX Spark, jobs run side by
side as they fit the memory budget. Reasons for waiting:

- There are jobs ahead of yours: another training run, an evaluation, or an inference session that
  is loading. On a DGX Spark, export and RAG jobs join the same line. The run page shows the
  **Queue position**, and preflight tells you in advance with the `queue_not_empty` note.
- The memory budget is full (on an installation with several slots). The job is in the `preparing`
  state, at the **Waiting for memory** stage, because running jobs and open sessions hold the
  budget. The **Memory ledger** panel on the [Infrastructure](/app/infrastructure) page shows how
  much the job asks for, how much of the budget is free, and whether a long-waiting job is ahead of
  it. The job starts by itself when room frees up; preflight tells you in advance with the
  `memory_wait` note.
- The GPU worker is not running: the node shows as **Offline** on the
  [Infrastructure](/app/infrastructure) page. On a Mac the worker is started separately on the
  host: `make worker-host q=gpu`. If the worker does not start after the repository was updated,
  the host environment is behind the repository's versions: run `make setup-backend` and
  `make setup-training-host`.
- The queue entry was lost: if Redis restarted, the job shows as queued in the database, but no
  worker picks it up. Akort notices this after 3 minutes and queues the job again, once; if the
  entry is lost a second time, the job fails with `queue_lost`.

Quotas and the disk threshold do not make a job wait; they refuse it when it is created. See
[How training works](/app/docs/egitim-nasil-calisir).

### 4-bit is not available on a Mac

4-bit and 8-bit quantization and the `paged_*` and `*8bit` optimizers depend on the bitsandbytes
library, which needs CUDA (or ROCm) kernels. It is not available on Apple Silicon. If you try to
queue a run with these settings, preflight blocks it with `bitsandbytes_unavailable` and suggests
the fix: `quantization='none'` and `optim='adamw_torch'`, that is, LoRA without quantization. If the
model is catalogued only for 4-bit or 8-bit, choose a smaller model that runs without
quantization.

> **Note:** Without quantization, weights take 2 bytes per parameter on CUDA (bf16), about four
> times as much as 4-bit. On a Mac the model loads in fp32, so that becomes 4 bytes, about eight
> times as much. Start with small models (0.5B to 1.5B) on a Mac. See
> [Hardware, memory and capacity](/app/docs/donanim).

### How do I use a gated model such as Llama?

To download a gated repository, your Hugging Face account needs access to it, and the platform
needs a token that belongs to that account:

1. Open the model's page on Hugging Face (for example `meta-llama/Llama-3.2-1B-Instruct`), accept
   the license terms and request access. Some owners, such as Meta, approve requests by hand; you
   have no access until the approval arrives.
2. Create a token with **Read** access at `huggingface.co/settings/tokens`. The token must belong
   to the account that was given access.
3. An administrator or platform operator saves this token as the **Hugging Face download token**
   in **Settings → Credentials**.
4. If the model is not in the catalog, an administrator or platform operator adds it with **Add a
   model from Hugging Face** on the [Hardware](/app/hardware) page; the inspection uses the same
   token.
5. Start the training run or the session.

With a gated model, Akort checks, before queuing the job, whether the configured token can reach
the repository, with a small request to the Hub:

| Situation                                | What you see                                                                          |
| ---------------------------------------- | ------------------------------------------------------------------------------------- |
| No token configured                      | `hf_token_missing` in training; `gated_repo` for sessions and the catalog             |
| A token, but no access to the repository | `gated_repo_access_denied`, with the address where you can request access             |
| The Hub cannot be reached                | Not blocked: the model may be in the cache, and the decision is left to download time |

> **Technical detail:** The access result is cached on the server for 10 minutes (1 minute if the
> Hub could not be reached). If you still see `gated_repo_access_denied` right after the approval
> arrives, wait a few minutes. The cache key is tied to the token, so if you save a new token the
> old result is not used. The download token is given only to jobs that download a model from a
> gated or private repository; jobs working with open models never see any token.

### Preflight says Tight

You can still start the run. `vram_tight` is a warning and does not block the job; only **Over
capacity** (`vram_exceeded`) blocks. A tight configuration can fail with OOM; if it does, Akort
shrinks it once and tries again. The safer way is to take one of the fixes the panel suggests with
**Apply**. After the run, the **Evidence** tab shows how close the estimate was. See
[Hardware, memory and capacity](/app/docs/donanim).

### The loss shows 0 and the gradient norm is `nan`

That is not good news: training is broken. Hugging Face skips NaN losses without logging them, so
when every loss is NaN, 0 is what is left. A `nan` gradient norm means the weights are corrupted
and will not recover. Akort stops training at that step with the `non_finite_loss` error. The most
common cause is examples whose answer is cut off completely because the prompt fills the maximum
sequence length. Check the warning in the tokenization preview, raise `max_seq_length`, or drop the
field that makes the prompt long (a long context text, for example) from the mapping. Details:
[Training parameters](/app/docs/egitim-parametreleri).

### The run failed with out of memory

Wait first: Akort queues a job that failed with OOM again by itself, once, with a smaller
configuration. The new run gets `(auto-downscaled)` added to its name and an **Auto-downscale
applied** badge. If that one fails too, open the run with **Clone and fix** and try these in order:

1. Lower **Max sequence length (tokens)** (look at the length distribution in the tokenization
   preview).
2. Lower **Batch size per device** and raise **Gradient accumulation steps** by the same factor;
   the effective batch stays the same.
3. Keep **Gradient checkpointing** on.
4. On a CUDA machine, use 4-bit NF4 (`auto` picks it by itself when bf16 does not fit), and lower
   **LoRA rank (r)**.
5. If it still does not fit, choose a smaller base model.

See [Hardware, memory and capacity](/app/docs/donanim).

### The run lost its worker

When the worker sends no heartbeat for 90 seconds, the run's state becomes **Disconnected**
(`orphaned`). Your work is not lost: the checkpoints already written are still there. Continue from
the last one with **Resume from checkpoint** on the run page or **Resume** on the
[Infrastructure](/app/infrastructure) page. If you no longer need the job, **Close job** on the
Infrastructure page cancels it and removes it from the list (it can be deleted afterwards). If the
worker stopped because it was updated or restarted, the job closes with `worker_stopped`; if it
went past the 24-hour time limit, with `training_timeout`. You can resume in both cases.

### The tokenization preview needs approval again

For the LLM templates, the approval is checked against the fingerprint of the preview the server
produced. If the dataset version, the base model, or the chat template and format settings changed
after the preview, the old approval is no longer valid (`tokenization_preview_invalid`). Generate
the preview again and approve it. See [Datasets and labeling](/app/docs/veri).

## Evaluation

### The evaluation does not start

| Symptom                           | Cause                                                                                                                                                                                         | Fix                                                                                                        |
| --------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| `evaluation_requires_real_runner` | A DEMO (mock) installation                                                                                                                                                                    | A real compute provider is needed                                                                          |
| `bitsandbytes_unavailable`        | The suite explicitly selects 4-bit or 8-bit, and the machine has no bitsandbytes                                                                                                              | Create a new suite with `quantization` set to `none`                                                       |
| `version_without_checkpoint`      | The version has no weights (the checkpoint was deleted)                                                                                                                                       | Run the training again, or choose another version                                                          |
| `task_type_not_evaluable`         | The task type is not in the evaluation pipeline (for example `embedding`)                                                                                                                     | Embedding and reranking are measured on the Retrieval page                                                 |
| The job waits as **Queued**       | Evaluations go through the GPU queue too: one at a time on a single-slot installation (the default in the NVIDIA and Mac profiles), side by side as they fit the memory ledger on a DGX Spark | Wait for the job ahead to finish; if an evaluation is stuck ahead of yours, cancel it from its report page |

See [Evaluation](/app/docs/degerlendirme).

### The comparison says the results are indistinguishable

The 95% interval of the per-example difference between the two results holds zero (for a metric
without per-example scores, such as ROUGE-L, the two 95% intervals overlap): with this data, the
difference cannot be shown to be real. That does not mean there is no difference. Your options: grow the gold set (see
the table in "How many examples do I need?" above), look at which examples changed on the
**Example diff** tab, or decide on a second criterion such as latency. The promotion gate works the
same way: if the candidate is better but the difference is at noise level, it allows the promotion
and says so plainly; if the candidate is worse or equal, it asks for a reason however small the
difference is.

### The judge is not trustworthy

At least one of the judge model's own checks failed: most answers could not be parsed, a criterion
gave every example the same score, or the judge prefers answers by their position. Do not decide
on this score. Choose a more capable judge model, make the rubric criteria clearer, and look at a
few examples by hand. A **Judge not fully verified** verdict means that no check failed, but some
were not measured at all. See [Evaluation](/app/docs/degerlendirme).

## Inference

### Why did the chat refuse my message?

The server does not store the conversation: the system prompt and all earlier turns are sent again
with every message. The engine applies this rule (vLLM, and the transformers engine on a Mac):

```text
prompt tokens (system prompt + whole conversation + new message) + Max tokens ≤ Context length
```

If the total is over, the engine refuses the request. The interface shows the engine's message and
what to do, puts your message back in the input box, and leaves the history intact. The
conversation is not summarized, and old turns are never cut silently. The fixes:

1. Start a new conversation with **Clear**.
2. Lower **Max tokens** (512 by default, or the context size if that is smaller).
3. If you use a long system prompt, shorten it.
4. If you need longer conversations, open a new session with a larger **Context length (tokens)**;
   this needs more memory for the KV cache.

> **Tip:** The "context X / Y tokens" indicator under the chat is the prompt plus generated tokens
> of the last answer, and it warns above 85%. The next request adds your new message and **Max
> tokens** to it, so even at 70% a large **Max tokens** value can get the request refused.

If the session expired or was stopped, the chat stays readable, but no new messages can be sent.
See [Inference sessions](/app/docs/cikarim).

### The session will not open because of memory

- `inference_memory_cap`: the memory shares of the open sessions plus the share you asked for go
  over the cap. On unified memory the cap is 80% with the memory ledger on (the default in the DGX
  Spark profile) and 50% with it off; on a discrete GPU it is 90%. Stop another session or lower
  the **Memory share**. If the message says the model needs that share, the share was raised to fit
  the model, and lowering it will not help: stop another session.
- `inference_fraction_too_small`: the share you chose by hand is not enough for the model's
  weights, KV cache and workspace. Choose the smallest share the message gives, or open the session
  without touching the slider; the share is raised by itself.
- `inference_model_too_large`: the model does not fit even in the largest share sessions can
  reserve on this card (a 3B model in bf16 on an 8 GB card, for example). Choose a smaller model.
- `inference_memory_reserved`: this error appears not on the session, but on a job that starts
  while the session is open. After the session's share, less than 15% of memory is left for the
  job; stop the session, or lower its share and open it again.

See [Inference sessions](/app/docs/cikarim).

### The session failed

The summary on the status card gives the reason: `inference_startup_timeout` if the engine was not
ready within 1800 seconds, `inference_exited` if it closed before it was ready, `inference_crashed`
if it closed while running. The real cause is in the **Engine output** on the session page's
**Engine** tab: running out of memory, no access to a gated model, a model architecture the engine
does not know, and so on. A session does not reopen by itself; fix the cause and open a new
session.

### Capacity measurement on a Mac

The transformers engine on a Mac handles requests one at a time. As concurrency grows, total
throughput does not grow; only the waiting time gets longer. Real capacity measurements are done
with vLLM on an NVIDIA installation. On a Mac the measurement still shows the latency and tokens
per second of a single request.

### How do I call a session from my code?

The **API access** tab of the session page gives the `base_url` and `model` values, with `curl`
and Python (`openai`) examples. The key is an API token with the `training:write` scope; the
examples read it from the `AKORT_API_TOKEN` environment variable. The supported endpoints are
`/chat/completions`, `/completions` and `/models`. The engine's own port is not exposed: every
request goes through the Akort API. See [Inference sessions](/app/docs/cikarim).

## Models and publishing

### Why can't I promote a version?

| Situation                                                   | What you see                                      | What to do                                                                   |
| ----------------------------------------------------------- | ------------------------------------------------- | ---------------------------------------------------------------------------- |
| The version is a **Draft**                                  | `invalid_model_status_transition`                 | **Mark as validated** first; only a validated version can be promoted        |
| A DEMO version                                              | `promote_blocked` (a reason does not get past it) | Train again with a real provider                                             |
| Not evaluated on the gold set                               | A reason is required                              | **Evaluate on the gold set**, then try again                                 |
| Worse than or equal to the promoted version on the gold set | A reason is required                              | Produce a better version, or write a reason                                  |
| Missing items in the dossier                                | `promote_gate_override_required`                  | Complete the missing items, or write a reason                                |
| The two-person rule is on in the project                    | `two_person_rule`                                 | **Request approval**; someone other than you approves it                     |
| Your project role cannot promote                            | `permission_denied`                               | You need **Maintainer** or **Owner**; with the rule on, **Request approval** |

A promotion pushed through with a reason is written to the audit log as a **Forced promotion**. See
[Models and publishing](/app/docs/modeller).

### Why can't I publish to the Hugging Face Hub?

The publish dialog lists what is in the way under the **Cannot publish** heading:

- No publish token (`hf_publish_token_missing`): an administrator or platform operator must enter a
  token with write access as the **Hugging Face publish token** in **Settings → Credentials**. The
  download token is never used for publishing.
- The dossier is incomplete (`dossier_incomplete`). Unlike promotion, this cannot be overridden
  with a reason, because once the weights are out, completing the file later means nothing.
- The base model's license is unknown (`base_license_unknown`).
- The source is not ready (`hub_source_not_ready`): to publish a merged model or a GGUF, finish
  that export first. A LoRA adapter is published straight from the checkpoint.
- The version is a DEMO version or has no checkpoint.

A version that is not **Validated** or **Promoted** gets a warning, not a block. A **Public**
publish cannot be undone; the default is **Private**.

### A checkpoint cannot be deleted

- The checkpoint is **Protected** (`checkpoint_protected`): click **Remove protection** first.
- It is the run's best checkpoint (`checkpoint_best`): creating versions and evaluations use it. If
  you mean to delete it, click **Delete anyway**.
- The checkpoint holds the weights of a model version (`checkpoint_in_use`): archive those versions
  first.
- The confirmation text is wrong (`confirmation_mismatch`): type the name in the `step-N` form
  exactly to delete.

The deleted space is freed in the object store after a delay of a few minutes.

### Why was the GGUF export refused?

- `llama_cpp_not_configured`: on a Mac the export runs on the host, and it needs to know where
  llama.cpp is: set `LLAMA_CPP_DIR` (the llama.cpp source repository) and `LLAMA_QUANTIZE` (the
  `llama-quantize` binary) in `.env`.
- `target_requires_causal_lm`: GGUF is only for text-generating models; for classifiers or models
  such as Whisper, use **Packaged archive (zip)**.
- `export_already_running`: an export for the same version and target is already running; wait for
  it to finish.

## Account and security

### How do I replace a token?

It depends on the token:

- Hugging Face download or publish token, and the Kaggle token: an administrator or platform
  operator clicks **Replace token** on that row of the **Settings → Credentials** panel and saves
  the new one. The old value can never be read again; only its last characters show, masked, as a
  hint. Revoke the old token on the Hugging Face side too.
- An API token cannot be changed in place. Create a new one in **Settings → API tokens**, update
  your scripts, then close the old one with **Revoke token** (typing the token's name exactly).
  Revoking takes effect at once.
- Password: **Settings → Account → Change password** (at least 8 characters). Sessions on other
  devices close.

### Checking that a token works

An administrator or platform operator clicks **Test** next to the token in the **Settings →
Credentials** panel. For the Hugging Face download token it lists your account, your access level
and your access to every gated model in the catalog, line by line (Gemma "access granted", Llama
"no access", for example); for the publish token, which namespaces you can publish to; for Kaggle,
whether the token was accepted. Details: [Administration and security](/app/docs/yonetim).

### I lost my two-step verification device

1. At sign-in, after the password, click **Use a recovery code** and enter one of the 10 codes you
   saved during setup. Each code works once.
2. Once signed in, set up the new device or generate **New recovery codes** in the **Two-step
   verification** panel under **Settings**.
3. If you have no recovery code either, ask an administrator for a reset: the administrator clicks
   the shield icon (**Reset two-step verification**) in the **Settings → Users** list and confirms
   by typing your email. All your sessions close; if your role requires MFA, you set it up again at
   the next sign-in.

> **Warning:** An administrator cannot reset their own MFA this way (`mfa_reset_self`); another
> administrator must do it. 5 wrong codes in a row lock the second step for 15 minutes
> (`mfa_locked`). For accounts that sign in with SSO, the organization's identity provider manages
> two-step verification.

### "Too many sign-in attempts"

Too many failed attempts were made from the same address with the same email in a short time
(`login_rate_limited`, HTTP 429). The default limit is 10 attempts in 5 minutes. Wait as long as
the `Retry-After` value in the response; a successful sign-in resets the counter. If you do not
remember your password, ask an administrator: they set a new one with **Settings → Users → Edit
user** (all your sessions close).

### A saved token cannot be seen again

That is by design. Credentials are stored encrypted in the database and are never returned through
the API to any role, administrators included; the panel shows only whether a token is configured,
where it came from, when it last changed, and a masked hint. An API token is shown once, when
it is created, and the server keeps only its hash. If you lost it, create a new one.

### Actions an API token cannot do

- `api_token_not_allowed`: the action can never be done with a token. A token never carries
  administrator rights; user, credential, audit, approval and webhook actions and MFA settings are
  done only in a signed-in session.
- `api_token_scope_missing`: the token lacks the scope needed (for example `training:write` for
  training and inference). Create a new token with the right scope.
- `api_token_expired` / `api_token_revoked`: the token expired or was revoked.

See [Administration and security](/app/docs/yonetim).

### My session ended by itself

The interface renews its access token in the background. The session ends when the 14-day refresh
period runs out, your password changes, MFA is turned on from another device, an administrator
resets your MFA, or your account is deactivated. The error code is usually `session_revoked` or
`token_expired`. Sign in again.

## Error codes and fixes

An API error always comes back in the same shape: `code` (the fixed code), `message` (the
explanation), `detail` (details, such as preflight findings or a wait time) and `request_id`. For
failed jobs (training, evaluation, export, RAG, inference), the same information is in the job's
`failure.code` field and on the error card in the interface. The tables below collect the most
common codes.

### Starting training and preflight

| Code                                | What it means                                                                                  | What to do                                                                      |
| ----------------------------------- | ---------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------- |
| `preflight_failed`                  | Preflight found at least one error, and the job was not queued. Details are in `detail.issues` | Fix the red rows in the preflight panel                                         |
| `tokenization_preview_required`     | The tokenization preview of an LLM template was not approved                                   | Generate the preview and click **Approve preview**                              |
| `tokenization_preview_invalid`      | The dataset, base model or template settings changed after the approval                        | Generate the preview again and approve it                                       |
| `vram_exceeded`                     | The estimated VRAM exceeds capacity                                                            | **Apply** the suggested fix; reduce the sequence length, the batch or the model |
| `vram_tight`                        | Warning: the estimate is close to capacity                                                     | You can start; there is a risk of OOM                                           |
| `bitsandbytes_unavailable`          | 4/8-bit quantization or an 8-bit or paged optimizer on a node without CUDA or ROCm             | `quantization='none'`, `optim='adamw_torch'`                                    |
| `hf_token_missing`                  | A gated model, and no download token configured                                                | An administrator or platform operator enters a read token in **Credentials**    |
| `gated_repo_access_denied`          | A token exists, but it has no access to the gated repository                                   | Request access on Hugging Face; try again after approval                        |
| `format_mismatch`                   | The template does not accept this data format                                                  | Choose a dataset in a compatible format, or another template                    |
| `dataset_not_ready`                 | The dataset version is not **Ready** yet                                                       | Wait for validation to finish, or fix the errors                                |
| `model_template_mismatch`           | The template needs a text-generating model, and the chosen model is for another task           | Choose a causal LM base model                                                   |
| `quantization_unsupported`          | The model is not catalogued with this quantization                                             | Choose one of the supported values the panel lists                              |
| `early_stopping_without_validation` | Early stopping is on, but the validation split is empty                                        | Fix the split ratios, or set patience to 0                                      |
| `disk_threshold_exceeded`           | The data disk passed the 85% threshold (HTTP 507)                                              | Delete old checkpoints, exports or data versions                                |
| `quota_exceeded`                    | The project's monthly GPU-hour or storage quota is used up                                     | Ask an administrator to raise the quota, or free up space                       |
| `egress_model_not_cached`           | Egress is off and the model is not in the shared cache                                         | Download the model into the cache, or allow egress                              |
| `queue_not_empty`                   | Information: there are jobs ahead of yours in the queue                                        | Nothing to do; the job waits its turn                                           |
| `memory_wait`                       | Information (several slots): no room in the memory budget right now                            | Nothing to do; the job starts when room frees up                                |
| `memory_budget_too_small`           | The estimate exceeds the machine's job budget (several slots)                                  | Choose a smaller model, quantization or sequence length                         |
| `split_leakage`                     | Warning: near-duplicates between the training and evaluation splits                            | Remove the duplicates and create a new version                                  |
| `checkpoint_template_mismatch`      | The checkpoint to resume from comes from another template                                      | Resume with the same template, or use **Start from a previous version**         |

### Why a training job fails

| Code                     | What it means                                                                          | What to do                                                                                                                                            |
| ------------------------ | -------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| `oom`                    | GPU memory ran out                                                                     | Wait for the auto-downscale; then the OOM steps above                                                                                                 |
| `runtime`                | The container ended with a runtime error                                               | Read the last exception line in the **Raw output**; fix the setting and clone                                                                         |
| `data_error`             | The training script could not read the data, or the answer is cut off in most examples | Read the message: fix the bad rows; if answers are cut off, raise `max_seq_length` or drop the field that makes the prompt long from the mapping      |
| `non_finite_loss`        | The loss or the gradient became NaN; training was stopped                              | Check the preview's warning about examples with a cut-off answer; lower the learning rate, use bf16                                                   |
| `orphaned`               | The worker's heartbeat stopped                                                         | **Resume from checkpoint**; if it happens again, check the Infrastructure page                                                                        |
| `worker_stopped`         | The worker was restarted or updated                                                    | Resume from the last checkpoint                                                                                                                       |
| `training_timeout`       | The job went past the 24-hour time limit (`TRAINING_JOB_TIMEOUT_HOURS`)                | Akort resumes from the last checkpoint by itself (`TRAINING_AUTO_RESUME_MAX`, 3 by default); if it did not, the page says why, and you resume by hand |
| `queue_lost`             | The job lost its queue entry twice                                                     | Check Redis and the GPU worker, and start the job again                                                                                               |
| `training_launch_failed` | The training container could not be started                                            | Read the raw output; check the image, the disk and the worker                                                                                         |
| `post_processing`        | Training finished, but a later step (version, report, log archive) failed              | The weights are intact; create the missing version from the **Checkpoints** tab                                                                       |
| `infrastructure`         | An infrastructure error (for example, storage credentials could not be issued)         | Check the disk and node state on the Infrastructure page, then clone                                                                                  |

### Evaluation errors

| Code                              | What it means                                                   | What to do                                                        |
| --------------------------------- | --------------------------------------------------------------- | ----------------------------------------------------------------- |
| `evaluation_requires_real_runner` | A DEMO installation cannot run evaluations                      | A real compute provider is needed                                 |
| `version_without_checkpoint`      | The version has no weights                                      | Run the training again, or choose another version                 |
| `task_type_not_evaluable`         | This task type is not in the evaluation pipeline                | Use the Retrieval page for embedding and reranking                |
| `split_not_found`                 | The split the suite measures is missing or empty in the dataset | Create a new suite that measures an existing split                |
| `run_config_not_supported`        | Measurement settings were sent per run                          | Put the settings in the `metric_config` of a new evaluation suite |

### Inference sessions

| Code                                     | What it means                                                                                                  | What to do                                                                                     |
| ---------------------------------------- | -------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| `inference_not_supported`                | A DEMO installation cannot open sessions                                                                       | You need `local-docker` on NVIDIA or `local-process` on a Mac                                  |
| `inference_memory_cap`                   | The total memory share of sessions goes over the cap                                                           | Stop another session, or lower the **Memory share**                                            |
| `inference_fraction_too_small`           | The memory share chosen by hand is not enough for the model                                                    | Choose the smallest share the message gives, or leave the slider alone                         |
| `inference_model_too_large`              | The model does not fit on this card in a session at all                                                        | Choose a smaller model                                                                         |
| `inference_memory_reserved`              | Not enough memory is left for a job because of an open session                                                 | Stop the session, or lower its share                                                           |
| `inference_engine_mismatch`              | The model can be served only with vLLM, and this installation's engine is transformers                         | Open the model on an NVIDIA installation                                                       |
| `inference_engine_unavailable`           | The requested engine is not available here (the TensorRT-LLM image is not built, or the installation is a Mac) | Choose **Automatic**, or run `make build-inference-trtllm` on the GPU node                     |
| `inference_engine_needs_full_model`      | TensorRT-LLM does not serve a base model plus LoRA                                                             | Make a merged export of the version, or choose vLLM                                            |
| `inference_engine_setting_unsupported`   | A vLLM setting you changed has no TensorRT-LLM equivalent                                                      | Set it back to the default, or choose vLLM                                                     |
| `inference_model_not_servable`           | The chosen model does not generate text                                                                        | Choose an LLM or an LLM version                                                                |
| `inference_no_merged_export`             | **Merged** weights were chosen, but the version has no finished merged export                                  | Make a **Merged safetensors** or **vLLM-ready** export of the version, or choose **Automatic** |
| `inference_weights_not_applicable`       | A weights choice was made for a full-weight version or an embedding session                                    | Leave the choice on **Automatic**                                                              |
| `inference_not_ready`                    | The session is not **Ready** (loading, stopped or expired)                                                     | Wait for it to be ready, or open a new session                                                 |
| `engine_error`                           | The engine's own error; in chat, usually a context overflow                                                    | **Clear**, or lower **Max tokens**                                                             |
| `inference_unreachable`                  | The API could not reach the engine; the session may have closed                                                | Check the session's state                                                                      |
| `inference_startup_timeout`              | The engine was not ready within 1800 seconds                                                                   | Read the **Engine output**; check the model download and memory                                |
| `inference_exited` / `inference_crashed` | The engine closed before it was ready, or while running                                                        | The last lines of the **Engine output** give the reason                                        |
| `gated_repo`                             | A gated repository, and no Hugging Face token configured                                                       | An administrator or platform operator enters a download token                                  |
| `inference_session_active`               | An open session cannot be deleted                                                                              | **Stop** first, then **Delete**                                                                |

### Models, approval and publishing

| Code                              | What it means                                                             | What to do                                                                                                                     |
| --------------------------------- | ------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| `invalid_model_status_transition` | This state change is not allowed (for example, promoting a draft)         | **Mark as validated** first                                                                                                    |
| `promote_gate_override_required`  | The promotion gate stopped the version; a reason is required              | Fix the cause, or write an **Override justification**                                                                          |
| `promote_blocked`                 | A hard block (for example, a DEMO version)                                | A reason does not get past it; produce a real version                                                                          |
| `two_person_rule`                 | The two-person rule is on in the project                                  | **Request approval**; someone else approves it                                                                                 |
| `self_approval_forbidden`         | You cannot approve or reject your own request                             | Someone else with `model:approve` in the project (**Approver**, **Maintainer**, **Owner** or an administrator) must approve it |
| `mock_version_not_allowed`        | This action is not possible with a DEMO version                           | Train with a real provider                                                                                                     |
| `hf_publish_token_missing`        | No Hub publish token is configured                                        | An administrator or platform operator enters a publish token with write access                                                 |
| `dossier_incomplete`              | The dossier has missing items                                             | Complete what is missing on the **Dossier** tab                                                                                |
| `base_license_unknown`            | The base model's license is not in its catalog entry                      | Check the license on the model's Hugging Face page, and ask your administrator to record it                                    |
| `hub_source_not_ready`            | The chosen source has no export                                           | Finish that export first                                                                                                       |
| `export_already_running`          | An export for the same version and target is running                      | Wait for it to finish                                                                                                          |
| `llama_cpp_not_configured`        | The llama.cpp path for GGUF is not configured (host)                      | `LLAMA_CPP_DIR` and `LLAMA_QUANTIZE` must be set                                                                               |
| `target_not_supported_on_host`    | This target cannot run on a Mac (`local-process`), for example vLLM-ready | Run the target on an installation with CUDA                                                                                    |
| `target_requires_causal_lm`       | The target needs a text-generating model                                  | Use **Packaged archive (zip)**                                                                                                 |

### Deleting and confirmation text

| Code                    | What it means                                                        | What to do                                                 |
| ----------------------- | -------------------------------------------------------------------- | ---------------------------------------------------------- |
| `confirmation_mismatch` | The name typed to confirm does not match                             | Type the record's name exactly (`step-N` for a checkpoint) |
| `checkpoint_protected`  | A protected checkpoint cannot be deleted                             | **Remove protection** first                                |
| `checkpoint_best`       | The run's best checkpoint                                            | If you mean it, **Delete anyway**                          |
| `checkpoint_in_use`     | The checkpoint holds the weights of a model version                  | Archive those versions first                               |
| `version_in_use`        | The data version is used by a training run, a suite, labeling or RAG | Archive the dataset instead of deleting it                 |
| `suite_is_gold`         | The gold set cannot be deleted                                       | Remove the gold mark first                                 |

### Account, permissions and security

| Code                        | What it means                                                                     | What to do                                                                                                                              |
| --------------------------- | --------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| `invalid_credentials`       | Wrong email or password                                                           | Try again; repeated failures hit the rate limit                                                                                         |
| `login_rate_limited`        | Too many failed attempts (HTTP 429)                                               | Wait as long as `Retry-After` says                                                                                                      |
| `session_revoked`           | The session was closed (password changed, MFA reset and so on)                    | Sign in again                                                                                                                           |
| `permission_denied`         | Your role does not allow this action (HTTP 403)                                   | The missing permission is in `detail.permission` (for example `model:promote`); the project owner or an administrator changes your role |
| `project_archived`          | The project is archived and cannot be changed (HTTP 409)                          | The project owner or an administrator must unarchive it                                                                                 |
| `api_token_not_allowed`     | The action cannot be done with an API token                                       | Do it in a signed-in session in the interface                                                                                           |
| `api_token_scope_missing`   | The token lacks the scope needed                                                  | Create a new token with the right scope                                                                                                 |
| `mfa_code_invalid`          | The code is wrong or expired                                                      | Check that the device's clock is right, and enter a new code                                                                            |
| `mfa_locked`                | The second step is locked after 5 wrong codes                                     | Wait 15 minutes                                                                                                                         |
| `mfa_setup_required`        | MFA is required for your role but not set up                                      | Sign in again and finish the setup                                                                                                      |
| `oidc_local_account_exists` | A local account with the same email exists; SSO does not link to it automatically | Contact an administrator                                                                                                                |

## Asking for help

### Where you see the error

- The preflight panel: the blocks and warnings before a job starts, each with its own code.
- The failed run card: **Likely cause**, **What to do**, **Last error lines from the log** and the
  untranslated **Raw output** block, with **All logs** and **Clone and fix** below them.
- The **Logs** tab of the run page: the run's live output, with a level filter and search.
- Export details: **Recent logs** and **Tools used**.
- An inference session: the **Engine output** on the **Engine** tab.

### Reading logs

1. Look at the summary sentence and the code first; most of the time, what to do is there.
2. If the raw output has a stack trace, the real cause is the exception line at the bottom; the
   lines above it are the call chain.
3. On the Logs tab, use the level filter to show only errors and warnings, and search for words
   such as "error" or "out of memory".
4. If a setting is named (a metric or a field name), clone the run and change that setting.

> **Technical detail:** Server-side logs are the administrator's job: `make logs` follows every
> service, `docker logs -f akort-api-1` only the API. On a Mac the workers run on the host, so
> their output is in the terminal where `make worker-host` is running. Every API response carries
> an `X-Request-ID` header, and the same id appears in the server log.

### What to share when you ask for help

- The address: the page address of the run, evaluation or session; the job id is in it (for
  example `/app/runs/<job-id>`).
- The code and the message: the error text and code on screen, and the `request_id` from the
  response if you use the API.
- The last lines of the raw output: the bottom of the stack trace is enough.
- The context: the template, base model, dataset version, the settings you changed and what
  preflight said; the type of installation (**Settings → System → Compute provider**).
- A report: **Download Markdown** from the run page's **Report** tab or the **Reproduction bundle**
  from the **Configuration** tab; for inference, the **Report (zip)**. These packages contain no
  secrets.

> **Warning:** Reports and bundles contain your configuration, and fields such as the system
> prompt and the sample prompts can carry business information. Read them before you share them.

### Never share

- Your password, MFA codes and recovery codes.
- API tokens (they start with `akt_`), Hugging Face tokens (`hf_`) and Kaggle tokens.
- The contents of the `.env` file (`SECRET_KEY`, `MINIO_ROOT_PASSWORD`, the database password).
- Expiring download links: anyone who has the link can download the file until it expires.
- Rows from datasets classified as Restricted or Confidential, and personal data.

> **Note:** Akort does not show secrets in the interface: the **What actually runs** panel shows
> only the names of environment variables, and saved tokens are masked. The risk comes when you copy
> terminal output or configuration files.

## Checklist

- You read the error code and looked up its meaning in the tables in this chapter.
- For a failed job, you found the exception line at the bottom of the **Raw output**.
- For a job waiting in the queue, you looked at the [Infrastructure](/app/infrastructure) page
  first.
- For a gated model, you checked that the token and the Hugging Face access approval belong to the
  same account.
- When asking for help, you shared the address, the code, the `request_id` and a report, and no
  secrets.
