# Models, exports and publishing

When a training run completes, its weights are recorded as a **model version**. A version is
reviewed, promoted through gates, exported in the format you need and, if you choose, published
to the Hugging Face Hub. This chapter covers version states, the promotion gates (the gold set
and the compliance dossier), the two-person rule, the model card, which export target to use
when, merging LoRA, GGUF quantization levels, the rules of Hub publishing, and how to verify
downloaded files.

## Models and versions

- A model (a fine-tuned model) is a named record in a project. It holds the base model, the task
  type and the modality. It holds no weights; it groups versions.
- A model version is a numbered (v1, v2, …) release of a model. It is linked to one completed
  training run and one **checkpoint** of that run. It keeps a copy of the training metrics at the
  moment it was created, its status, notes, and whether it is a DEMO version.

A version's "weights" are its source checkpoint. Evaluation, inference sessions, exports and
publishing all use that checkpoint; if the checkpoint is deleted, none of them can run.

> **Note:** Model records and the promotion flow live in the platform's own database. MLflow is
> used only for experiment tracking; the MLflow Model Registry is not used.

### How a version is created

There are two ways:

1. Automatically: if you filled in **Name of the model to produce** in the
   [New training run](/app/runs/new) form, a version in the **Draft** state is created from the
   best checkpoint when the run completes successfully. If the field is left empty, no version is
   created. In hyperparameter sweeps, each trial's version is saved under the model name in the
   sweep form (or the sweep's name if that is empty).
2. By hand: with **Create version** on the run's page. In the window you choose **Existing
   model** or **New model**, pick a checkpoint from **Source checkpoint** (the best one is
   marked) and optionally add **Notes**. The model and the run must be in the same project; a
   version cannot be created from a deleted checkpoint.

The manual way is useful to record a step other than the best checkpoint, for example the
last checkpoint before overfitting started.

### Where to find them

- [Models](/app/models): models and their versions. The view picker at the top offers **By
  model** and **All versions**.
- [Registry](/app/registry) (the **All versions** view): every version in the project, with a
  **Status** filter and a **Show DEMO versions** switch.
- The **Model version** page (`/app/models/versions/<id>`): the tabs **Details**,
  **Evaluations**, **Files**, **Exports**, **Model card** and **Dossier**. The **Ready to
  promote** list on the right shows what is done and what is missing for promotion.

## Version states

| Code        | In the interface | Meaning                                                                                       |
| ----------- | ---------------- | --------------------------------------------------------------------------------------------- |
| `draft`     | **Draft**        | New; nobody has reviewed it yet                                                               |
| `validated` | **Validated**    | Someone reviewed the results and marked it as a candidate for promotion                       |
| `promoted`  | **Promoted**     | The model's current, approved version. Only one version of a model is in this state at a time |
| `archived`  | **Archived**     | No longer used                                                                                |

> **Warning:** **Promoted** means promoted in the registry. It does not mean published to the
> Hugging Face Hub. Hub publishing is a separate export job (see
> [Publishing to the Hugging Face Hub](#publishing-to-the-hugging-face-hub)).

Allowed transitions:

| Current state | Can move to                                   |
| ------------- | --------------------------------------------- |
| Draft         | Validated, Archived                           |
| Validated     | Promoted (through the gates), Draft, Archived |
| Promoted      | Archived                                      |
| Archived      | Draft                                         |

Any other transition is refused with `invalid_model_status_transition`. A draft version cannot be
promoted directly: first it is validated with **Mark as validated**. Validation passes no gate; it
is a decision you make after reviewing the evaluation.

When a version is promoted, the version of the same model that was **Promoted** until then becomes
**Archived** automatically.

### Archiving and unarchiving by hand

**Archive** in the version page's header archives the version (`model:delete`: Maintainer, Owner
or administrator). Archiving deletes nothing:

- The weights, checkpoints, measurements and model card stay where they are.
- The version still appears in lists, with an **Archived** badge.
- It is not offered in the windows that start an evaluation or open an inference session, and it
  cannot be promoted.

Before you archive a **Promoted** version, the window warns that the model will then have no
promoted version. On an archived version's page, **Unarchive** takes it back to **Draft**. Both
actions are written to the audit log. In the API the same is done through the status endpoint
(`POST /api/v1/model-versions/{id}/status` with the body `{"status": "archived"}` or
`{"status": "draft"}`).

### Deleting a version

**Delete** in the version page's header deletes a version permanently (`model:delete`, like
archiving; it also works in an archived project, because it is cleanup). To confirm, you type the
version's full name, such as `log-classifier v2`. The version record and its model card are
deleted, and the deletion is written to the audit log as `model_version.delete`. The weights are
not deleted: they belong to the training's checkpoint. Once a training has no versions left, you
can delete it from its page, and its checkpoints and stored files go with it (see
[Deleting a run](/app/docs/egitim-nasil-calisir#deleting-a-run)).

A version is kept, and the window says why, when:

- it is **Promoted** (`version_promoted`): archive it first;
- exports were made from it (`version_has_exports`): delete them on the **Exports** page;
- it was evaluated (`version_has_evaluations`): its results go when their evaluation set is
  deleted;
- trainings started from its weights (`version_has_derived_trainings`): they would lose where
  they started from;
- a RAG index embeds with it (`version_used_by_rag`): delete the corpus that holds the index;
- an approval request for it is pending (`version_approval_pending`).

Inference sessions and RAG measurements that used the version keep the source they recorded. A
deleted version's number is not given out again: after v2 is deleted, the next version is v3. In
the API: `POST /api/v1/model-versions/{id}/delete` with the body
`{"confirm_name": "<model name> v<number>"}`.

## Promotion gates

On a validated version, **Promote** opens the **Promotion gate** window (`model:promote`:
Maintainer, Owner or administrator; the button is shown only with this permission). The window
checks two gates together and gives its result in one of three tones:

- **Can be promoted:** the gates pass.
- **Can be promoted with a written reason:** a gate is blocked, but can be passed with a written
  justification.
- **Promotion blocked:** it cannot be passed even with a justification.

### The gold-set gate

The gold set is the one evaluation suite marked as the "gold standard" in a project (at most one
per project). The gate asks: is this version better on the gold set than the version promoted
now? To define a gold set and run evaluations, see [Evaluation](/app/docs/degerlendirme).

The gate takes the latest completed evaluation of the candidate and of the promoted version on
the gold set, and compares the suite's primary metric (the one set in the suite's settings, or
inferred from the result). Which direction is "better" depends on the metric: higher is better for
accuracy, lower for loss or WER.

| Situation                                                                                                                                                                                                                     | Result                                                                                                           |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| The project has no gold set                                                                                                                                                                                                   | Passes; the gate does not apply (the **Ready to promote** list says it passed without a measurement)             |
| The candidate was not evaluated on the gold set                                                                                                                                                                               | Needs a justification                                                                                            |
| The model has no promoted version                                                                                                                                                                                             | Passes (first promotion)                                                                                         |
| The promoted version has no gold result                                                                                                                                                                                       | Passes; no comparison was possible                                                                               |
| The candidate and the promoted version were measured at different precision (`precision_mismatch`, `llm-sft` only; for example one with a 4-bit base and one with bf16, or the promoted version's precision was not recorded) | Needs a justification; the comparison is treated as invalid. Evaluate the promoted version on the gold set again |
| The primary metric cannot be compared on both sides                                                                                                                                                                           | Passes; the gate does not apply                                                                                  |
| The candidate is better                                                                                                                                                                                                       | Passes. If the difference is smaller than the measurement uncertainty, that is noted as well                     |
| The values are exactly the same                                                                                                                                                                                               | Needs a justification (better was not shown)                                                                     |
| The difference is below the measurement uncertainty                                                                                                                                                                           | Needs a justification                                                                                            |
| The candidate is worse                                                                                                                                                                                                        | Needs a justification                                                                                            |
| A DEMO (mock) version                                                                                                                                                                                                         | Hard block                                                                                                       |

The gate does not only compare two numbers; it also says whether the difference is real or noise:

- Both versions answered the same gold set examples, so the gate computes the 95% interval
  of the per-example (paired) difference, candidate minus promoted. If the interval holds
  zero, the difference counts as noise. The promote window shows it in the **Paired
  difference (95%)** row.
- Only when no paired result is possible (a metric without per-example scores, such as
  ROUGE-L or WER, or prediction files that cannot be matched) do the older signals decide:
  overlapping confidence intervals, or a difference below the minimum detectable difference.

On a gold set of 51 examples, for example, a difference of 5 percentage points may not be
distinguishable from noise. If the candidate is better, promotion is still allowed, but the gate
adds the note that the difference is smaller than the measurement uncertainty. If the candidate is
worse, equal, or its difference is at noise level with no improvement shown, promotion needs a
justification. The window shows the candidate and the promoted version metric by metric in a
table; if latency was measured on both, the latency difference (p50, p95, mean) is in the table
too: quality may have gone up while latency did as well.

### The evidence gate: the dossier

The second gate checks whether the way the version was produced is documented. The **Dossier**
tab on the version page (the **Technical file (Annex XI)**) has 15 items that follow the
structure of Annex XI of the EU AI Act, and each item is in one of five states:

| State        | Meaning                                                                                                                                                                                                               |
| ------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| measured     | The platform measured it itself (compute, duration, data hashes, metrics)                                                                                                                                             |
| declared     | A person declared it (license, intended use)                                                                                                                                                                          |
| derived      | It could not be measured directly and rests on another measurement the regulation allows. Apple MPS, for example, does not measure power, so the energy item points to the amount of compute instead of a made-up kWh |
| missing      | Required but absent: the gate does not pass                                                                                                                                                                           |
| out of scope | Outside the platform's scope, with the reason written down (the adversarial testing and system architecture items)                                                                                                    |

If items are missing, promotion is blocked and the window lists them by name, with a link to where
each is completed. Common gaps:

| Gap                                                                                                                       | Where to complete it                                                        |
| ------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------- |
| Model declarations: **Intended use**, **Acceptable use policy** (required); **Known limitations**, **Contact** (optional) | The **Model declarations** form on the **Dossier** tab                      |
| Unanswered questions in the dataset datasheet                                                                             | The dataset's datasheet (see [Datasets and labeling](/app/docs/veri))       |
| The base model's or the dataset's license is not recorded                                                                 | The catalog or dataset record                                               |
| No train/eval leakage scan has been run on the dataset                                                                    | The dataset's page                                                          |
| No evaluation with complete evidence lines                                                                                | Evaluate the version on a suite (see [Evaluation](/app/docs/degerlendirme)) |
| The base model's parameter count is not recorded                                                                          | The base model catalog                                                      |

On the **Dossier** tab, **Download Markdown** downloads the file; the audit log records who
downloaded it. The **Promotion record** is at the bottom of the tab. The file follows the
structure of Annex XI and shows the evidence; it is not a legal conformity assessment.

> **Note:** The evidence gate can be passed with a justification for promotion, but not for Hub
> publishing: once the weights are outside, completing the file no longer means anything.

### Passing with a justification (override)

When a gate needs a justification, the window shows an **Override justification** field (at most
1000 characters). If you press **Promote** without writing one, the field is marked and gets the
focus. The justification is:

- written to the audit log as an action separate from an ordinary promotion (**Forced
  promotion**, `model_version.promote_override`),
- added to the dossier's **Promotion record**.

If both gates are blocked, both reasons are shown together, so the person writing the
justification decides knowing which gap they are skipping. When promotion is stopped at the gate
(a hard block, or an attempt without a justification), a `gate.blocked` webhook event is sent.

> **Tip:** A justification should tell a later reader _why_ you took the risk, for example: "The
> gold-set difference is at noise level, but the new version is 30% better on latency; we promote
> it because of the production latency limit."

### The two-person rule

An administrator can turn on the **Two-person rule** for a project (the project's **Governance**
window on the [Projects](/app/projects) page). With the rule on, **promotion** and **Hub
publishing** are not done directly; they wait for approval from someone other than the requester.

1. On the version page, the **Promote** button becomes **Request approval**. If the gate needs a
   justification, it is written **in the request** and shown to the approver.
2. The gate is checked when the request is created: a request with a hard block (a DEMO version,
   a draft, or an incomplete dossier for Hub publishing, for example) is **not created**, so an
   approver never faces an action that cannot run. A second pending request for the same action
   cannot be opened.
3. The request goes to the [Approvals](/app/approvals) page (the **Administration** section of
   the sidebar).
4. Someone other than the requester with `model:approve` in the project (**Approver**,
   **Maintainer**, **Owner** or administrator) chooses **Approve and run**. Approving Hub
   publishing also needs `export:publish` (**Maintainer**, **Owner**, administrator); an
   **Approver** can only reject a publish request. The gate is checked again at the moment of
   approval: if the dossier lost items in the meantime, or a better version was promoted, the
   request closes as **Failed** with the reason.
5. An approved promotion runs at once; an approved Hub publish is added to the export queue.

Rules: you cannot approve or reject your own request (you can only **Cancel request**); a note is
required to **Reject**; approval cannot be given with an API token. Request states: **Pending**,
**Executed**, **Rejected**, **Cancelled**, **Failed**.

### Demo versions

On a demo install (the `mock` provider), training does not really run: fake metrics are produced
to try the interface, and there are no real weights. Versions from these runs carry a **DEMO**
badge and:

- **cannot be promoted** (not even with a justification), so a fake result never enters the
  records as "promoted",
- cannot be exported or published to the Hub,
- are not listed in the inference session picker,
- **are shown** in the **Registry** by default (**Show DEMO versions** starts on; in the API
  `include_mock` defaults to `true`); turn the switch off to hide them.

On the version page, the evaluation, export and publishing buttons are hidden for a DEMO version.

## Model card

The **Model card** tab shows the version's automatically generated card. The card is used in two
places: in the interface, and as the repository's `README.md` when publishing to the Hub. So it is
in the Hugging Face card format: YAML front matter (license, base model, tags, and `model-index`
if the model was evaluated) and an English body (the Hub's common language).

The card's sections: model details, a usage example, the training method and hyperparameters,
what was measured during training and the library versions, evaluation results, training data,
limitations and intended use, measured failure modes, what was not measured, the available export
formats, and the license.

Only values that were really measured or recorded are written to the card; an unknown field is
marked as unknown. For a model that was not evaluated, no `model-index` section is generated at
all: an empty list of metrics would look "evaluated" on the Hub.

The card is generated again from the current records every time it is shown and with every
export, so a new evaluation or export shows up in it on its own. If you have write permission,
**Edit card** on the tab opens the text, starting from the generated card; **Save card** keeps
your edit, and **Back to the generated card** removes it. Under the tab's title, the card is
marked **Auto-generated** or **Edited**. API endpoint: `PUT /api/v1/model-versions/{id}/card`
(`edited_markdown`; empty text goes back to the generated card).

> **Warning:** Once an edited card is saved, that edited text is the card that is shown and
> published; evaluations or exports added later do not show up in it on their own.

The card becomes `README.md` when publishing to the Hub and travels as `MODEL_CARD.md` inside the
**Packaged archive (zip)**, so the license and restrictions are never separated from the weights.

## Exports

Akort does not serve models in production; you **export and download** them. An export is a
separate job: it is queued, runs in its own container (as a process on the host on a Mac) and
does not hold up the API. On the version page, **Start export** opens a window where you choose
the **Target**; jobs are listed on the [Exports](/app/exports) page. The Hugging Face Hub is not
in that list: it asks for a repository, a source and a visibility, so it starts from the
**Publish to Hugging Face Hub** window on the version page.

### Targets

| Target (interface)         | Code                 | Produces                                                                                                            | Needs                                                                         | GPU queue | On a Mac                             |
| -------------------------- | -------------------- | ------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------- | --------- | ------------------------------------ |
| **Adapter only**           | `adapter-only`       | LoRA weights, `adapter_config.json`, `README.md`, `LICENSE_NOTICE.txt`                                              | A LoRA adapter                                                                | No        | Yes                                  |
| **Merged safetensors**     | `merged-safetensors` | A full model with the adapter merged into the base: safetensors, tokenizer, `config.json`, `generation_config.json` | LoRA, a text-generating model                                                 | Yes       | Yes                                  |
| **GGUF (llama.cpp)**       | `gguf`               | A separate `.gguf` file for each chosen quantization                                                                | LoRA, a text-generating model, llama.cpp                                      | No        | Yes (the llama.cpp path must be set) |
| **vLLM-ready**             | `vllm-ready`         | A merged model plus a check that vLLM can load it                                                                   | LoRA, a text-generating model, CUDA                                           | Yes       | No                                   |
| **Ollama Modelfile**       | `ollama-modelfile`   | A GGUF file plus a `Modelfile`                                                                                      | As for GGUF                                                                   | No        | Yes (the llama.cpp path must be set) |
| **Packaged archive (zip)** | `bundle-zip`         | Weights, model card, metrics, training configuration and a sha256 list in one zip                                   | Only a checkpoint (any template)                                              | No        | Yes                                  |
| **Hugging Face Hub**       | `huggingface-hub`    | An upload to a Hub repository                                                                                       | See [Publishing to the Hugging Face Hub](#publishing-to-the-hugging-face-hub) | No        | Yes                                  |

The "GPU queue" column marks the steps that need memory, such as merging and loading in vLLM; the
details say **Uses the GPU queue**. On unified-memory installs such as a DGX Spark, every
container job goes through the single GPU queue anyway.

The **vLLM-ready** check opens the model on the same engine as an inference session and needs the
same host RAM (about 3,200 MB). If the automatic limit (free memory minus 1.5 GB) is lower, the
container is not started at all. The job closes with `launch_failed`, and the text gives the
memory needed and the memory available. On a workstation with a desktop open, close other
applications and try again. Thanks to this early check, the job does not fail halfway with an
unexplained out-of-memory (OOM) error.

The first five targets in the table need a text-generating (causal LM) model with a LoRA adapter;
the conversion scripts load the model with `AutoModelForCausalLM`. For a version from a template
that produces a full model (classifiers, embedding, vision or speech models, full fine-tuning),
these targets are refused when the job is created:

- `target_requires_adapter`: the target needs a LoRA adapter, and the template produces a full
  model.
- `target_requires_causal_lm`: the target needs a text-generating model, and the template
  produces another task type.

For these models the **Packaged archive (zip)** always works, and you can also download the files
one by one from the **Files** tab. For what each template produces, see
[Training templates](/app/docs/sablonlar).

When a job is created, these are checked as well: the version is not DEMO, the source checkpoint
exists and is not deleted, no other job for the same version and target is running
(`export_already_running`), and the target can run on this install
(`target_not_supported_on_host`). On an install without network egress, targets that load the
base model are not queued if the model is not in the local cache.

### What merging a LoRA adapter means

LoRA training does not change the base model's weights; it adds two small matrices (A and B) next
to some layers and trains only those. At inference, a layer's effective weight is:

```
W' = W + (lora_alpha / r) × B × A
W: base weight (d × k)   B: d × r   A: r × k   r: the LoRA rank
```

**Merging** computes this sum once and writes the result (`W'`) in place of the base model. The
platform does this with PEFT's `merge_and_unload()`.

|                 | Adapter only                                                  | Merged model                                                              |
| --------------- | ------------------------------------------------------------- | ------------------------------------------------------------------------- |
| Size            | Small (usually tens to hundreds of MB, depending on the rank) | The full size of the base model                                           |
| To use it       | Needs the base model and the PEFT library                     | Loads like a standard model; no PEFT needed                               |
| Several tasks   | Several adapters can share one base                           | A full copy per task                                                      |
| Inference speed | The adapter's computation can add overhead                    | No overhead                                                               |
| Going back      | The adapter stays separate                                    | Merging cannot be undone, but the source checkpoint stays on the platform |

Choose **Adapter only** when you ship to an environment that already uses the same base model, or
when you keep several task adapters. Choose a merged model when you will use it in a tool that
does not know PEFT (llama.cpp, Ollama, a plain transformers script) or will convert it to GGUF.

> **Note:** As general knowledge, an adapter trained on a 4-bit quantized base (QLoRA) does not
> produce exactly the same numbers once merged into a 16-bit base; the difference is usually
> small. If quality matters, evaluate the merged model too. Quantization during training and
> quantization for export are different things: the first decides how the weights are loaded into
> memory during training, the second the format of the file produced after training (see
> [Training parameters](/app/docs/egitim-parametreleri#quantization-and-optimizer)).

### Adapter only

The deliverable files in the checkpoint are copied. Training state files (`optimizer.pt`,
`scheduler.pt`, `rng_state.pth`, `trainer_state.json`, `training_args.bin`) and the platform's
internal manifest files are left out: they are needed to resume training from a checkpoint, have
no use in a delivered package, and `optimizer.pt` alone can be larger than the weights. If the
checkpoint has no `adapter_config.json`, the job fails. `README.md` and `LICENSE_NOTICE.txt` carry
the base model's license.

### Merged safetensors

The base model is loaded, the adapter is merged, and the result is saved as safetensors; the
tokenizer and `generation_config.json` are added. If the output is incomplete (no config,
generation_config, safetensors or tokenizer file), the job fails. The data type can be chosen in
the API with `dtype` (`bfloat16` or `float16`); a job started from the interface uses `bfloat16`.
It runs in the GPU queue.

Use it to run the model with standard tools such as transformers, vLLM or TGI, or to publish a
full model to the Hub (the Hub's **Merged full model** source is this target's output). An
inference session opened from this version serves this output by default too: LoRA is not
applied at run time, so it is faster with concurrent requests (see
[Weights: merged model or adapter](/app/docs/cikarim#weights-merged-model-or-adapter)).

### GGUF quantization

GGUF is the single-file model format of the llama.cpp ecosystem: weights, tokenizer and metadata
in one file. llama.cpp, Ollama and similar tools run this format on a CPU and on Apple Silicon.

The steps on the platform:

1. The base model is loaded on the CPU as `float16`, and the adapter is merged.
2. llama.cpp's `convert_hf_to_gguf.py` script produces an F16 GGUF.
3. `llama-quantize` runs for each chosen quantization; each result is saved as a separate
   artifact.

Supported levels (**Quantization options** in the interface; the default is `Q4_K_M`):

| Level    | Bits per weight (approx.) | Quality         | When                                                             |
| -------- | ------------------------- | --------------- | ---------------------------------------------------------------- |
| `F16`    | 16                        | Lossless        | A reference, or when you will quantize with other tools yourself |
| `Q8_0`   | 8.5                       | Nearly lossless | Quality first, with enough memory                                |
| `Q5_K_M` | 5.67                      | High            | The upper option for balancing quality and size                  |
| `Q4_K_M` | 4.83                      | High            | The most common choice: a balance of quality and size            |

The bit values come from the platform's quantization catalog (figures published by llama.cpp). A
rough file size:

```
size ≈ parameters × bits per weight / 8
7 billion parameters:  F16 ≈ 14 GB · Q8_0 ≈ 7.4 GB · Q5_K_M ≈ 5.0 GB · Q4_K_M ≈ 4.2 GB
```

The real size differs a little, because some tensors are kept at a different precision.

> **Technical detail:** `Q8_0` turns weights into 8-bit integers in blocks of 32 and stores a
> 16-bit scale per block: `(32 × 8 + 16) / 32 = 8.5` bits per weight. The "K" family (K-quants)
> splits blocks into sub-blocks and quantizes the scales too; the `_M` (medium) versions keep some
> tensors that are more sensitive to precision one level higher. That is why the effective bit
> count of `Q4_K_M` is 4.83, not 4.

When exporting a trained version, the interface lets you choose one level per job; the API
(`config.quantizations`) and the **GGUF from a base model** window allow several types in one
job. The importance matrix and the quality measurement are also available in the API for trained
versions. For every GGUF output, its size, its sha256 and the llama.cpp version that produced it
(`llama_cpp_commit`) are recorded.

On the container path, llama.cpp comes with the image. On a Mac (`local-process`) you must tell
`.env` where llama.cpp is; otherwise the job is refused before it is queued, with
`llama_cpp_not_configured`:

```bash
brew install llama.cpp                            # llama-quantize
git clone https://github.com/ggml-org/llama.cpp   # convert_hf_to_gguf.py
```

```
LLAMA_CPP_DIR=/Users/<you>/llama.cpp
LLAMA_QUANTIZE=/opt/homebrew/bin/llama-quantize
```

`LLAMA_CPP_DIR` must point to the source repository, where the converter script lives.

Evaluate the quantized model before you ship it: an inference session on the GGUF file and the
same evaluation suite tell you what quantization cost.

### GGUF from a base model (no training)

To convert a language model from the catalog to a GGUF series without training, use **GGUF from
a base model** on the [Exports](/app/exports) page. Use it to publish an open model's own GGUF
series or to try a model with llama.cpp and Ollama. The job is saved in the project chosen in the
top bar, and the calibration and evaluation datasets are chosen from that project.

The steps:

1. The model is downloaded from Hugging Face (gated models use the download token) or read from a
   local folder; the weights land in the shared HF cache.
2. `convert_hf_to_gguf.py` makes a **BF16** reference GGUF; F16 can be chosen too. Most open
   models are published in BF16.
3. Optionally, an **importance matrix (imatrix)** is computed: calibration text from the chosen
   dataset's text field is run through `llama-imatrix` on `Q8_0`. The imatrix tells the low-bit
   types which weights matter most and improves their quality noticeably. `IQ1_S`, `IQ1_M`,
   `IQ2_XXS`, `IQ2_XS` and `IQ2_S` cannot be made without it; the interface blocks them until
   **Compute an importance matrix (imatrix)** is on.
4. Optionally, quality is measured (**Measure quality (KLD, perplexity)**): the reference's token
   probabilities are saved on the evaluation text, then every type is compared with them on the
   same text using `llama-perplexity --kl-divergence`.
5. Each type is made, measured and uploaded in turn, and its local copy is deleted. The full
   series of a 9B model (about 100 GB) therefore does not pile up in the workspace; it is enough
   for the object store to have room.

Presets: **Recommended** is four types (`Q8_0`, `Q6_K`, `Q5_K_M`, `Q4_K_M`). **Full series**
follows the common community series: 19 types from BF16 to `IQ2_S`. The older `Q4_1`/`Q5_x`
types and the experimental `IQ1` types are left out of that series, but can be picked by hand.

The quality table (in the job details):

| Column               | Meaning                                                                                                                                                                                                                                           |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| KLD (mean)           | How far the type's token probabilities are from the reference on average (Kullback-Leibler). Lower is better. It is more sensitive than perplexity, because two models can reach the same perplexity while giving probability to different tokens |
| KLD 99%              | The divergence on the worst 1% of tokens: rare but large errors                                                                                                                                                                                   |
| Same token           | The share of tokens for which both models pick the same most likely token                                                                                                                                                                         |
| PPL, PPL / reference | Perplexity on the evaluation text, and its ratio to the reference                                                                                                                                                                                 |

> **Warning:** Do not use the same text for calibration and evaluation: the imatrix is tuned to
> that text, so the measurement comes out optimistic. Choose another dataset or another split. The
> interface warns when the same version and split are chosen.

Choose evaluation text that looks like what the model will be used for. llama.cpp saves the
reference's probabilities only down to a floor (16 below the most likely token's logit). On text
the model finds very unlikely, such as raw text for an instruction-tuned model, the actual next
token often falls below that floor, and the perplexity recomputed from the saved reference comes
out lower than the reference's own. The quality table and the model card draft then say so: on raw
Turkish text Gemma 4 12B's reference gave 106.3 instead of 127.7. The **PPL / reference** column
always uses the reference's own perplexity. KLD and the same-token rate stay correct, but they
describe text the model finds unlikely; compare them only with files measured on the same text.

To see how another release of the same model does on your text, list its GGUF files under
**Compare with other GGUF files**: at most four, one per line, as
`owner/repository/path/in/repository.gguf` or the file's Hugging Face address. The field appears
once the evaluation text is chosen. Before the job starts, each file is looked up on the Hub.
After the series is measured, each file is downloaded at the repository's current commit,
measured against the same reference on the same text, and deleted; it is never uploaded or
published. The quality table lists them under **Other GGUF files on the same text** with the
commit they were measured at, and the model card draft adds them as a table. A file of another
model or with another tokenizer cannot be compared: its row says so and the export goes on.
Comparing needs network access for jobs.

Next to every output, the base model's license and notice files (`LICENSE`, `NOTICE`, and
`TRADEMARK.md` and extra terms when present), `<prefix>.imatrix.gguf` and `<prefix>.quality.json`
are saved. The quality report holds the row count and SHA-256 digest of the calibration and
evaluation text, so a publication documents which text it was measured on. An empty file name
prefix uses the repository name. If you redistribute a model, follow its license's naming rule:
some licenses require the derived model's name to start with your own name.

On a Mac, `llama-imatrix` and `llama-perplexity` are looked up in the same folder as
`LLAMA_QUANTIZE` (Homebrew installs all three under `bin`).

A file larger than about three quarters of the job's memory is read from disk during the
imatrix and quality steps (`--no-repack`). For some types (`Q4_0`, `Q4_K`, `IQ4_NL`, and `Q8_0`
on Arm) llama.cpp otherwise copies the weights into a faster layout in memory, and that copy
cannot be paged out: a 27B `Q4_K_M` (15 GB) on a 16 GB machine would end the job with an
out-of-memory error. Reading from disk is slower, but the step finishes; the job log notes it.

Quantizing a large tensor takes memory too: `llama-quantize` keeps a slab of it of up to 8 GB, and
a model with a large vocabulary fills it (Muse Glimmer 1.5's token table needed about 10 GB in
all). Under a job memory limit Akort makes the slab smaller, the limit minus 4 GB; the files come
out the same, in more passes, and the job log notes it. If memory still runs out, the error names
the job's limit and the settings that set it (`TRAINING_JOB_MEMORY_HEADROOM_MB`,
`TRAINING_JOB_MEMORY_LIMIT_MB`).

A finished series is uploaded to a Hub repository with **Publish to Hugging Face** in the job
details. It needs the publish token and the `export:publish` permission, and asks for an approval
when the two-person rule is on.

- The model card (README.md) starts from the server's draft. The draft holds YAML front matter
  (`base_model_relation: quantized`), the file table with the quality columns, the measurement and
  imatrix method, usage with llama.cpp and Ollama, and provenance.
- You complete the notices and naming rules the license requires; the draft's "Before publishing"
  note reminds you.
- For a public repository you can turn on **Access gate (gated)**: people accept the terms before
  they can download.
- The repository gets the GGUF files, the license files, the imatrix, the quality report, the card
  and `SHA256SUMS`.
- The server downloads, uploads and deletes the files one at a time, so a series of tens of GB
  does not need disk room for a second copy.
- The repository's visibility follows the publish. Publishing to an existing private repository
  with **Public** chosen opens it. The access gate and the visibility are set before the first file
  is uploaded: a new repository starts private, gets its gate, then opens, so it is never public
  without its gate while files arrive.

### A large model in parts

A model's whole series does not always fit on the disk at once. For a 27B model, the download
(55 GB), the BF16 reference (55 GB) and eight finished types in the object store (about 140 GB)
add up to roughly 300 GB. Before it downloads anything, an export from a base model checks the
disk for two moments: the conversion (the download still missing and the reference) and the
importance matrix (the reference and its Q8_0, plus the download when the shared cache keeps it).
If either does not fit in the free space, it stops at once and says how much it needs. Both are
lower bounds; the finished types and the object store on the same disk come on top. Such a model
is made in parts of one or two types:

1. Start the first part with **Keep the conversion for the next part** turned on. It downloads
   and converts the model, computes the importance matrix and the reference probabilities, and
   makes its types. The BF16 reference, the importance matrix and the reference probabilities
   stay in the shared model cache, under `akort-gguf-series/`. The downloaded weights are deleted
   as soon as the reference exists, because the reference replaces them.
2. Publish the part with **Add to the existing repository** turned on (below), check the
   repository, then delete the export to free its space in the object store.
3. Start the next part of the same model with the same settings and the same file name prefix,
   with keeping turned on again. It reuses the kept files and only makes, measures and uploads its
   own types.
4. In the last part, also turn on **Last part: delete the kept files when it is done**.

A kept file is used again only while it still fits: the same model, intermediate type and file
name prefix, the same llama.cpp build, and for the importance matrix and the reference
probabilities the same text with the same chunk settings. Anything else makes it again, so every
file in a series comes from the same inputs. Two exports cannot use the same kept files at once;
the second one stops with a message. Keeping files needs the shared model cache
(`TRAINING_HF_CACHE_VOLUME`, set by default); an installation where every job has its own cache
refuses the option.

The kept files take about the size of the BF16 reference (55 GB for a 27B model) until the last
part deletes them. If you give up on a series, run one last part with the delete option, or
remove the model's folder under `akort-gguf-series/` in the `akort_hf-cache` volume.

With **Add to the existing repository**, a publish adds the part's files to what the repository
already holds:

- `SHA256SUMS` keeps the earlier entries and gets the new ones.
- The quality report (`<prefix>.quality.json`) gets this part's rows. A part measured against
  another reference, on another text or from another revision of the original model is refused
  before any large file is uploaded.
- With the option on, **Redraft with this repository name** reads the repository, so the card
  lists every file and every measured row in it.
- If the repository does not exist yet, the first part creates it private. Keep the earlier parts
  private, and choose **Public** (and the access gate) for the last one.
- A free Hugging Face account has a limit on private storage (about 100 GB). A large series can
  outgrow it before the last part; the publish then stops with "The Hugging Face account's private
  storage is full" and nothing is committed. Publish that part as **Public** (with the access gate
  if the license needs one): the repository opens before the upload, so its files count as public
  storage.

### vLLM-ready

This target produces the merged safetensors output, then verifies it by actually loading the
model in vLLM and generating one short prompt (16 tokens, temperature 0). The check runs in
`bfloat16`, without CUDA graphs (eager), with `max_model_len` 2048 by default; `max_model_len` and
`verify_load` can be changed in the API. If the check fails, the job is **Failed**. The result
(whether it loaded, the load time, a sample output) appears in the export details under **Tools
used**.

vLLM's memory share (`gpu_memory_utilization`) is set from the card's free memory **at that
moment**. The upper limit is `VLLM_GPU_MEMORY_UTILIZATION`. On a discrete GPU the share cannot be
larger than (free memory − 768 MB) / total memory; on unified memory, (free RAM − the operating
system's reserve) / total memory. If the desktop, an open inference session or another job holds
part of the card, the share shrinks on its own. If there is no room at all, the job stops with a
clear error ("Not enough free memory for the vLLM check (GPU)"); wait for the running training
run or session to finish, or turn the check off with `verify_load`. The export log says how the
share was chosen.

Use it when you will open the model on a vLLM server and want the answer to "do these files open
on this vLLM version?" before delivery. The check runs on the same image as inference sessions
(vLLM `v0.28.0`). It needs CUDA, so it does not run on a Mac; there, use **Merged safetensors** and
do the check on a machine with CUDA.

### Ollama Modelfile

This target follows the same steps as the GGUF target and also writes a `Modelfile`:

```
FROM ./model-Q4_K_M.gguf
PARAMETER temperature 0.7
# Base model: <base model> (<license>)
```

The `Modelfile` points to the first of the chosen GGUF files that is not the F16 reference. The
temperature defaults to 0.7; `temperature` and `system_prompt` (which adds a `SYSTEM` line when
given) can be set in the API. After you download both files to the same folder, the usual Ollama
commands are `ollama create my-model -f Modelfile`, then `ollama run my-model`.

### Packaged archive (zip)

This is the only target that works for every template: it needs no adapter, no text-generating
model and no GPU; its only input is the checkpoint folder. It is the way to deliver a classifier,
embedding, vision, speech or tabular model.

```
model/               weights and configuration (from_pretrained directly)
MANIFEST.json        size and sha256 of every file
metrics.json         the run's final metrics
training_config.json the configuration that produced the training
MODEL_CARD.md        the model card (when the version has one)
README.md            how to load this kind of model (the loader class for the task type)
LICENSE_NOTICE.txt   the base model's license
```

Training state files are left out. The zip is written without compression (STORED): weight files
do not compress anyway, and trying to compress them costs minutes on large models.

### Following and managing export jobs

Job states: **Queued**, **Preparing**, **Running**, **Completed**, **Failed**, **Cancelled**.

On the [Exports](/app/exports) page, click a row to open its details: duration, the base model's
license, whether it used the GPU queue, **Tools used** (library versions, the llama.cpp version,
the vLLM check), **Artifacts** and **Recent logs**. The details have their own address that you
can share (**Copy link**).

- Cancelling: a queued job is cancelled at once; for a running job the container is stopped and
  partial outputs are deleted.
- Deleting: **Delete export** permanently deletes the job and its outputs in the object store. To
  confirm, you type `<target>-<first 8 characters of the ID>` (for example `gguf-1a2b3c4d`). A
  running job cannot be deleted; cancel it first. An export that is the source of a running Hub
  publish, or that a queued or loading inference session is about to download, cannot be deleted
  (`export_in_use`), and neither can the record of a completed Hub publish
  (`publication_record_protected`).

## Publishing to the Hugging Face Hub

Hub publishing is the export target that uploads the weights and the model card to a Hugging Face
repository (`huggingface-hub`). It is the only export that takes weights out of the platform over
the network, and it cannot be undone: even if the repository is deleted later, the weights may
already have been downloaded, cached or indexed. That is why its rules are stricter than those of
the other targets. The publishing container computes nothing; it uploads files the platform has
already produced.

### The publish token

Publishing uses a Hugging Face token with write permission, separate from the download token. An
administrator or the platform operator enters it on the [Settings](/app/settings) page, under
**Credentials**, in the **Hugging Face publish token** field.

- The token is stored encrypted and never shown again. It is given only to the Hub publishing job;
  training and evaluation containers never see it. In the publishing container it is not written
  to `config.json` and does not reach the logs.
- The **Hugging Face download token**, used to download gated models, is not used for publishing;
  the two are separate so the download token can stay read-only.
- The interface shows the token's permission, and warns if a read-only publish token was entered.

### Blockers

The publish window lists the blockers as soon as it opens; it does not wait for you to type a
repository name and submit.

| Code                       | Kind                | Meaning                                                                                                  | What to do                                                                  |
| -------------------------- | ------------------- | -------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------- |
| `mock_version_not_allowed` | Block               | A DEMO version; the weights do not come from real training                                               | Train with a real provider                                                  |
| `no_source_checkpoint`     | Block               | The source checkpoint does not exist or was deleted                                                      | Use a version that has a checkpoint                                         |
| `hf_publish_token_missing` | Block               | No publish token is configured                                                                           | Ask an administrator to enter the **Hugging Face publish token**            |
| `base_license_unknown`     | Block               | The base model's license is unknown, so you risk distributing weights you have no right to               | Record the license in the catalog                                           |
| `dossier_incomplete`       | Block (no override) | The dossier has missing items                                                                            | Complete the missing items                                                  |
| `no_publishable_source`    | Block               | There is nothing to upload (a template that produces a full model, with no merged or GGUF export either) | Get the files from the **Files** tab or with the **Packaged archive (zip)** |
| `version_not_validated`    | Warning             | The version is not **Validated** or **Promoted**                                                         | Not a block: uploading a draft to a private repository is a legitimate use  |

The configuration is checked when you submit as well: the repository name cannot be empty, must
have the form `user/repository` with a single `/` (the `hub_repo_id_*` codes), and the chosen
source must be ready (`hub_source_not_ready`).

### Fields of the publish window

| Field                                         | Description                                                                                                                                                                                                                                                                 |
| --------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Repository**                                | `username/model-name` or `organization/model-name`. Both parts start with a letter or digit and may contain letters, digits, `-`, `_` and `.`; at most 96 characters. The repository is created if it does not exist                                                        |
| **What to upload**                            | **LoRA adapter (from the checkpoint)** · **Merged full model** · **GGUF files**. Only ready sources are listed: the adapter if the version comes from a template that produces LoRA; the other two if the version has a completed **Merged safetensors** or **GGUF** export |
| **Visibility**                                | **Private** (default) or **Public**                                                                                                                                                                                                                                         |
| **Commit message**                            | At most 200 characters; `Upload from Akort` when empty                                                                                                                                                                                                                      |
| **Open a pull request instead of committing** | When the repository is not yours, or you want a review first                                                                                                                                                                                                                |

The **What gets uploaded** box sums up what will go: the selected weights, the generated model card
as `README.md`, and the base model's license and terms. The model card **cannot be turned off**:
the license and restrictions have to travel with the weights. If the card cannot be generated,
publishing stops.

Not uploaded to the repository: training state files (`optimizer.pt`, `scheduler.pt`,
`rng_state.pth`, `trainer_state.json`, `training_args.bin`), the platform's internal manifest
files, and `.lock`/`.tmp` files.

### Private and public repositories

The default is **Private**; making a repository public by mistake is the one error that cannot be
undone. When you choose **Public**, the window shows a red warning ("Anyone will be able to
download these weights. Deleting the repository later does not recall copies that were already
fetched, cached or indexed."), the button reads **Publish publicly**, and the confirmation window
asks once more.

> **Warning:** The platform creates the repository in "use it if it exists" mode. Because of how
> the Hugging Face API behaves, the visibility setting applies only to a newly created repository;
> uploading to an existing public repository with **Private** selected does not make it private.
> Check the visibility of an existing repository on the Hub before you upload to it.

### Publishing step by step

1. Make sure an administrator has configured a publish token with write permission.
2. On the version's **Dossier** tab, check that no item is missing and that the base model's
   license is recorded.
3. To publish a full model or GGUF files, first run the matching export (**Merged safetensors** or
   **GGUF (llama.cpp)**) and wait for it to complete.
4. On the version page, press **Publish to Hugging Face Hub** (`export:publish`: Maintainer, Owner
   or administrator); any blockers appear in the window under the heading **Cannot publish**.
5. Fill in **Repository**, **What to upload**, **Visibility** and the other fields if needed; with
   no blockers, the **Ready to publish** badge appears.
6. Choose **Publish privately** (or **Publish publicly**) and confirm. With the two-person rule on,
   the button becomes **Request approval**, and the publish is queued once approved.
7. Follow the job on the [Exports](/app/exports) page. Before uploading, the container writes the
   list of files and the total size to the log, so you see in **Recent logs** what will leave
   before the job finishes.
8. When it completes, the **Open** link in the **Artifacts** table of the export details opens the
   repository.

The publication record (the repository address, the commit and the pull request address if any,
the visibility, the source and the sha256 of every uploaded file) is kept on the platform and
cannot be deleted: it is the only trace of weights that left. To remove the repository, delete it
on the Hub.

### Upload speed and network drops

A large publish (for example the GGUF series of a 9B model, about 70 GB) can take hours. Two
measures let it finish on a slow or unreliable line.

The number of connections is fixed. The upload client splits files into parts and sends them over
several connections. Left alone, it can open dozens; on a slow or shared line (Wi-Fi at a few MB/s,
for example) those connections time out and the upload nearly stops. So a publish opens at most
`HUB_UPLOAD_CONCURRENCY` connections at a time (default 4). If publishing is slow on a fast line
(gigabit, a data center), the platform operator can raise the value in `.env`; `0` removes the
limit and leaves the choice to the client. A new value applies to publishes started after the
services are restarted with `./run.sh`.

The upload is retried when the network drops. If uploading a file or the final commit fails with a
network error, the job tries again after 15, 30, 60, 120 and 240 seconds, and parts already sent
are not sent again. Each retry writes a line such as
`network error (...): ...; retrying in 30 s (2/5)` to the log. Client errors (4xx) such as a
missing permission, a quota or an invalid request are not retried.

> **Warning:** Check the base model's license before you publish derived weights. Some licenses
> (Gemma's or Llama's, for example) add terms that must travel with the model.

## Downloading and verifying

### Downloading files

- The **Files** tab (version page): the source checkpoint's files and the recorded outputs linked
  to the version; recorded outputs have a size and a **SHA256** column.
- [Exports](/app/exports): completed single-file outputs (GGUF, zip) have a **Download** button in
  the list. For folder outputs (adapter, merged model), the button opens the details, where the
  **Artifacts** table has the path, size, SHA256 and **Download**.

A download button creates a time-limited download link from the object store (one hour by
default, `PRESIGNED_URL_TTL_SECONDS` = 3600) and opens it in a new tab. On the version page, a
`curl` command is copied to the clipboard at the same time. Files larger than 2 GB show a warning.
Every link created is written to the audit log, and links are created only for the version's own
objects (checkpoint, export outputs, evaluation outputs).

Folder outputs show `_manifest.json` in the table: it lists the name, size and sha256 of every file
in the folder. Single files inside the folder can be downloaded through the same API endpoint (an
API token with the `read` scope is enough):

```bash
curl -sS -G "https://<your-akort>/api/v1/model-versions/<version-id>/download-url" \
  -H "Authorization: Bearer $AKORT_API_TOKEN" \
  --data-urlencode "bucket=exports" \
  --data-urlencode "path=exports/<version-id>/merged-safetensors/<job-id>/merged/config.json"
```

The response returns `url` (the time-limited link), `expires_in`, `size_bytes`, and ready-made
`curl`/`wget` commands. You build file paths by joining the folder with the names in
`_manifest.json`.

### Checking integrity

Compare the sha256 of every file you downloaded with the value the platform recorded:

```bash
shasum -a 256 model-Q4_K_M.gguf     # macOS
sha256sum model-Q4_K_M.gguf         # Linux
```

To check a folder or an unpacked zip in one go (`_manifest.json` and `MANIFEST.json` use the same
`files` structure):

```python
import hashlib
import json
import pathlib

root = pathlib.Path("merged")          # the folder you downloaded, or the unpacked zip
manifest = json.loads((root / "_manifest.json").read_text())  # in a zip: MANIFEST.json


def sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


for item in manifest["files"]:
    path = root / item["name"]
    if not path.exists():
        print(f"MISSING   {item['name']}")
    elif sha256(path) != item["sha256"]:
        print(f"MISMATCH  {item['name']}")
    else:
        print(f"OK        {item['name']}")
```

### Checking that it works

A hash shows that a file arrived intact; it does not show that the model works as expected. Before
delivery, try it briefly with standard tools:

- A merged model, or `model/` inside the zip: load it with transformers,
  `AutoModelForCausalLM.from_pretrained("<folder>")`, and generate a short answer.
- An adapter only: load the base model, then `peft.PeftModel.from_pretrained(base, "<adapter-folder>")`.
- GGUF: with llama.cpp, `llama-cli -m model-Q4_K_M.gguf -p "Hello"`.
- vLLM: `vllm serve <folder>`; the **vLLM-ready** target has already done this test for you.

To try the model inside the platform, open the version in an inference session; the session loads
the version's source checkpoint, not the exported file (see
[Inference sessions](/app/docs/cikarim)). To measure the quality of a quantized GGUF, try the same
prompts in a session and on the GGUF file, and compare.

## Checklist

- Was the version created from the right checkpoint? (An automatic version takes the best
  checkpoint; for another one, use **Create version**.)
- Did you review the evaluation and mark the version with **Mark as validated**?
- Does the project have a gold set, and was the version evaluated on it? Is the difference at noise
  level?
- Are any items missing in the **Dossier**? Are the model declarations filled in and the licenses
  recorded?
- If you promote with a justification, is it enough for someone reading it later?
- Did you choose the right export target? (If it is not LoRA plus a text-generating model, use the
  **Packaged archive (zip)**.)
- For GGUF, did you choose a level that fits your size and quality needs? (Usually `Q4_K_M`;
  `Q8_0` if quality comes first.)
- For Hub publishing, is the repository **Private**, and did you check the visibility of an
  existing repository?
- Did you verify the sha256 of the files you downloaded?
