# Models, exports and publishing

When a training run completes, its weights become a **model version**. A version is reviewed,
promoted through gates, exported in the format you need and, if you choose, published to the
Hugging Face Hub.

## Models and versions

- A **model** is a named record in a project: base model, task and modality. It holds no
  weights; it groups versions.
- A **model version** (v1, v2…) points at one completed run and one of its checkpoints, and
  keeps a copy of the run's metrics.

Evaluation, inference sessions, exports and publishing all use the version's checkpoint. In
[Models](/app/models), **All versions** is the registry view.

## Version states

| State | Meaning |
|---|---|
| **Draft** | New; nobody has reviewed it |
| **Validated** | Someone reviewed the results and marked it as a candidate |
| **Promoted** | The model's current approved version; only one at a time |
| **Archived** | No longer used |

Draft → **Mark as validated** → **Promote**. Promoting a version archives the previously
promoted one. "Promoted" is not the same as published to the Hub.

## Promotion gates

**Promote** (Maintainer or Owner) checks two gates:

1. **Gold set gate:** is the candidate better than the promoted version on the project's gold
   set? The comparison uses the suite's primary metric and says when the gap is within the
   measurement noise. A candidate that was never evaluated on the gold set, or that is not
   clearly better, needs a written justification.
2. **Evidence gate:** is the version's **Technical file (Annex XI)**, on the **Dossier** tab,
   complete? Fifteen items follow the structure of Annex XI of the EU AI Act. Each is measured
   by the platform, declared by a person, or marked out of scope with a reason. Missing items
   (intended use, licences, a leakage scan, an evaluation with full evidence) are listed with a
   link to where you complete them.

A blocked gate can be passed with an **Override justification**. The justification is written
to the audit log as a separate action and to the dossier's promotion record.

> **Note:** The dossier shows evidence in the structure of Annex XI. It is not a legal
> conformity assessment.

### The two-person rule

An administrator can turn on the **Two-person rule** for a project. Then promotion and Hub
publishing become **Request approval**: someone other than the requester, with the approver
role, chooses **Approve and run** in [Approvals](/app/approvals). The gate is checked again
at that moment. You cannot approve your own request, and approval cannot be done with an API
token.

### Demo versions

Versions from demo (`mock`) runs carry a DEMO badge. They have no real weights, so they cannot
be promoted, exported, published or opened in an inference session.

## Model card

The **Model card** tab shows a Hugging Face-style card generated from the records: training
method and settings, evaluation results, training data, limits, what was **not** measured,
available exports and the licence. Only measured or recorded values are written; unknown fields
say so, and an unevaluated model gets no metrics section. **Edit card** lets you replace the
text; an edited card no longer updates itself.

## Exports

Akort does not serve models in production; you export them. **Start export** on a version
queues a job; jobs are listed in [Exports](/app/exports).

| Target | Produces | Needs |
|---|---|---|
| **Adapter only** | LoRA weights and `adapter_config.json` | A LoRA version |
| **Merged safetensors** | The adapter merged into the base: a standard full model | A LoRA text-generation version |
| **GGUF (llama.cpp)** | One `.gguf` per chosen quantization | As above, plus llama.cpp on the host |
| **vLLM-ready** | A merged model checked by loading it in vLLM | As above, plus CUDA |
| **Ollama Modelfile** | A GGUF file and a `Modelfile` | As for GGUF |
| **Packaged archive (zip)** | Weights, model card, metrics, config and a sha256 list | Any version |

Training state (`optimizer.pt` and similar) is never included. For classifiers, embedding,
vision and audio models, use the packaged archive or download files from the **Files** tab.

**Adapter or merged?** Keep the adapter when the target already has the base model or you keep
several adapters for one base. Merge when the tool does not know PEFT (llama.cpp, Ollama, a
plain transformers script) or you will convert to GGUF.

### GGUF quantization

| Level | Bits per weight | Quality | Size for 7B |
|---|---|---|---|
| `F16` | 16 | Lossless | ~14 GB |
| `Q8_0` | 8.5 | Nearly lossless | ~7.4 GB |
| `Q5_K_M` | 5.67 | High | ~5.0 GB |
| `Q4_K_M` (default) | 4.83 | High; the usual choice | ~4.2 GB |

Evaluate the quantized model before you ship it: an inference session on the GGUF file and the
same evaluation suite tell you what quantization cost.

### GGUF from a base model (no training)

To convert a language model from the catalog to a GGUF series without training, use
**Exports → GGUF from a base model**. Use it to publish an open model's own GGUF series or to
try a model with llama.cpp and Ollama. The job is saved in the project chosen in the top bar,
and the calibration and evaluation datasets come from that project.

1. The model is downloaded from Hugging Face (gated models use the download token) or read
   from a local folder; the weights land in the shared HF cache.
2. `convert_hf_to_gguf.py` makes a **BF16** reference GGUF (F16 can be chosen; most open
   models are published in BF16).
3. Optionally an **importance matrix (imatrix)** is computed with `llama-imatrix` on `Q8_0`
   from the chosen dataset's text field. It tells the low-bit types which weights matter most
   and improves them clearly. `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS` and `IQ2_S` cannot be made
   without it; the UI blocks them until imatrix is on.
4. Optionally **quality is measured**: the reference's token probabilities are saved on the
   evaluation text, then every type is compared on the same text with
   `llama-perplexity --kl-divergence`.
5. Each type is made, measured, uploaded and its local copy deleted. A 9B model's full series
   (~100 GB) does not pile up in the workspace; the object store needs the room.

Presets: **Recommended** is four types (`Q8_0`, `Q6_K`, `Q5_K_M`, `Q4_K_M`); **Full series**
follows the common community series, 19 types from BF16 to `IQ2_S`. The older `Q4_1`/`Q5_x`
and the experimental `IQ1` types are left out but can be picked by hand.

| Column | Meaning |
|---|---|
| KLD (mean) | How far the type's token probabilities are from the reference (Kullback-Leibler). Lower is better; more sensitive than perplexity. |
| KLD 99% | The divergence on the worst 1% of tokens: rare but large errors. |
| Same token | How often both models pick the same most likely token. |
| PPL, PPL / reference | Perplexity on the evaluation text and its ratio to the reference. |

> **Warning:** do not calibrate and evaluate on the same text: the imatrix is tuned to it and
> the measurement comes out optimistic. Choose another dataset or split; the UI warns when the
> same version and split are chosen.

Next to the GGUF files the job saves the base model's license and notice files (`LICENSE`,
`NOTICE`, `TRADEMARK.md` and extra terms when present), `<prefix>.imatrix.gguf` and
`<prefix>.quality.json`. The quality report records the row count and SHA-256 of the
calibration and evaluation text. An empty file name prefix uses the repository name. If you
redistribute a model, follow its license's naming rule: some licenses require the derived
model's name to start with your own name.

**On a Mac**, `llama-imatrix` and `llama-perplexity` are looked up next to `LLAMA_QUANTIZE`
(Homebrew installs all three into the same `bin`).

**Publishing to the Hub:** a finished series is uploaded with **Publish to Hugging Face** in the
job details. It needs the publish token and the `export:publish` permission, and asks for an
approval when the two-person rule is on.

- The model card (README.md) starts from the server's draft: YAML front matter
  (`base_model_relation: quantized`), the file table with the quality columns, the measurement
  and imatrix method, usage with llama.cpp and Ollama, and provenance.
- You complete the notices and naming rules the license requires; the draft's "Before
  publishing" note reminds you.
- A public repository can have an **access gate**, so people accept the terms before
  downloading.
- The repository gets the GGUF files, the license files, the imatrix, the quality report, the
  card and `SHA256SUMS`.
- The server downloads, uploads and deletes one file at a time, so a series of tens of GB does
  not need room for a second copy.

## Publishing to the Hugging Face Hub

Publishing is the only export that leaves your network, and it cannot be undone: deleting the
repository later does not recall copies that were downloaded or cached.

- It uses a separate **write** token (**Settings → Credentials**), never the download token.
  The token is stored encrypted and given only to the publishing job.
- It is blocked for demo versions, unknown base-model licences and an incomplete dossier
  (which cannot be overridden here).
- You choose what to upload: the LoRA adapter, a finished merged export or finished GGUF files.
  The model card goes with it as `README.md`, with the base model's licence; this cannot be
  turned off.
- **Private** is the default. **Public** asks for a second confirmation. Visibility only applies
  to a new repository: uploading to an existing public repository does not make it private.

Steps: complete the dossier, run the merged or GGUF export if you need it, then **Publish to
Hugging Face Hub** on the version (Maintainer or Owner), fill in the repository, and confirm.
The export log lists every file and the total size before the upload starts.

A large publish (for example a 9B GGUF series, about 70 GB) can take hours. Two things keep it
going on a slow or unreliable line:

- **A fixed number of connections.** The upload client splits files into parts and sends them
  over several connections. Left alone it can open dozens; on a slow or shared uplink (office
  Wi-Fi, a few MB/s) they time out and the upload nearly stops. A publish therefore opens
  `HUB_UPLOAD_CONCURRENCY` connections at once (default **4**). On a fast line (gigabit, data
  centre) the platform operator can raise it in `.env`; `0` lets the client decide. A new value
  applies to the next publishes after the services restart with `./run.sh`.
- **Retries after a network error.** If uploading a file or the final commit fails with a
  network error, the job tries again after 15, 30, 60, 120 and 240 seconds; parts already sent
  are not sent again. The log shows an `ag hatasi (...) ... yeniden denenecek` line. Client
  errors such as a missing permission, a quota or an invalid request (4xx) are not retried.

> **Warning:** Check the base model's licence before you publish derived weights. Some licences
> (for example Gemma's or Llama's) add terms that must travel with the model.

## Downloading and verifying

Download buttons create a short-lived link (one hour by default), and every link is written to
the audit log. The version's **Files** tab and the export details list each file with its size
and SHA-256; folder outputs also contain a `_manifest.json` (`MANIFEST.json` in a zip) with the
hash of every file.

Check the hash after download (`shasum -a 256 <file>` on macOS, `sha256sum <file>` on Linux),
then load the model once with the tool you will use (llama.cpp, Ollama, vLLM or transformers)
before you hand it over.
