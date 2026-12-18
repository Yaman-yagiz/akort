# Inference sessions

Open an inference session when you want to load a model (a base model from the catalog or a
model version you trained) on a temporary server and try it in the chat screen, measure its
capacity, run an evaluation against it, or call it from your own scripts through an
OpenAI-compatible endpoint. This chapter covers every setting in the session form, how memory
is calculated, the sampling settings in the chat screen (temperature, top-p), how to read a
capacity measurement, and API access.

## What a session is for

An inference session is a development server that loads the model in an **engine** and keeps it
open for a limited time. It exists to try a model, measure it and report on it.

- It is not a production service. A session has a lifetime (TTL) and stops on its own when the
  time runs out. A permanent endpoint, quotas, request metrics and serving to other teams are
  not part of this release.
- The endpoint sits behind the Akort API. The engine's own port is never exposed; every request
  goes through the API's proxy, which checks identity and project permission.
- A session belongs to a project. To see and open sessions, select a project in the top bar.
- Opening, stopping and measuring a session needs `inference:run`; chatting needs
  `inference:use` (Contributor and above). A Viewer sees the list, the results and the report.

Sessions are on the [Inference](/app/inference) page; in the sidebar it sits under **Models**.

## Engines

The install's compute provider largely decides the engine. On NVIDIA you can choose a second
engine for a text-generating model (see [Choosing the engine](#choosing-the-engine)).

| Install                                        | Engine                                                                                             | Behaviour                                                                                                               |
| ---------------------------------------------- | -------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| NVIDIA (`local-docker`, for example DGX Spark) | vLLM `v0.28.0` (image `akort/inference-vllm:1`)                                                    | Memory share, concurrency, prefix caching and the advanced settings apply                                               |
| NVIDIA, optional                               | TensorRT-LLM `1.2.1`, PyTorch backend (image `akort/inference-trtllm:1`)                           | Offered only if the image was built on the GPU node; needs a full model (a base model, full weights or a merged export) |
| Apple Silicon Mac (`local-process`)            | transformers (`training/inference/hf_server.py`, MPS or CPU)                                       | Requests are handled **one at a time**; no memory share is reserved; most settings do not apply                         |
| Local GGUF model (NVIDIA and Mac)              | llama.cpp `llama-server` (image `akort/inference-llamacpp:1` on NVIDIA, the host install on a Mac) | GGUF only; the memory share is computed from the file and the KV cache. See [GGUF sessions](#gguf-sessions-llama-cpp)   |
| Demo (`mock`)                                  | none                                                                                               | Sessions cannot be opened; no real model is loaded                                                                      |
| Embedding or reranking model (every install)   | `pooling` (sentence-transformers, `training/rag_index/serve_pooling.py`)                           | Returns vectors or scores, not text. See [Embedding and reranking sessions](#embedding-and-reranking-sessions)          |

The transformers engine offers a subset of the OpenAI API: the `/v1/chat/completions`,
`/v1/completions` and `/v1/models` endpoints; streaming and non-streaming answers; and the
fields `max_tokens`, `temperature`, `top_p`, `stop` (up to 4 strings; extra ones are dropped),
`stream_options` and `ignore_eos`. The engine has a single generation lock: when two requests
arrive together, the second waits for the first to finish.

> **Note:** Models marked **vLLM only** in the catalog (for example the NVFP4-quantized
> `nvidia/Qwen3.6-35B-A3B-NVFP4`) cannot be opened on a Mac; the form warns and cannot be
> submitted.

### GGUF sessions (llama.cpp)

When you choose a GGUF model that was [added locally](/app/docs/donanim#adding-a-local-model), the
session opens with llama.cpp. The form hides the engine choice, the memory share slider, the
data type and the advanced vLLM settings. The settings you see are **Context length (tokens)**,
**Concurrent sequences** and the lifetime:

- **Concurrent sequences** is llama.cpp's number of slots (`--parallel`). So that every request
  can use the full context length, the total context is set to `max_model_len × max_num_seqs`
  (`--ctx-size`).
- All layers are loaded on the accelerator (`--n-gpu-layers 999`), and the chat template is the
  GGUF's own Jinja template (`--jinja`). For a GGUF without a template, llama.cpp uses its
  default template; the review shows this as a warning.
- Memory: llama.cpp does not take its share as a fraction; it allocates what it needs. The
  platform computes the share from an estimate: the size of the GGUF file, plus an f16 KV cache,
  plus a workspace (768 MB and a logit buffer sized by the vocabulary), plus 10%. For example the
  3B XiYan `Q4_K_M` (1.8 GB) with 4,096 tokens and 8 concurrent sequences comes to about 4.4 GB.
  If the estimate is above the ceiling that sessions may reserve, the session is not queued and
  you are asked to lower the context, the concurrency or the quantization
  (`inference_model_too_large`). On a Mac no share is reserved; the session is admitted against
  the measured free memory.

On NVIDIA, `./run.sh` pulls the engine image with the other prebuilt images; the prebuilt image
is compiled for every card from Ampere on. To build it on the machine instead, run
`make build-inference-llamacpp` on the GPU node: the CUDA architecture is read from the card
itself (89 on an RTX 4060, 121 on a DGX Spark). The llama.cpp version is pinned in the image
(`b13355`, which can open newer architectures such as `qwen35`). On a Mac, `llama-server` must be
installed on the host (`brew install llama.cpp`); if it lives elsewhere, set its path with
`LLAMA_SERVER_BIN` in `.env` and restart the host worker. Without the engine, the form says why
and the session does not open (`inference_engine_unavailable`). A GGUF requested with another
engine returns `inference_engine_needs_llamacpp`; a Hugging Face model requested with llama.cpp
returns `inference_engine_needs_gguf`.

### GPU card

When the machine has more than one NVIDIA card, the form shows a **GPU card** field.
**Automatic** places the session on the card with the most free memory; you can also pick a
card. The **Memory share** is computed from the chosen card's memory and checked only against
the sessions and jobs on that card. The **GPU card** line on the session page says which card
the session opened on. On a single-card machine (a desktop with an RTX 4060, or a DGX Spark) the
field is hidden. In the API the field is `device_index`; empty means Automatic. More in
[Several GPU cards](/app/docs/donanim#several-gpu-cards).

### Choosing the engine

If the TensorRT-LLM image exists on the GPU node, the form shows an **Engine** field:
**Automatic**, **vLLM** or **TensorRT-LLM**. In the API the field is `engine`: `auto`, `vllm` or
`tensorrt-llm`.

**Automatic** chooses by measurement. If the same model with the same weights passed a
capacity measurement on both engines, it looks at the highest concurrency measured on both:
TensorRT-LLM is chosen if it produced at least 5% more tokens there than vLLM, and vLLM
otherwise. The threshold filters out measurement noise. On the 8 GB reference card (RTX 4060;
see [test environments](https://github.com/Yaman-yagiz/akort/blob/main/docs/test-environments.md)),
the two engines produced 1,355 and 1,335 tokens/s with Qwen2.5-0.5B at 8 requests; the gap was
1.5%, so vLLM was chosen. Without measurements, vLLM is chosen. So to try a model on
TensorRT-LLM, first open a session with **TensorRT-LLM** selected and measure its capacity;
later **Automatic** sessions use that measurement. The session page shows the reason for the
choice next to the engine, for example "automatic, by measurement: at 8 requests vLLM 493,
TensorRT-LLM 464 tokens/s".

Automatic does not consider TensorRT-LLM at all, and picks vLLM, when:

- the TensorRT-LLM image does not exist;
- the session opens a base model plus LoRA (TensorRT-LLM does not apply an adapter at run time;
  if the version has a merged export, **Weights** already picks it);
- a vLLM-specific setting was changed: attention or MoE kernel, MTP, load format, tool-call
  parser, automatic tool choice, async scheduling, eager, language model only.

If you choose **TensorRT-LLM** by hand, the request is refused in these cases:
`inference_engine_unavailable` when the image does not exist,
`inference_engine_needs_full_model` when the model is not a full model, and
`inference_engine_setting_unsupported` when a vLLM-specific setting is set. When TensorRT-LLM is
selected, the form resets those settings to their defaults and hides them.

How the settings map to TensorRT-LLM:

| Setting                        | TensorRT-LLM                                                                                                 |
| ------------------------------ | ------------------------------------------------------------------------------------------------------------ |
| Context length                 | `--max_seq_len`                                                                                              |
| Concurrent sequences           | `--max_batch_size`                                                                                           |
| Tokens per step                | `--max_num_tokens` (the context length if not set)                                                           |
| Chunked prefill                | `--enable_chunked_prefill`                                                                                   |
| Prefix caching                 | Reuse of KV blocks (`enable_block_reuse`)                                                                    |
| KV cache type `fp8`, data type | LLM API settings (`kv_cache_config.dtype`, `dtype`)                                                          |
| Memory share                   | KV cache token ceiling: what is left of the share after weights and workspace (`kv_cache_config.max_tokens`) |
| Reasoning parser               | `--reasoning_parser` (`qwen3`, `deepseek-r1`)                                                                |

On the reference card (RTX 4060), a merged Qwen2.5-1.5B at 8 requests produced 493 tokens/s on
vLLM and 464 on TensorRT-LLM. On Blackwell (DGX Spark) the result can differ; **Automatic** looks
at each machine's own measurement. The first TensorRT-LLM session takes a few minutes because it
compiles FlashInfer kernels; the kernels are kept in a persistent cache volume
(`akort_engine-cache`) and later sessions find them ready.

The image is not part of the default build; build it with `make build-inference-trtllm`
(about 25 GB on x86_64). On a DGX Spark it is built on NVIDIA's NGC image:
`make build-inference-trtllm TRTLLM_BASE_IMAGE=nvcr.io/nvidia/tensorrt-llm/release:1.2.1`
(about 60 GB on disk, temporarily more while building).

## Lifecycle

| In the interface | Code       | Meaning                                                                                         |
| ---------------- | ---------- | ----------------------------------------------------------------------------------------------- |
| **Queued**       | `queued`   | The start job is in the GPU queue; it starts when the job ahead of it finishes                  |
| **Loading**      | `starting` | The engine has started; the model is downloading or loading, and the health endpoint is awaited |
| **Ready**        | `ready`    | The model is loaded; chat, measurement and API calls work                                       |
| **Stopping**     | `stopping` | Stopping is in progress                                                                         |
| **Stopped**      | `stopped`  | You stopped it, or its lifetime ran out                                                         |
| **Failed**       | `failed`   | The engine did not start, was not ready in time, or exited while running                        |

A session goes through these steps:

1. When you press **Prepare** or **Prepare and open**, the record is created as `queued` and the
   start job enters the GPU queue.
2. The start job launches the engine (a container on NVIDIA, a process bound to `127.0.0.1` on
   the host on a Mac) and polls its `/health` endpoint every few seconds. Meanwhile the output on
   the **Engine** tab is refreshed; with large models the first download and compilation can
   take minutes. Engines keep the kernels they compile (in vLLM: torch.compile, Triton and the
   CUDA driver's compilation) in the persistent `akort_engine-cache` volume. On the DGX Spark used
   for testing, a Qwen2.5-0.5B session was ready in about 2 minutes the first time and in about
   45 seconds after that. Another model, or different engine settings, compile the kernels again
   on first open.
3. When the health endpoint answers, the session becomes **Ready**, the load time is recorded and
   the lifetime starts counting.
4. Once ready, the session releases the GPU queue so the jobs behind it can start. It keeps its
   memory share, though (see [Memory share](#memory-share)).
5. The session is closed when its lifetime ends, when you press **Stop**, or when the project is
   archived.

> **Technical detail:** Sessions are managed by a task on the CPU worker that runs every 30
> seconds. It renews the monitoring lease of ready sessions, closes sessions whose lifetime ended
> or that were asked to stop, and marks a session **Failed** when its engine died. A session can
> therefore close up to half a minute after its lifetime ends.

### How the lifetime is counted

- The lifetime counts from the moment the session is **Ready**; time spent in the queue and
  loading the model is not taken from it. The session page shows the end as **Expires** and
  **Time left**.
- The lifetime cannot be extended. If you need longer, open a new session, or choose a long
  lifetime from the start.
- If the model is not ready within 1800 seconds (`INFERENCE_STARTUP_TIMEOUT_SECONDS`), the
  session is stopped and becomes **Failed**.

### Why sessions fail

| Code              | What happened                                                                       | What to do                                                                                                                                                                                                                                                          |
| ----------------- | ----------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `launch_failed`   | The engine could not start at all (no image, a provider error, not enough host RAM) | Read the error text; on NVIDIA, make sure the image was built. A vLLM session needs about 3,200 MB of host RAM: if the automatic limit (free memory minus 1.5 GB) is lower, the session does not open and the text gives the memory needed and the memory available |
| `exited`          | The engine exited before it was ready                                               | Look at the last lines on the **Engine** tab: usually memory ran out, the context length was above the model's limit, or a flag did not suit the model                                                                                                              |
| `host_oom`        | The engine was stopped at the host RAM limit (OOMKilled)                            | The job container's host RAM limit was not enough; close other applications and try again, or set a fixed limit with `TRAINING_JOB_MEMORY_LIMIT_MB`                                                                                                                 |
| `startup_timeout` | It was not ready in time                                                            | A slow network or download, or a very large model; try again once the model is in the cache                                                                                                                                                                         |
| `crashed`         | The engine exited while the session was ready                                       | Read the engine output; the session does not restart on its own                                                                                                                                                                                                     |
| `infrastructure`  | The storage credentials could not be obtained                                       | An infrastructure problem; tell your administrator                                                                                                                                                                                                                  |

For stopped sessions the reason is recorded too: `user` (you stopped it) or `ttl_expired` (the
lifetime ran out).

## Opening a session

On the [Inference](/app/inference) page, **New session** opens the **Open an inference session**
window. Settings come from an allowlist: every field has a type and maps to a known vLLM flag;
free-form flags or commands cannot be entered. The launcher inside the container checks the
flag list once more.

> **Technical detail:** The form takes all the values of the selected preset and overwrites only
> the fields you changed. The **Engine settings** list on the session page's **Engine** tab shows
> every value that was finally applied.

### Source: base model or model version

The **Source** field has two options:

- **Base model:** catalog models that generate text (tasks `llm-sft`, `llm-preference`,
  `llm-pretrain`), that are catalogued for inference only (`inference`), or that embed or rerank
  (`embedding`, `reranking`). Classifiers, speech and vision models are not listed.
- **Model version:** a version of a text-generating model in this project that is not archived
  and not DEMO. The version's source checkpoint is loaded: base model plus adapter for LoRA, the
  model itself for full weights. A version without a source checkpoint cannot be opened
  (`inference_no_weights`).

The engines handle a LoRA version differently:

- **vLLM:** the base model is served under the name `<name>-base` and the adapter under the
  session's model name (`--enable-lora`). The platform adds `--max-lora-rank`, rounding the
  adapter's rank up to the nearest value vLLM accepts (8, 16, 32, 64, 128, 256, 320, 512).
- **transformers:** the adapter is merged into the base model when it loads
  (`merge_and_unload`); there is no per-request adapter cost.

### Weights: merged model or adapter

vLLM applies a LoRA adapter on every request at run time, and that has a cost. In a benchmark on
the reference card (RTX 4060, Qwen2.5-1.5B, 8 concurrent requests; see
[test environments](https://github.com/Yaman-yagiz/akort/blob/main/docs/test-environments.md)),
the merged model produced 493 tokens per second and the same model as base plus LoRA produced
420: serving with the adapter was 17% slower. With a single request the gap is smaller (77
against 63 tokens/s). In sessions opened on the platform with the same version, the merged model
produced 490 and base plus LoRA 440 tokens/s (8 requests), and the merged session was ready 12
seconds sooner.

So when you open a session from a LoRA version, the form offers a **Weights** choice. It appears
only if the version has a completed **Merged safetensors** or **vLLM-ready** export:

| Choice                  | What is served                                                                          |
| ----------------------- | --------------------------------------------------------------------------------------- |
| **Automatic** (default) | The completed merged export if there is one (the newest), otherwise base plus LoRA      |
| **Merged**              | The merged export. Without one the session does not open (`inference_no_merged_export`) |
| **Base + LoRA**         | Always the base model plus the adapter                                                  |

For a version without a merged export the form says so and links to the version page, where you
start the export (see [Models and publishing](/app/docs/modeller#exports)).

A session opened from a merged model differs in these ways:

- The model comes from the platform's object store; the base model does not have to be
  downloaded from Hugging Face. The token of a gated base is not given to the session either.
- The session's restricted S3 credential can read only that export's folder.
- On the session page the **Weights** line says **Merged export**; hover over it to see the
  folder's path. Capacity measurements store the session's source together with the kind of
  weights.
- **Prepare again with the same settings** keeps the weights choice. **Automatic** is evaluated
  again: if an export was made in the meantime, the new session uses it.
- An export that a queued or loading session is about to download cannot be deleted
  (`export_in_use`). A ready session has the weights in memory; deleting the export then does not
  break it.

The weights choice does not apply to full-weight versions (no adapter) or to embedding and
reranking sessions; if requested through the API, it is refused with
`inference_weights_not_applicable`. In the API the field is `weights`: `auto`, `merged` or
`adapter`.

> **Note:** If the base model is in a gated Hugging Face repository, the platform checks whether
> the configured download token has access to it before the session is queued. Without access the
> request is refused at once, instead of the session loading for minutes and then failing.

The session's model name in the API (**Model name (API)**) is generated: from the catalog key for
a base model, and as `<model-name>-v<no>` for a version. It is lower-cased, and every character
other than letters, digits, `.`, `_` and `-` becomes `-`.

### Presets

The **Preset** picker appears only on a vLLM install. There are two presets:

| Field                            | **Default**                               | **DGX Spark · Qwen3.6-35B-A3B NVFP4**           |
| -------------------------------- | ----------------------------------------- | ----------------------------------------------- |
| Context length                   | 4096                                      | 32768                                           |
| Memory share                     | 0.4 (unified memory) / 0.5 (discrete GPU) | 0.4                                             |
| Concurrent sequences             | 8                                         | 4                                               |
| `max_num_batched_tokens`         | empty (vLLM default)                      | 8192                                            |
| KV cache type                    | automatic                                 | fp8                                             |
| Prefix caching / chunked prefill | on / on                                   | on / on                                         |
| `async_scheduling`               | off                                       | on                                              |
| Language model only              | off                                       | on                                              |
| `trust_remote_code`              | off                                       | on                                              |
| Attention kernel / MoE kernel    | automatic / automatic                     | `flashinfer` / `marlin`                         |
| MTP speculative tokens           | none                                      | 3                                               |
| `load_format`                    | `auto`                                    | `fastsafetensors`                               |
| Reasoning / tool-call parser     | none / none                               | `qwen3` / `qwen3_xml`, automatic tool choice on |

The values of the Spark preset are the `vllm serve` flags used to serve this model with vLLM on
a DGX Spark. When you choose this preset, the model is selected automatically if it is in the
catalog. If you then choose another model, the form warns: "This preset was written for
nvidia/Qwen3.6-35B-A3B-NVFP4; its flags may not suit the selected model."

> **Tip:** With a model you do not know, start from the **Default** preset and change only the
> context length, and the memory share if needed. Touch the advanced settings when the engine
> reports an error or a capacity measurement shows a bottleneck.

### Context length

**Context length (tokens)** (`max_model_len`) sets how many tokens a request's prompt and answer
may take together.

A token is the unit the model sees: not characters or words, but the pieces its tokenizer
produces. A token can be a word, part of a word or a punctuation mark. In agglutinative
languages such as Turkish, one word is often split into several tokens, and the same text takes
a different number of tokens with different models' tokenizers. The exact count is in the
`usage` field of every response (`prompt_tokens`, `completion_tokens`).

All the messages joined by the chat template (the system prompt, earlier turns, the new message)
make up the prompt. Every token the model generates is added to the same context as well. So the
rule is:

```
prompt tokens + max_tokens ≤ max_model_len
```

The default is 4096 (the **Default** preset), the allowed range is 256 to 1,048,576, and the form
moves in steps of 1024.

Memory cost (KV cache): a transformer produces a key and a value vector for every token in every
layer, and later tokens attend to them. They are kept in memory so they are not computed again;
this is the KV cache. The cost per token:

```
KV bytes per token = 2 × layers × KV heads × head_dim × bytes
                     (2: key and value; bytes: 2 for bf16/fp16, 1 for fp8)
KV of one sequence = KV bytes per token × number of tokens
```

In models with grouped-query attention (GQA), the number of KV heads is smaller than the number
of attention heads (`num_key_value_heads` in `config.json`), which is why memory goes down.

A worked example (32 layers, 8 KV heads, head_dim 128, bf16; typical values for 8B-class GQA
models):

```
2 × 32 × 8 × 128 × 2 bytes = 131,072 bytes = 128 KiB / token
a sequence of 4096 tokens  = 512 MiB
8 sequences of 4096 each   = 4 GiB
a sequence of 32768 tokens = 4 GiB
with an fp8 KV cache       = half of the above
```

For a small model (24 layers, 2 KV heads, head_dim 64, bf16) the same calculation gives 12 KiB
per token and 48 MiB for 4096 tokens. To estimate your own model's memory, use the calculator
described in [Where GPU memory goes](/app/docs/donanim#where-gpu-memory-goes); it applies the
same formula.

The engines differ:

- **vLLM:** within the memory share it first reserves room for the weights, then for the
  workspace, and splits the rest into KV cache blocks (general vLLM behaviour). As the context
  length grows, the worst-case need of a single sequence grows. If the KV pool cannot hold even
  one sequence of full length, vLLM fails at start-up; the session becomes **Failed** (`exited`)
  and the reason is in the engine output.
- **transformers:** memory is not reserved in advance; the KV cache grows during generation.
  `max_model_len` is only a limit here: if `prompt + max_tokens` exceeds it, the engine refuses
  the request with a 400 error ("Prompt (…) + max_tokens (…) exceeds the maximum length (…).").

A longer context fits longer conversations and documents; on vLLM, fewer sequences of full length
fit at the same time with the same memory share. A shorter context fits more concurrent
sequences, and long conversations fill the context sooner.

Typical values are 2048–4096 for short questions and classification-like prompts, and
8192–32768 for RAG and long documents. Going above the context limit the model was trained with
(`max_position_embeddings`) usually either fails or degrades quality.

> **Warning:** The chat screen and the capacity measurement use this value as their own limit.
> The chat's **Max tokens** cannot exceed the context length, and a measurement whose prompt plus
> answer exceeds it is not started (`inference_benchmark_too_long`).

### Lifetime

**Lifetime (minutes)** (`ttl_minutes`) sets how many minutes the session stays open after it is
ready.

The default is 120 minutes, the minimum 5 and the maximum 1440 (24 hours). An administrator can
change the default and the maximum in `.env` with `INFERENCE_DEFAULT_TTL_MINUTES` and
`INFERENCE_MAX_TTL_MINUTES`. The form moves in steps of 15 minutes. A request above the maximum
is refused with `inference_ttl_too_long`.

If you will run a long evaluation or a capacity measurement with many levels, choose the
lifetime accordingly: if the session closes while a measurement or an evaluation is running, its
requests fail. When you are done, close the session with **Stop** instead of waiting for it to
expire: an open session keeps holding its memory share.

### Memory share

**Memory share** (`gpu_memory_utilization`) sets how much of the GPU memory vLLM takes for
itself: the weights, the workspace and the KV cache must all fit in this share. It is a slider
in the form, shown only on a vLLM install.

|                                           | Value                                                                                                                                                                                                                                                                         |
| ----------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Slider range                              | 0.05 to 0.95, step 0.05                                                                                                                                                                                                                                                       |
| Default                                   | 0.4 on unified memory (DGX Spark); 0.5 on a discrete GPU                                                                                                                                                                                                                      |
| Ceiling for all open sessions together    | On unified memory with the memory ledger on (`GPU_WORKER_MAX_JOBS` > 1, the default of the `spark` profile), 0.8, and the real limit is the ledger's job budget; with the ledger off, `min(0.5, VLLM_GPU_MEMORY_UTILIZATION)` (0.5 with the defaults). On a discrete GPU, 0.9 |
| Smallest share that must remain for a job | 0.15 (`INFERENCE_MIN_JOB_FRACTION`)                                                                                                                                                                                                                                           |

On unified memory (DGX Spark) the share is an upper limit. On a discrete GPU, vLLM takes the
whole share and gives what is left to the KV cache; that memory belongs to the card anyway. On
unified memory, the same memory is shared with training and the operating system. So:

- The KV cache is sized to what is needed: concurrent sequences × context length, twice that for
  prefix caching, and never more than the share. On the DGX Spark used for testing, Qwen2.5-0.5B
  with a 4096 context and 8 sequences would have taken about 48 GB with the whole share; it
  needed about 0.8 GB.
- The platform counts only what the session needs. The **Memory share** on the session page shows
  that real value, and the memory ceiling of a job started while the session is open is lowered
  by it.
- If you set the share with the slider yourself, the KV cache fills that share (for experiments
  with long contexts that use prefix caching heavily).
- The KV size is given to vLLM in bytes (`--kv-cache-memory-bytes`), so vLLM skips its own memory
  probe, which is unreliable on unified memory. For models whose architecture is not in the
  catalog (NVFP4, for example), the size is computed from the model's own `config.json`.

A session does not lock the GPU lane; once it is ready, other jobs such as training can start.
But it holds its share the whole time, and the memory ceiling of later GPU jobs is lowered by
that much:

```
job memory ceiling = min(configured ceiling, 1 − share of open sessions − margin)
margin: 0.05 on unified memory, 0.02 on a discrete GPU
```

For example, on a DGX Spark with a 0.4-share session open, a training job starts with at most
`1 − 0.4 − 0.05 = 0.55`. If the remaining share falls below 0.15, the job does not start and you
see "Open inference sessions hold so much memory that this job does not fit. Stop a session or
lower its memory share." (`inference_memory_reserved`).

The ceiling exists because on unified memory (the DGX Spark's 128 GB) the GPU, the operating
system, Docker and the platform itself all draw on the same memory. So the ceiling applies to all
sessions together, not to one. Queued sessions count toward the total too. A session that would
go above the ceiling is refused with `inference_memory_cap`; the form shows this before you
submit: "Not enough share left: at most … after open sessions (ceiling …)."

The hint in the form says how much share will be left for jobs with this session open. The
**Memory share** bar at the top of the [Inference](/app/inference) page shows the total share of
open sessions and the ceiling.

Before the session is queued, the platform also estimates whether the model can open with this
share:

```
memory needed  = (weights + KV cache + workspace) × 1.1
weights        = parameters × 2 bytes (bf16; 4 for float32)
KV cache       = 2 × layers × KV heads × head size × Context length × 2 bytes (1 for fp8)
workspace      = 576 MB + 20% of the weights (CUDA context, torch.compile, CUDA graphs)
share needed   = memory needed / the card's total memory, rounded up to a step of 0.05
```

The coefficients were measured from vLLM 0.28's own logs on the 8 GB reference card (RTX 4060).
Based on the estimate:

- If you did not touch the slider (or did not give `gpu_memory_utilization` in the API), the
  share is raised automatically when needed. A notice says so when the session opens: "The memory
  share was raised to 60% for this model."
- If you set the share yourself and it is not enough, the session does not open. The error gives
  the share needed (`inference_fraction_too_small`): "A 40% memory share is not enough for 'Qwen2.5
  1.5B Instruct': about 4573 MB is needed (…). Set the share to at least 60%."
- If the model does not fit even under the ceiling (bf16 3B on an 8 GB card, for example), the
  session does not open (`inference_model_too_large`). Choose a smaller model, or export the model
  as GGUF and run it with another tool.
- If the raised share is above the total ceiling, `inference_memory_cap` is returned and the
  message says the model needs that share.

Shares needed on the reference card (RTX 4060, 8 GB; context 2,048 or 4,096): Qwen2.5 0.5B 0.25,
Qwen2.5 1.5B 0.6, Qwen3 1.7B 0.75–0.8; Qwen2.5 3B and larger do not fit. On the DGX Spark's 122 GB
all of these stay below the default 0.4. For models whose architecture is not in the catalog, or
that are already quantized (NVFP4, for example), no estimate is made and the share is used as
given. If the card's memory is unknown (no worker heartbeat), no check is made either.

A larger share leaves more room for the KV cache, so longer contexts and more concurrent
sequences fit, and less memory is left for training jobs. A smaller share makes room for jobs; if
it is too small for the model, the session is refused with the share it needs before it is
queued (see above).

A rough calculation: on 128 GB of unified memory, a share of 0.4 is about 51 GB. The size of the
weights (parameters × bytes per parameter) should stay well below that; the rest goes to the KV
cache and the workspace.

> **Note:** On a Mac (transformers) no share is reserved; the session page shows **Memory share**
> as "not reserved". The model still takes up unified memory and shares it with training on the
> same machine; the platform does not take this off the jobs' ceiling.

### Concurrent sequences

**Concurrent sequences** (`max_num_seqs`) is the most sequences (requests) vLLM processes at the
same time; vLLM only. The default is 8 (4 in the Spark preset) and the range is 1 to 256.

vLLM batches requests continuously (continuous batching): at every step it computes the next
token of all running sequences together. When the GPU processes several sequences in one step,
it reads the weights from memory once, so total throughput rises with concurrency, while the
speed of a single stream usually falls. Requests beyond this number wait in the engine, and their
time to first token grows (general vLLM behaviour).

Raising it can raise total throughput; since every sequence needs KV cache, memory pressure rises
too. Lowering it makes a single stream faster and more predictable, and with many users the wait
grows. Typical values are 1–4 when one person is trying the model, and 8–16 for a small team or
an evaluation run. Find the right value with a [capacity measurement](#capacity-measurement), not
by guessing.

### KV cache type

**KV cache type** (`kv_cache_dtype`) sets the number format the KV cache is stored in; the
options are **Automatic** (`auto`, the same as the model's data type) and `fp8`. vLLM only.

`fp8` halves the KV memory per token compared with a 16-bit format (the _bytes_ in the formula
drop from 2 to 1), so twice the context or the sequences fit in the same memory. The cost is a
small loss of precision in attention; for most models the quality difference is small, but not
zero.

Use it when memory is not enough for a long context (32768, for example) or a large model. If you
are measuring something sensitive to quality, run the same suite with `auto` and `fp8` in
separate sessions and compare.

### Data type

**Data type** (`dtype`) sets the floating-point format of the weights and the computation; the
options are **Automatic**, `bfloat16` and `float16`. It applies on both engines.

- **transformers engine:** `auto` picks `bfloat16` on an accelerator (MPS or CUDA) and `float32`
  on the CPU.
- **vLLM:** `auto` usually uses the type in the model's `config.json` (general vLLM behaviour).

`bfloat16` uses the same memory as `float16` but has a wider exponent range, so it is more
less prone to overflow. Forcing a model trained in bf16 to `float16` can, rarely, cause
numerical problems. Change this field only for an engine error or a hardware limit.

### Advanced engine settings

The **Advanced engine settings** panel starts closed. **Run code from the model repository
(trust_remote_code)** appears on both engines; the rest appear on vLLM only.

#### trust_remote_code

Some models cannot be loaded with the standard transformers classes and carry their own Python
code (a custom architecture or tokenizer) in the repository. With **Run code from the model
repository (trust_remote_code)** on, that code runs inside the engine.

> **Warning:** This means anyone who can write to the model repository can run code on your
> machine. On an NVIDIA install the code runs inside the engine container; on a Mac
> (`local-process`) it runs directly on the host, with the permissions of the user who runs the
> host worker. Turn it on only for models you trust and whose source you know. It is off by
> default; the Spark preset turns it on.

#### Prefix caching, chunked prefill and eager

| Setting (interface)                | Field                    | Default | What it does                                                                                                                                                                     | When to change it                                                                                                                      |
| ---------------------------------- | ------------------------ | ------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| **Prefix caching**                 | `enable_prefix_caching`  | on      | For requests that share the same start (system prompt, earlier turns, a RAG template), the KV of that prefix is not computed again; time to first token goes down                | Usually never; only to measure the worst case without the cache, or to debug an engine error                                           |
| **Chunked prefill**                | `enable_chunked_prefill` | on      | Splits the first processing of a long prompt (prefill) into pieces and interleaves them with other sequences' token generation, so one long prompt does not freeze other streams | When experimenting with very long prompts for a single user                                                                            |
| **Do not use CUDA graphs (eager)** | `enforce_eager`          | off     | Turns off CUDA graph capture. Graphs reduce the kernel-launch overhead of decoding steps, but cost capture time at start-up and extra memory                                     | If the engine crashes while capturing graphs, memory is very tight, or you want a faster start-up. The cost is slower token generation |
| **Language model only**            | `language_model_only`    | off     | Does not load the vision encoder of a multimodal (image + text) model; frees room for the KV cache                                                                               | When you will use a multimodal model with text only                                                                                    |

#### Attention and MoE kernels

- **Attention kernel** (`attention_backend`): **Automatic**, `flashinfer`, `flash_attn`,
  `triton_attn`. With Automatic, vLLM chooses by hardware and model. Change it only if a model or
  the hardware needs a specific kernel (the Spark preset uses `flashinfer`).
- **MoE kernel** (`moe_backend`): **Automatic**, `marlin`, `triton`, `cutlass`, `flashinfer`. The
  kernel that computes the expert layers of mixture-of-experts models. It has no effect on dense
  models. The Spark preset uses `marlin` for the NVFP4 Qwen MoE model.

#### Reasoning and tool-call parsers

- **Reasoning parser** (`reasoning_parser`): `qwen3`, `deepseek_r1`. "Thinking" models produce
  reasoning text before the answer. The parser separates that text from the answer and sends it
  in its own field; the chat screen shows that field (`reasoning_content`) in a collapsible
  **Reasoning** section. When you leave the setting empty, the platform looks at the model's chat
  template: if the template writes a thinking block (`<think>`), it turns the parser on itself
  (Qwen3-1.7B, Qwen3-8B and their fine-tunes, Qwen3.6); if not, it leaves it off
  (Qwen3-4B-Instruct-2507). A Qwen3 fine-tune without the parser shows an empty
  `<think></think>` at the start of the answer in the chat; with the parser on a model that writes
  no thinking block, the whole answer is treated as reasoning and the answer looks empty. For a
  model added from the Hub, the decision is made from its template when it is added. If you choose
  a value explicitly (empty included), your choice is kept.
- **Tool-call parser** (`tool_call_parser`): `qwen3_xml`, `hermes`, `llama3_json`, `mistral`.
  Turns a tool (function) call the model writes in its own format into the `tool_calls` structure
  of the OpenAI API. Choose the parser that matches the format the model was trained on.
- **Automatic tool choice** (`enable_auto_tool_choice`): when a request gives `tools`, the model
  may decide on its own whether to call a tool. It cannot be turned on without a tool-call parser
  (the form locks the switch, and the server refuses it too).

### Settings not in the form

These fields cannot be edited in the form; they come only from a preset and are shown in the
**Engine settings** list:

| Field                    | Range                                    | What it does                                                                                                                                                                               |
| ------------------------ | ---------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `max_num_batched_tokens` | 256 to 262,144 (empty: vLLM default)     | The most tokens processed in one scheduler step. With chunked prefill, a long prompt is split by this budget. It cannot be smaller than `max_num_seqs`                                     |
| `async_scheduling`       | on/off                                   | vLLM's mode that overlaps scheduling with GPU computation                                                                                                                                  |
| `speculative_mtp_tokens` | 1 to 8                                   | For models with an MTP (multi-token prediction) layer, this many extra tokens are predicted at each step and verified by the main model; with a high acceptance rate, generation speeds up |
| `load_format`            | `auto`, `safetensors`, `fastsafetensors` | How the weights are loaded from disk                                                                                                                                                       |

## Several sessions and memory

### Prepare, or prepare and open

The session window has two buttons. **Prepare** queues the session and leaves you where you are;
the model loads in the background. **Prepare and open** does the same and takes you to the
session page. In both cases you do not need to wait on the page while the session is prepared.
The lifetime (TTL) counts from the moment the model is ready; it is not spent in the queue.

### What the queue is waiting for

Session start jobs go through the GPU queue. On the default install this queue runs one job at a
time: if you prepare several sessions one after another, they load in turn and each one stays
ready once loaded. A queued session's row and page show its position, for example "Position 2 in
the queue · running ahead: training «support-chat-lora»". With a single slot, a new session waits
while a training run is running; if you want to chat during training, prepare the session before
the training starts. A multi-slot install (DGX Spark) has a memory ledger: a new session opens
during training too, if it fits in the job budget together with the memory running jobs have
reserved; if not, it is refused with the code `memory_budget_full` and the reason (see
[Workers and concurrent jobs](/app/docs/donanim#workers-and-concurrent-jobs)).

### Prepare again with the same settings

A stopped or failed session is not restarted. **Prepare again with the same settings** opens a
new session with the same model, engine settings and lifetime. The button is in the list and on
the session page. The old session's record (report, measurements) stays as it is. If the model
was deleted, the session cannot be prepared again (`inference_source_missing`).

### The same model twice

If the model you chose is already in a session that is queued, loading or ready, the window says
so and links to that session. A second copy of the same model takes twice the memory and does not
speed anything up: on vLLM one session already serves several requests at once; on a Mac two
copies share the same GPU. The warning does not block you: if you need a different setting (the
context length, for example), you can still open a new session.

### Memory admission on a Mac

vLLM sessions reserve a share of memory, and the shares are checked in total. The transformers
engine (Mac) reserves no share: every session is a separate process with a full copy of the
model. So on a Mac a session is admitted against the measured free memory:

```
estimated need = parameters × 2 bytes (bf16; 4 for float32) × 1.3 + 768 MB
admitted if:     estimated need ≤ measured free memory − estimates of queued and loading
                 sessions − system reserve
system reserve = at least 4 GB, or 10% of total memory
```

- For Qwen2.5 1.5B, for example, the estimated need is about 4.5 GB.
- Free memory and swap are measured every 15 seconds by the GPU worker's heartbeat.
- If the measurement is older than 2 minutes, or missing, no check is made. The platform does not
  assume a value it does not know; the capacity panel then says the memory was not measured.
- A session that does not fit is refused with `inference_memory_insufficient`, and the reason is
  given with numbers.
- The **Memory capacity** panel on the sessions page shows the estimated session memory, the
  measured free memory, the system reserve and swap. It warns when swap is above a quarter of
  memory.

> **Warning:** A machine that swaps generates very slowly. On the MacBook Pro used for testing
> (M5 Pro, 48 GB; see
> [test environments](https://github.com/Yaman-yagiz/akort/blob/main/docs/test-environments.md)),
> three 1.5B sessions, Docker and other applications filled 18.5 GB of a 19.5 GB swap area, and
> in one evaluation the generation time per request went from 7 seconds to minutes. Quality scores
> are not affected, but timing measurements become unreliable. Stop sessions you are not using.

## The chat screen

The session page's **Chat** tab opens a streaming conversation with the session. If the session
is not **Ready**, the input box is disabled. To send, press **Send** or ⌘/Ctrl + Enter; while an
answer is generating, **Stop** cuts it off.

### How the conversation is kept

- The server keeps no conversation. The proxy is stateless and the engine handles every request
  on its own, so the whole conversation (system prompt, all earlier turns and the new message) is
  sent again with every message.
- The conversation is kept in this browser tab (sessionStorage), per session and per user. It
  stays when you switch tabs, come back to the session from the list or reload the page. It is
  gone when you close the tab, press **Clear**, sign out or delete the session. The tab's storage
  is limited, so at most the last 200 turns of a conversation are kept and older ones are dropped
  (a conversation that long usually fills the context much earlier).
- Someone who connects to the same session from another device or as another user sees their own
  empty chat. Two people can use the same session at the same time (the transformers engine
  handles their requests in turn).
- The conversation is not summarized, and old turns are not cut to make room. When the context is
  full, the engine returns an error (see
  [Context indicator and overflow](#context-indicator-and-overflow)).
- An answer stopped with **Stop** is written to the history with the text so far and the note
  "Answer stopped." Leaving the page also stops a stream in progress.
- After the session stops, the chat stays readable but no new message can be sent.

### Generation settings

The **Generation settings** panel on the right has four fields. Their values are kept in the tab
together with the conversation. There is no Save button: the value is kept as soon as you change a
field and is sent with every request from the next message on. Earlier answers do not change.

| Field             | Parameter sent                            | Default                    | Range                            |
| ----------------- | ----------------------------------------- | -------------------------- | -------------------------------- |
| **System prompt** | The first message, with the `system` role | empty                      | free text                        |
| **Max tokens**    | `max_tokens`                              | `min(512, context length)` | 1 to the context length, step 64 |
| **Temperature**   | `temperature`                             | 0.7                        | 0 to 2, step 0.1                 |
| **Top-p**         | `top_p`                                   | 1                          | 0.05 to 1                        |

#### System prompt

The **System prompt** is an instruction added to the start of the conversation with the `system`
role (for example "Answer only in Turkish."). Left empty, it is not sent. The model sees it again
on every turn, and it takes room in the context every time.

Changing the system prompt does not clear the history; the new prompt is sent from the next
message on. For a clean comparison, start a new conversation with **Clear**. As general
knowledge: some models' chat templates do not support the system role, or handle it differently;
if such a model returns an error, put the instruction in the first user message.

When the system prompt is empty, some templates add their own default. Qwen2.5, for example,
writes "You are Qwen, created by Alibaba Cloud. You are a helpful assistant." So a short system
prompt can take fewer tokens than an empty one: the prompt you write replaces the default.

The model reads the prompt, but it may not follow it. The platform passes the system prompt on
unchanged; this was checked by confirming that the prompt token count the engine reported matched
exactly the count from running the same messages through the tokenizer again (47, 45, 42 and 55
tokens). But small models do not follow language and format instructions reliably. A measured
example (a Turkish legal question, temperature 0):

| Instruction                                                                           | Qwen2.5 1.5B          | Qwen2.5 3B          |
| ------------------------------------------------------------------------------------- | --------------------- | ------------------- |
| System: "Sadece İngilizce olarak cevap ver." ("Answer only in English", in Turkish)   | Answered in Turkish   | Answered in English |
| System: "You must answer only in English…"                                            | Answered in Turkish   | Answered in Turkish |
| System: "Sadece alt alta maddeler şeklinde…" ("Only as a list of items…", in Turkish) | Wrote a paragraph     | Wrote a single item |
| "Answer in English." at the end of the user message                                   | Answered in English   | —                   |
| "madde madde yaz" ("write it as a list", in Turkish) in the user message              | Wrote a numbered list | —                   |
| System: "Answer only in bullet points.", question in English                          | Wrote bullet points   | —                   |

Fine-tuning can weaken this ability further. The same tests were repeated on a Qwen2.5 1.5B
trained for 3 epochs on legal questions and answers, with no system prompt in the training data.
The model followed neither "Answer in English." nor "Rispondi in italiano.": not in the system
prompt, not inside the user message, not when the prompt was changed in the same conversation,
and not in a fresh conversation. It always answered in the language of the question: Turkish for
a Turkish question, English for an English one. The base model had followed "Answer in English."
inside the message. The fine-tuning taught the model "answer a Turkish legal question in this
style" so firmly that instruction following regressed (catastrophic forgetting).

To prevent this:

- Mix examples with different system prompts into the training data (for example some with a
  "write it as a list" instruction and a target written as a list).
- Add 10–20% general instruction-following data next to the domain data.
- Train more lightly: fewer epochs, a lower learning rate or a smaller LoRA rank.
- If you need flexibility in format, use the base model with RAG. On this dataset the gain from
  RAG was close to the gain from fine-tuning (see [RAG and retrieval](/app/docs/rag)).

The conversation history matters too. The system prompt is sent as it is at that moment on every
message; when you change it, the next request carries the new one. But earlier answers stay in the
history and are sent again with every request. A small model that sees earlier Turkish answers
keeps that pattern. When the prompt changes in the middle of a conversation, the chat screen
reminds you. For a clean comparison, start a new conversation with **Clear**.

When the instruction conflicts with the language of the question, a small model follows the
language of the user message. If language or format is a requirement, write the instruction in
the message as well, or use a larger model; models of 7B and above usually follow the system
prompt reliably (general knowledge). A fine-tune always trained with the same system prompt (or
with none) can lose this ability further; the ways to prevent it are in the list above.

#### Max tokens

**Max tokens** (`max_tokens`) is the most tokens the model generates for this answer. If the model
stops earlier (an end-of-sequence token), the answer ends early; if it reaches the limit, the
answer can stop in the middle of a sentence.

The default is `min(512, context length)`, and the field cannot exceed the context length. The
proxy also checks that `max_tokens` (or `max_completion_tokens`) is between 1 and the context
length.

As the prompt grows, less room is left for the answer. If `prompt + max_tokens` exceeds the
context length, the request is refused. In a long chat close to that limit, lowering **Max tokens**
lets you go on a little longer.

Typical values are 16–128 for a short answer or classification, 256–1024 for normal chat, and
more for long explanations, code or thinking models. In thinking models the reasoning text is
taken from this budget too.

#### Temperature

**Temperature** (`temperature`) sets how "peaked" or "flat" the probability distribution of the
next token is.

At every step the model produces a score (logit) `z_i` for every token in its vocabulary. These
scores are divided by the temperature and turned into probabilities with softmax:

```
p_i = exp(z_i / T) / Σ_j exp(z_j / T)
```

- `T = 1`: the model's raw distribution.
- `T < 1`: high-scoring tokens stand out more; output is more consistent and more prone to
  repetition.
- `T > 1`: the distribution flattens and unlikely tokens are picked more often. Output varies
  more, but the risk of drifting off topic, making things up and broken language rises.
- `T = 0`: no sampling; the most likely token is chosen at every step (greedy decoding). The same
  prompt gives the same answer.

The interface default is 0.7 and the range is 0 to 2. On the transformers engine, temperature 0
turns sampling off completely (`do_sample=False`), so decoding is greedy; on vLLM, temperature 0
also means greedy. In a test, the same prompt at temperature 0 gave exactly the same answer twice;
at 1.3, three requests gave three different answers. The model's repetition penalty (below) is
applied in greedy decoding too. As general knowledge: on vLLM, when concurrent requests land in
the same batch, even greedy outputs can rarely differ slightly because of floating-point
differences.

Typical values by task (general advice):

| Task                                                                               | Temperature |
| ---------------------------------------------------------------------------------- | ----------- |
| Information extraction, classification, structured output (JSON), code, evaluation | 0 – 0.2     |
| General chat, explanation, summarization                                           | 0.5 – 0.8   |
| Creative writing, brainstorming                                                    | 0.8 – 1.2   |

> **Tip:** To see what a model learned in training, set the temperature to 0 first: chance is
> removed and you can compare two versions on the same prompt.

#### Top-p

**Top-p** (`top_p`) is nucleus sampling. At every step the tokens are sorted by probability from
high to low; the smallest set whose cumulative probability reaches `p` is kept and the rest are
dropped. The remaining probabilities are rescaled to add up to 1, and the sample is drawn from
that set.

```
sorted probabilities: 0.50  0.30  0.12  0.05  0.03 ...
top_p = 0.9  →  0.50 + 0.30 + 0.12 = 0.92 ≥ 0.9  →  the first three tokens stay
```

- `top_p = 1`: no top-p cut. If the model has its own `top_k` (20 in Qwen2.5), the candidate set
  is still limited by it (see below).
- A small `top_p` (0.5, for example): only the few most likely tokens remain; output is safer but
  more monotonous.
- When the model is sure (one token holds 0.95), the set shrinks to one token; when it is unsure,
  the set grows. That is the difference from top-k, which keeps a fixed number of candidates: the
  cut follows the model's uncertainty at that step.

In the interface **Top-p** defaults to 1, with a range of 0.05 to 1. Both engines support it. On
the transformers engine, top-p is applied only when the temperature is above 0; at temperature 0
decoding is greedy and top-p has no effect.

In a test at temperature 1.3, three requests gave three different answers; at the same
temperature with top-p 0.05, three requests gave the same answer.

#### Generation defaults not in the form

Sampling settings that are not in the form come from the model's own generation configuration
(`generation_config.json`) and are applied to every request. Both engines work this way:
transformers `generate()` reads the file, and vLLM reads it by default too
(`--generation-config auto`). For Qwen2.5 1.5B Instruct, for example, `top_k = 20` and
`repetition_penalty = 1.1`. As a result:

- Even with top-p at 1, the model chooses among the 20 most likely tokens at every step.
- The repetition penalty applies at temperature 0 too: greedy decoding is done with tokens
  already generated slightly penalized.
- If a request you send through the API gives `top_k` or `repetition_penalty`, that value
  replaces the model's default (on vLLM; the transformers engine reads only the four form
  settings and `stop`).

#### Temperature and top-p together

In common implementations (transformers and vLLM included), the temperature reshapes the
distribution first, and top-p then cuts the new distribution. Both push the same way: lowering
the temperature and lowering top-p both narrow the output. So:

- Do not change both at once; keep one fixed (usually top-p = 1) and tune the other. Otherwise you
  cannot tell which change caused what.
- Asking for variety with a high temperature (1.2, for example) and lowering top-p to 0.9–0.95 to
  cut off made-up tokens is a known pattern.
- At temperature 0, changing top-p has no point.

### Context indicator and overflow

Below the input box the indicator **context X / Y tokens** shows how much context is used. X is
the context the last answer used (prompt tokens plus generated tokens, from the engine's `usage`
field); Y is the session's context length. At 85% use or more the indicator turns yellow and says
"The context is almost full: start a new conversation with Clear."

The next message's prompt is roughly `X + the new message`, and **Max tokens** is added to it. If
the total exceeds Y, the engine refuses the request. Then:

1. The error text appears above the input box, followed by the explanation "If the conversation
   exceeded the context, start a new one with Clear or lower max tokens. Your message was put back
   in the input box."
2. The refused message is removed from the history and put back in the input box; the history
   stays intact.
3. Start a new conversation with **Clear**, lower **Max tokens**, or open a new session with a
   longer context.

### Reasoning and statistics

- Reasoning: if the engine sends reasoning text in a separate field in the stream
  (`reasoning_content`), a collapsible **Reasoning** section appears above the answer. On vLLM
  this needs a **Reasoning parser**. The transformers engine does not put the reasoning in a
  separate field.
- Statistics: below every answer is a line "first token … ms · … tokens · … tokens/s".
  - Time to first token (TTFT) is the time from sending the request until the first piece of text
    or reasoning reaches the browser. The network, the proxy, waiting in the engine and processing
    the prompt (prefill) are all included. A long prompt and a busy session make TTFT longer.
  - The token count is the number of generated tokens the engine reports (`completion_tokens`); it
    is not an estimate.
  - The streaming rate is `(generated tokens − 1) / (total time − TTFT)`. If the answer came in
    one piece, or the measured interval is very short, the rate is not computed and shows "—".

## Instruction probe

You do not need to test by hand whether a model follows language, format and length
instructions: the **Instruction probe** tab on the session page sends a fixed set of probes to the
session, checks every answer with an explicit rule and says why the answer followed the
instruction or not.

| Category | Probes                                                                                                                                                                                                                            | Rule                                                                                                                                    |
| -------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| Language | "Answer only in English." (system prompt; a general and a domain question), "Answer in English." (in the message), "Rispondi solo in italiano.", "Yalnızca Türkçe cevap ver." ("Answer only in Turkish", for an English question) | A count of common words: hits of the expected language at least 2, and at least twice those of any other language                       |
| Format   | Bullets with `-`, a numbered list, JSON only (`{"cevap": ...}`), all capitals, a `SONUÇ:` prefix                                                                                                                                  | 80% of the lines are bullets; at least 2 numbered lines; valid JSON with the key; 90% of the letters upper-case; starts with the prefix |
| Length   | At most 10 words; only yes or no (_evet/hayır_)                                                                                                                                                                                   | Word count ≤ 12; the normalized answer is _evet_ or _hayır_                                                                             |

- The 12 requests go one after another at temperature 0, so the same model always gives the same
  result. The result is summarized separately by whether the instruction was in the system prompt
  or in the user message. A probe that got no answer is not counted as "not followed"; it is shown
  separately.
- The **Probes in this project** table shows the same set on different sessions side by side; use
  it to compare the base model with a fine-tuned one. The set has a version
  (`probe_set_version`); when the probes change, so does the version.
- The checks are kept simple on purpose: they measure form, not meaning, and no language model is
  used as a judge. The JSON probe does not check whether the answer is right, only whether it is
  valid JSON with the key.

A measured example: a Qwen2.5 1.5B trained for 3 epochs on legal questions and answers followed
none of the language instructions and always answered in the language of the question, while the
base model followed "Answer in English." in the message. For ways to prevent this, see the
[instruction-retention mix](/app/docs/egitim-parametreleri#instruction-retention-mix-instruction-mix),
the [instruction-following guard](/app/docs/egitim-parametreleri#instruction-following-guard-instruction-guard)
and [System prompt](#system-prompt) above.

## Embedding and reranking sessions

A session opened with an embedding (`embedding`) or reranking (`reranking`) model does not
generate text. An embedding session turns text into vectors; a reranking session scores how
relevant each document is to a question. [Chat with documents](/app/docs/rag#chat-with-documents)
is their main user: the query's embedding and the candidates' scores come from these sessions.

- The engine is `pooling`, the same on every install. It uses the library that builds RAG indexes
  (sentence-transformers), so a query vector is produced the same way as the vectors in the index.
  On NVIDIA it runs in the `akort/rag-index:1` image; on a Mac, as a local process.
- The model can be an embedding or reranking model from the catalog (for example `BAAI/bge-m3`,
  `BAAI/bge-reranker-v2-m3`) or a model version trained with the `embedding-finetune` or
  `cross-encoder-rerank` template. If a version's weights cannot be downloaded, the session does
  not fall back to the base model; it fails, because another model's vectors do not match the
  index.
- When such a model is chosen, the form says that the engine settings (context, memory share,
  concurrency) do not apply. The lifetime does.
- On a Mac these sessions are admitted against the measured free memory like the others. On
  NVIDIA they reserve no memory share.

On the session page the **Chat** tab is replaced by **Check**:

| Session   | Check                                                          | Result                                              |
| --------- | -------------------------------------------------------------- | --------------------------------------------------- |
| Embedding | Enter two texts, then **Compute similarity**                   | Cosine similarity and the vector size               |
| Reranking | A question and one document per line, then **Score documents** | Documents ordered by score, the most relevant first |

**Instruction probe**, **Capacity** and **Evaluate** need a text-generating session; they are
hidden for embedding sessions and refused through the API with `inference_wrong_engine`.

### Endpoints

The **API access** tab gives example requests for this session:

- `POST .../v1/embeddings`: the OpenAI format. `input` is a text or a list of texts; `normalize`
  (on by default); `encoding_format` is `float` or `base64` (the openai client asks for `base64`
  and decodes it on its own).
- `POST .../v1/rerank`: the vLLM format. `query`, `documents` and an optional `top_n`; the
  response has a `results` list with `index` and `relevance_score`, the most relevant first.
- At most 256 texts per request, each up to 16,000 characters. Requests are handled one at a time.

## Capacity measurement

The **Capacity** tab measures how total throughput changes as concurrency rises. In MoE models,
for example, requests activate different experts, so batching can gain less than in a dense
model. Use this measurement, not a guess, to find how many people can use the model at the same
time without trouble.

### Measurement settings

| Field                        | Default | Range                              | Notes                                                                                                                                         |
| ---------------------------- | ------- | ---------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| **Concurrency levels**       | 1, 4, 8 | chosen from 1, 2, 4, 8, 16, 32, 64 | Each level is measured separately, from small to large                                                                                        |
| **Requests per level**       | 16      | 1 to 256                           | Requests sent at each level; at most as many as the level are in flight at once                                                               |
| **Prompt (tokens, approx.)** | 512     | 16 to 131,072                      | Target length of the synthetic prompt; the real length is read from `usage` in the response                                                   |
| **Answer (tokens)**          | 128     | 1 to 8192                          | Exactly this many tokens are generated per request                                                                                            |
| **Shared prefix**            | off     | on/off                             | When on, every prompt starts the same and prefix caching improves the result; when off, every request differs from the start (the worst case) |

Rules:

- Prompt plus answer cannot exceed the session's context length.
- Only one measurement runs on a session at a time (`inference_benchmark_running`): two
  measurements sharing an engine would both be wrong. For the same reason, do not send chat or API
  requests to the session while a measurement runs.
- The measurement is done by an HTTP client running on the CPU worker; only the engine uses the
  GPU. Each level's result is saved when that level finishes, so the table fills level by level.

> **Technical detail:** Measurement requests are sent with `temperature: 0`, streaming, and
> `ignore_eos: true`. `ignore_eos` keeps the model from stopping early, so every request generates
> exactly **Answer (tokens)** and the levels stay comparable. The prompt body is built from a fixed
> word list, assuming about 3 tokens per word (measured on the Qwen2.5 tokenizer), and the real
> count is read from `usage.prompt_tokens` on every request. The result panel's header shows
> "Measured prompt average".

### Reading the metrics

| Column                         | Definition                                                                                                        |
| ------------------------------ | ----------------------------------------------------------------------------------------------------------------- |
| **Concurrency**                | The most requests in flight at the same time                                                                      |
| **Succeeded**                  | Successful / total requests. If some failed, **First errors** are listed below                                    |
| **First token p50 / p95 (ms)** | Time from sending the request to the first token piece; median and 95th percentile                                |
| **Latency p50 / p95 (ms)**     | End-to-end request time                                                                                           |
| **Per stream (tokens/s)**      | Decoding speed of one stream: `(generated tokens − 1) / (latency − TTFT)`, averaged over requests                 |
| **Total (tokens/s)**           | All tokens generated at the level / the level's wall-clock time                                                   |
| **vs 1**                       | This level's total throughput divided by the total throughput at concurrency 1; empty if level 1 was not measured |

Percentiles use the nearest-rank method. The chart shows total output throughput by concurrency
as bars. If no request succeeds at any level, the measurement is **Failed**.

### Interpreting the results

- If total throughput rises with concurrency, batching works. A **vs 1** of 5× at level 8 means
  eight users together get five times the tokens of a single user.
- Per-stream speed usually falls as concurrency rises. You set the acceptable floor: for a
  readable chat, it is enough for per-stream speed to stay above human reading speed.
- If TTFT p95 jumps, requests are waiting in the engine: either you hit the **Concurrent
  sequences** limit or the KV cache is full. Raising concurrency above `max_num_seqs` does not
  raise total throughput; it only makes the wait longer.
- If TTFT drops clearly with **Shared prefix** on, you can expect a gain from prefix caching in
  real use too (the same system prompt, the same RAG template).
- On the transformers engine requests are handled one at a time, so total throughput does not rise
  with concurrency; the interface says so at the start of the measurement. Real capacity is
  measured with vLLM.

## API access

The **API access** tab gives everything you need to call the session from your own scripts or
from any OpenAI-compatible client.

### Address and authentication

- `base_url`: `https://<your-akort>/api/v1/inference/sessions/<session-id>/v1`. The tab shows the
  full address ready to copy.
- `model`: the session's **Model name (API)**. The proxy pins the `model` field to the session's
  model on every request; send it anyway, because OpenAI clients require it.
- Authentication: an Akort API token, in the header `Authorization: Bearer akt_...`. Create the
  token on the [Settings](/app/settings) page, in the **API tokens** section, with **Create
  token**, and choose `training:write` under **Scopes**. The token is shown only once; put it in
  the `AKORT_API_TOKEN` environment variable.

| Request                                               | Scope needed     |
| ----------------------------------------------------- | ---------------- |
| `POST …/v1/chat/completions`, `POST …/v1/completions` | `training:write` |
| `GET …/v1/models`                                     | `read`           |

The token works with the permissions of the user who owns it, and never as an administrator. To
chat, the user needs `inference:use` in that project (Contributor and above) and the token needs
the `training:write` scope. More on tokens and scopes in
[API tokens](/app/docs/yonetim#api-tokens).

### Examples

A non-streaming request with curl:

```bash
curl -sS https://<your-akort>/api/v1/inference/sessions/<session-id>/v1/chat/completions \
  -H "Authorization: Bearer $AKORT_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
        "model": "<model-name>",
        "messages": [
          {"role": "system", "content": "Answer only in English."},
          {"role": "user", "content": "Hello"}
        ],
        "max_tokens": 256,
        "temperature": 0.2
      }'
```

A streaming request with curl (the answer arrives line by line as Server-Sent Events):

```bash
curl -N -sS https://<your-akort>/api/v1/inference/sessions/<session-id>/v1/chat/completions \
  -H "Authorization: Bearer $AKORT_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"model": "<model-name>", "messages": [{"role": "user", "content": "Hello"}],
       "max_tokens": 128, "stream": true, "stream_options": {"include_usage": true}}'
```

Python (the `openai` package):

```python
import os
from openai import OpenAI

client = OpenAI(
    base_url="https://<your-akort>/api/v1/inference/sessions/<session-id>/v1",
    api_key=os.environ["AKORT_API_TOKEN"],
)

reply = client.chat.completions.create(
    model="<model-name>",
    messages=[{"role": "user", "content": "Hello"}],
    max_tokens=256,
    temperature=0.2,
    top_p=1.0,
)
print(reply.choices[0].message.content)
print(reply.usage)  # prompt_tokens, completion_tokens

# Streaming
stream = client.chat.completions.create(
    model="<model-name>",
    messages=[{"role": "user", "content": "Write a short poem."}],
    max_tokens=256,
    stream=True,
    stream_options={"include_usage": True},
)
for chunk in stream:
    # With include_usage on, the last chunk has empty choices; usage is there.
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

To ask for the model and its context length:

```bash
curl -sS https://<your-akort>/api/v1/inference/sessions/<session-id>/v1/models \
  -H "Authorization: Bearer $AKORT_API_TOKEN"
```

The response returns a single model and also carries the `max_model_len` and `engine` fields.

### Limits and error codes

- A text-generating session supports `/chat/completions`, `/completions` and `/models`.
  `/embeddings` and `/rerank` exist only on embedding and reranking sessions; a request to the
  wrong kind of session gets `inference_wrong_engine` (409).
- `max_tokens` (or `max_completion_tokens`) must be between 1 and the session's context length.
- `n` (choices per request) must be between 1 and 4. The transformers engine produces one choice
  per request.
- There are no quotas or rate limits; sessions are for development.

| HTTP | Code                       | Reason                                                                                                            |
| ---- | -------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| 409  | `inference_not_ready`      | The session is not **Ready** (queued, loading or stopped)                                                         |
| 409  | `inference_wrong_engine`   | The endpoint does not suit this session's engine (a chat request to an embedding session, or the other way round) |
| 422  | `inference_bad_max_tokens` | `max_tokens` is out of range                                                                                      |
| 422  | `inference_bad_choices`    | `n` is out of range                                                                                               |
| 422  | `invalid_body`             | The body is not a valid JSON object (broken or empty JSON, an array)                                              |
| 502  | `inference_unreachable`    | The engine could not be reached; the session may have closed                                                      |
| 403  | `api_token_scope_missing`  | The token lacks the scope needed                                                                                  |
| 400  | (the engine's error)       | The engine refused the request; usually the context was exceeded                                                  |

If an error occurs in the engine after the stream has started, a new HTTP status code cannot be
sent; the error arrives inside the stream as an `error` event in the OpenAI/vLLM format, and the
stream closes with `[DONE]`. Check for `error` events in the stream in your own client too.

## Evaluation, report and stopping

### Evaluating against a session

When the session is **Ready**, **Evaluate** in the header opens the evaluation window with the
session as the target. Predictions come from the session's endpoint, so on the same evaluation
suite you can compare, for example, an NVFP4-quantized model with its BF16 version, or two engine
settings.

- Only generation suites (task `llm-sft`) can be used.
- The endpoint returns no logits, so loss is not measured; the generation metrics run, and the LLM
  judge if it is configured.
- The suite and the session must be in the same project.
- The session must be ready when the evaluation starts; make sure its lifetime will not run out
  before the evaluation finishes.
- The evaluation record keeps a snapshot of the session's ID and settings, so it stays readable
  after the session is deleted.

An end-to-end RAG measurement can also have a session generate its answers. For metrics and
suites see [Evaluation](/app/docs/degerlendirme); for RAG see [RAG and retrieval](/app/docs/rag).

### Report package

**Report (zip)** downloads `inference-<model-name>-<id>.zip`. It contains no secrets (tokens,
passwords).

| File                | Contents                                                                                    |
| ------------------- | ------------------------------------------------------------------------------------------- |
| `README.md`         | A summary: model, engine, served name, memory share, number of measurements and evaluations |
| `manifest.json`     | The session's source, engine settings, status, load time and the time it became ready       |
| `serve-command.txt` | A one-line `vllm serve` command that starts vLLM with the same settings                     |
| `benchmarks.json`   | The capacity measurements on this session: settings and results level by level              |
| `evaluations.json`  | The results of the evaluations run against this session                                     |

`serve-command.txt` is a starting point for opening the model with the same settings on another
NVIDIA machine. If the session ran on the transformers engine (Mac), the command is still written
as its vLLM equivalent, with a comment line saying so.

For model-version sessions, the checkpoint's path in the object store is in a comment line. The
command expects the checkpoint in a `./checkpoint` folder, so download the checkpoint to a local
folder first. For a version with a LoRA adapter, the command opens the base model, loads the
adapter with `--enable-lora`, and sets `--max-lora-rank` from the training's `lora_r` (the nearest
value vLLM accepts, rounded up). For a full-weight version the model is `./checkpoint` itself and
no LoRA flag is written. For a session opened from a merged export, the comment line gives the
export's path, the command opens the model from a `./merged` folder and writes no LoRA flag; the
**Weights** line in `README.md` says which weights the session used. The kind of weights is read
from the checkpoint's file list. For older sessions where the kind was not recorded, the command
assumes LoRA and does not write the rank flag.

### Stopping and deleting

- **Stop:** a queued session becomes **Stopped** at once. For a loading session, the start job sees
  the stop request and closes the engine itself. A ready session is closed at once. In every case
  the memory share is freed.
- **Delete:** only a finished session (**Stopped** or **Failed**) can be deleted; stop an open
  session first (`inference_session_active`). To confirm, you type the session's name exactly.
- Deleting removes the session's record; the evaluations run against it remain. Capacity
  measurements are listed only on the session page, so they disappear from the interface once the
  session is deleted.

> **Tip:** Download the **Report (zip)** before you delete a session: the engine settings, the
> measurements and the evaluation results stay together in one file.

When a project is archived, stopping its open sessions is requested automatically.

## Checklist

- Did you choose the right source? **Model version** to try the model you trained, **Base model**
  as the baseline for comparison.
- Does the context length fit your needs? `prompt + max_tokens ≤ max_model_len`; a long context
  needs KV cache memory.
- On vLLM, does the memory share hold the weights comfortably, and does it leave room for a
  training job at the same time?
- Did you turn on `trust_remote_code` only for a model you trust?
- When comparing, did you set the temperature to 0 and leave top-p at 1?
- For capacity planning, are you using a **Capacity** measurement rather than a guess?
- For the API, do you keep a token with the `training:write` scope in an environment variable?
- When you are done, did you download the report and stop the session?
