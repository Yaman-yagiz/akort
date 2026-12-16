# Inference sessions

An inference session loads a model in an inference engine and keeps it running for a limited
time, so you can chat with it, measure it, call it from your own scripts and produce a report.
It is a development tool, not a production service: every session has a lifetime and stops on
its own.

- The engine's port is never exposed. Every request goes through the Akort API, which checks
  identity and project permission.
- A session belongs to a project. Opening and stopping one needs the Contributor role.

Sessions are on the [Inference](/app/inference) page, under **Models** in the sidebar.

## Engines

| Install | Engine | Notes |
|---|---|---|
| NVIDIA (Linux, DGX Spark) | vLLM | Memory share, concurrency, prefix caching and advanced settings apply |
| NVIDIA, optional | TensorRT-LLM | Only if its image was built; needs a full or merged model |
| Apple Silicon | transformers (MPS) | Requests are handled one at a time; most engine settings do not apply |
| Local GGUF model | llama.cpp `llama-server` | GGUF files only |
| Embedding or reranking model | sentence-transformers | Returns vectors or scores, not text |
| Demo (`mock`) | none | Sessions cannot be opened |

Each engine exposes an OpenAI-compatible subset: `/v1/chat/completions`, `/v1/completions`
and `/v1/models`, streaming or not.

## Lifecycle

| State | Meaning |
|---|---|
| **Queued** | The start job waits in the GPU queue |
| Starting | The engine is running; the model is downloading or loading |
| **Ready** | Chat, measurement and API calls work |
| **Stopping** / **Stopped** | You stopped it or its lifetime ran out |
| Failed | The engine did not start, did not become ready in time, or crashed |

The lifetime counts from the moment the session is ready, so download and load time do not use
it up. It cannot be extended; open a new session instead. The **Engine output** shows the
engine's log while it loads; the first load of a model can take minutes because kernels are
compiled and then cached.

## Opening a session

[Inference](/app/inference) → **New session**. Every setting is a typed value that maps to a
known engine flag; free-form flags or commands are never accepted.

- **Source:** a **Base model** from the catalog (text generation, embedding or reranking), or a
  **Model version** of this project. A LoRA version is served as base model plus adapter.
- **Weights** (LoRA versions with a merged export): Auto, **Merged** or **Base + LoRA**. A
  merged model served about 17% more tokens per second on vLLM in our benchmark, because the
  adapter is not applied per request.
- **Preset:** a tested set of values; you can still change any field.
- **Context length:** the longest prompt plus answer. Longer contexts need more memory for the
  KV cache.
- **Memory share** (vLLM): the share of GPU memory the session reserves and keeps while it
  runs, even when idle. Other jobs and sessions must fit in what is left.
- **Concurrent sequences:** how many requests are served together.
- **Lifetime (minutes):** when the session stops on its own.

> **Warning:** A ready session keeps its memory reserved. Stop sessions you no longer use, or a
> training run may wait in the queue for memory.

## The chat screen

The server keeps no conversation: the whole conversation is sent with every message and is
stored in this browser tab only. The **Generation settings** panel holds temperature, top-p,
maximum tokens, the system prompt and stop sequences.

Under the input, *context X / Y tokens* shows how much of the session's context the
conversation takes. The conversation is never summarised or shortened: when the next message
would not fit, the engine refuses it, your message goes back into the input box, and you can
**Clear** the conversation or lower the maximum tokens. For reasoning models the thinking part
is shown separately, and every answer shows time to first token, token count and speed.

**Chat with documents** adds retrieval from a RAG index to every message; see
[RAG and retrieval](/app/docs/rag).

## Instruction probe

The **Instruction probe** tab sends 12 fixed instructions at temperature 0 and checks each
answer with a plain rule:

- **Language:** "Answer only in English." in the system prompt or the message, or Italian or
  Turkish for a question in another language.
- **Format:** bullet points, a numbered list, JSON only, all capitals, a fixed prefix.
- **Length:** at most 10 words, or only yes or no.

Run it on the base model and on your fine-tuned version and compare them in the project's
table. Fine-tuning on narrow data often makes a model ignore such instructions; in one
measured case a legal Q&A fine-tune stopped following every language instruction. The rules
check form, not meaning.

## Capacity measurement

The **Capacity** tab measures throughput as concurrency rises (1, 4, 8… requests at once),
with a fixed prompt and answer length:

| Column | Meaning |
|---|---|
| First token p50 / p95 | Time to the first token |
| Latency p50 / p95 | Time for the whole request |
| Per stream | Decoding speed of one stream |
| Total | All tokens generated per second at that level |

Use it to answer "how many people can use this model at once on this machine?" with a
measurement rather than a guess. Do not chat with the session while it runs.

## API access

The **API access** tab gives everything an OpenAI-compatible client needs:

- `base_url`: `https://<your-akort>/api/v1/inference/sessions/<session-id>/v1`
- `model`: the session's API model name.
- Authentication: an Akort API token as `Authorization: Bearer akt_...`, created in
  **Settings → API tokens** with the `training:write` scope.

```bash
curl -s "$BASE_URL/chat/completions" \
  -H "Authorization: Bearer $AKORT_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"model": "my-model-v1", "messages": [{"role": "user", "content": "Hello"}]}'
```

The token works with its owner's permissions, never as an administrator.

## Evaluation, report and stopping

- An LLM evaluation suite can target a ready session, for example to compare two quantizations
  of the same model; see [Evaluation](/app/docs/degerlendirme).
- **Report (zip)** collects the session's settings, capacity results, evaluation results and
  a `vllm serve` command that starts the same model with the same settings on another NVIDIA
  machine. It contains no secrets.
- **Stop** ends the session and frees its memory. **Prepare again with the same settings**
  opens a new one.
