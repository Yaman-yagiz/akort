# Glossary

Short definitions of the terms used in Akort and in this guide, with a pointer to the chapter
that explains each one in context. The search box at the top of the guide searches every
chapter.

## A–C

**Accuracy**: the share of correct predictions. Misleading on imbalanced data; read it next to
macro F1 and PR-AUC. See [Evaluation](/app/docs/degerlendirme).

**Adapter**: the small trainable matrices LoRA adds next to frozen base weights. An adapter only
loads on the base model it was trained on. See [Models](/app/docs/modeller).

**API token**: a scoped, expiring credential (`akt_…`) for scripts and CI. Never an
administrator. See [Administration](/app/docs/yonetim).

**Approval**: a request that another person must approve when a project uses the two-person
rule.

**Audit log**: the record of sign-ins, denials, changes, downloads and approvals.

**Baseline**: what a result is compared against (majority class, random, previous version).
A number without a baseline cannot be judged.

**Batch size / gradient accumulation**: examples per step, and steps added up before one
update. Effective batch = batch size × accumulation.

**bf16 / fp16**: 16-bit number formats. bf16 has fp32's range and is the default on modern
NVIDIA GPUs.

**bitsandbytes**: the CUDA library behind 4-bit and 8-bit training (QLoRA). Not available on
Apple Silicon.

**Checkpoint**: saved weights and training state at a step. Kept by the retention policy; a
model version points at one.

**Chunk**: a piece of a document in a RAG corpus. See [RAG](/app/docs/rag).

**Compute provider**: where jobs run: `local-docker` (containers), `local-process` (host
processes on a Mac) or `mock` (demo).

**Confidence interval**: the range a metric would likely fall in on other samples of the same
size. Wilson for proportions, bootstrap for other metrics.

**Corpus**: the document collection a RAG index is built from.

**Cross-encoder / reranker**: a model that scores a question and a passage together; slower and
more accurate than embedding search, used to reorder the top results.

## D–G

**Dataset version**: an immutable, validated set of files with fixed splits.

**Datasheet**: the questions about a dataset's origin, consent, licence and limits.

**DEMO**: a run or version from the `mock` provider; no real training happened.

**Dossier (technical file)**: the 15-item record, following Annex XI of the EU AI Act, of how a
version was produced. Required before promotion and publishing.

**DPO / ORPO / KTO**: preference tuning methods. See [Training templates](/app/docs/sablonlar).

**Embedding**: a vector that represents the meaning of a text; similar texts have nearby
vectors.

**Epoch**: one pass over the training split.

**Evaluation suite**: the definition of a measurement: dataset version, task, split and
settings.

**Export**: a job that produces a usable artifact from a version (adapter, merged model, GGUF,
Ollama, zip).

**F1 score**: the harmonic mean of precision and recall. Macro F1 averages classes equally.

**Gated model**: a Hugging Face model that needs accepted terms and a token.

**GGUF**: llama.cpp's single-file model format, with quantization levels such as `Q4_K_M`.

**Gold set**: the project's reference evaluation suite, used by the promotion gate.

**Gradient checkpointing**: recomputing activations during the backward pass to save memory.

## H–M

**Hit rate@k**: whether at least one relevant chunk is in the top k.

**Host agent**: a small program that measures the real machine (RAM, accelerators, bandwidth)
outside Docker.

**Hybrid search**: combining semantic and keyword search with reciprocal rank fusion (RRF).

**Inference session**: a time-limited model server for chat, measurement and API calls. See
[Inference sessions](/app/docs/cikarim).

**Job**: one unit of work in a queue: training, evaluation, export, indexing, validation.

**JSONL**: JSON Lines; one JSON object per line.

**KV cache**: the attention keys and values kept for every token in the context during
inference. It grows with context length and concurrent requests.

**Leakage**: the same or nearly the same examples in training and evaluation splits; it makes
results look better than they are.

**Learning rate**: the size of each update step; the most important hyperparameter.

**LLM as a judge**: a model that scores another model's answers on a rubric. Its own validity
is checked before its scores are trusted.

**LoRA / QLoRA**: training small adapters instead of all weights; QLoRA does it on a 4-bit base.

**Memory share**: the fraction of GPU memory an inference session reserves.

**Merge**: adding the adapter into the base weights to get one standard model.

**Model card**: the generated description of a version, published as `README.md` on the Hub.

**Model version**: a numbered, reviewed result of a completed run.

**MRR / nDCG**: ranking metrics: how high the first relevant result is, and how good the whole
ordering is.

## O–R

**OOM**: out of memory. The run is retried once with a smaller configuration (auto-downscaled).

**Orphaned**: a run whose worker stopped sending heartbeats. It can be resumed from its last
checkpoint.

**Overfitting**: training loss falls while evaluation loss rises; the model memorises.

**Perplexity**: `exp(loss)` for language models; lower is better.

**Preflight**: the checks before a job is queued: memory, data, disk, quota.

**Promote**: making a version the model's current approved version, through the gates.

**Quantization**: storing weights in fewer bits (8, 4) to save memory, at some cost in quality.

**Query set**: questions with their relevant chunks; the gold standard for retrieval.

**RAG**: retrieval-augmented generation: fetch relevant passages, then answer from them.

**Recall@k**: the share of relevant chunks found in the top k.

**Registry**: the list of all model versions (**All versions** on the Models page).

**Reproduction bundle**: the data and split hashes, config, code revision and image of a run.

**Retention policy**: which checkpoints are kept (`keep_best_n`, `keep_last_n`).

## S–Z

**safetensors**: a weight file format that cannot run code when loaded, unlike pickle files.

**Seed**: the number that fixes random choices, so a run can be repeated.

**SFT**: supervised fine-tuning on instruction and answer pairs.

**Split**: train, validation and test parts of a dataset version.

**Stratify**: keeping class ratios equal in every split.

**Sweep**: running one template with several settings and ranking the trials. See
[Sweeps](/app/docs/taramalar).

**Template**: a versioned training recipe: settings schema, image and script.

**Temperature / top-p**: sampling settings; 0 temperature always picks the most likely token.

**Token**: the unit a model reads and writes; roughly a word piece.

**Tokenization preview**: how the chat template turns a sample into tokens and which parts are
trained on. Required before LLM training.

**TTFT**: time to first token.

**Two-person rule**: promotion and publishing need another person's approval.

**VRAM**: GPU memory. On unified-memory machines it is the shared system memory.

**WER / CER**: word and character error rates for speech recognition; lower is better.

**Worker**: the process that takes jobs from a queue and runs them.
