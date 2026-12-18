# Hardware, memory and capacity

In training, the bottleneck is usually accelerator memory, not speed. Weights, gradients,
optimizer state and activations must all fit at once; if one does not, the job does not run
slowly, it fails with out-of-memory (OOM). That is why Akort estimates memory before every
run and refuses a configuration that cannot fit.

There are two kinds of machine:

- **Discrete GPU** (RTX, A100, H100): the GPU has its own memory, separate from system RAM.
- **Unified memory** (Apple Silicon, DGX Spark): CPU and GPU share one pool, which the
  operating system and every other process also use.

## The Hardware & Capacity page

[Hardware & Capacity](/app/hardware) answers "which models can this machine train, and which
can it run?"

- **Hardware profile:** the machine's measured hardware, a preset (RTX cards, A100/H100, DGX
  Spark, Apple M-series, CPU only), or your own values.
- **Calculate:** for a chosen model and settings, whether training fits, the estimated memory
  split into weights, gradients, optimizer state, activations and overhead, and the same for
  inference (weights, KV cache, largest context, estimated speed). The **Recommended
  configuration** panel shows the best setting that really fits; **Use in a new run** opens
  the training form with it.
- **Model compatibility:** every catalog model against the chosen hardware.
- **Quantization:** the training and export quantization catalogs.
- **Measured hardware:** what was measured, and from where.

> **Warning:** On macOS and Windows, values read inside a container describe Docker's virtual
> machine, not your computer. Run the host agent (`make agent`, or `make agent-once` to measure
> once) for real values, including memory bandwidth, which the speed estimate needs.

## The Infrastructure page

[Infrastructure](/app/infrastructure) shows the **Compute provider**, **GPU concurrency**,
VRAM, utilisation, temperature and disk, a 60-minute VRAM chart, the worker nodes with their
last heartbeat, the queue, and runs whose worker disappeared (**Resume** from the last
checkpoint or **Close job**). Values that cannot be measured are shown as `—`, never as zero.

## Where GPU memory goes

| Part | Size | Notes |
|---|---|---|
| Weights | parameters × bytes per parameter | 2 bytes in bf16, about 0.55 in 4-bit |
| Gradients | trained parameters × 2 bytes | Only the adapter with LoRA |
| Optimizer state | trained parameters × 2–8 bytes | Adam keeps two values per parameter |
| Activations | grows with batch × sequence length | Gradient checkpointing cuts it sharply |
| KV cache (inference) | grows with context × concurrent requests | |
| Overhead | CUDA context, allocator | ~800 MB |

LoRA trains a fraction of a percent of the parameters, so gradients and optimizer state almost
vanish; QLoRA also stores the frozen base in 4 bits. Together they let a 7B model train on a
consumer GPU.

The estimator is analytic and deliberately simple. After every run the measured peak memory is
recorded, and later estimates for that base model are calibrated against it. Each estimate says
whether it is **analytic** or **calibrated by measurement**.

## Workers and concurrent jobs

| | Apple Silicon | NVIDIA discrete GPU | DGX Spark |
|---|---|---|---|
| Where training runs | A host process (Docker cannot reach Metal) | A container per job | A container per job (arm64) |
| Precision | fp32 LoRA, no 4-bit | bf16 LoRA, or 4-bit QLoRA if it does not fit | As NVIDIA, unified memory |
| GPU jobs at once | 1 | 1 | Up to 6, admitted by a memory ledger |

On a DGX Spark, the memory ledger admits a job only when its estimate fits in the remaining
budget; others wait as **Waiting for memory**. Inference sessions hold their reservation for as
long as they run. One job never spans several GPUs; on a multi-GPU machine each job is placed on
one card.

## Quantization

- **In training** (bitsandbytes, CUDA only): `4bit-nf4` or `8bit` loads the frozen base in fewer
  bits. Not available on Apple Silicon.
- **In export and inference:** GGUF levels for llama.cpp and Ollama, or FP8/NVFP4 checkpoints
  served by vLLM. You cannot train on a GGUF file.

## Apple Silicon

Training runs on the host with MPS. There is no QLoRA, weights load in fp32 (twice the bf16
size), 75% of unified memory is usable, GPU utilisation and power are not reported, and
inference uses transformers instead of vLLM. Start with models of 0.5–1.5B parameters.

## DGX Spark

The GB10 shares about 121 GiB between CPU and GPU. On unified memory, CUDA allocations do not
count against Docker's memory limit, so a job that overflows could freeze the whole machine.
Akort caps each training process's CUDA memory, turning an overflow into a normal OOM that the
automatic retry can handle. Training images for Spark are built on NVIDIA's arm64 images:
`./run.sh --spark` pulls the prebuilt ones, `make build-training-spark` builds them on the
machine.

## The model catalog

The catalog lists base models with their size, licence, supported tasks and, for gated models,
whether a token is needed. Administrators can **Add to catalog** from the Hugging Face Hub (the
metadata is read from the model's config) or add a **Local model** from a file. A gated model
(for example Llama or Gemma) needs a Hugging Face download token with access to it in
**Settings → Credentials**; the platform checks access before queuing a job.

## Common problems

| Symptom | What to try |
|---|---|
| Out of memory | 4-bit (CUDA), shorter `max_seq_length`, batch 1 with more accumulation, gradient checkpointing, a smaller model |
| Slow training | Check that the GPU is really used (utilisation on Infrastructure), that no inference session holds memory, and that a Mac is not swapping |
| Disk full | Above the threshold (85% by default) nothing is queued. Delete old checkpoints and exports or lower `keep_last_n` |
