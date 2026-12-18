# Akort compared with plain libraries

[Türkçe](benchmarks.tr.md)

**Date:** 2026-10-13 · **Machine:** the 8 GB reference workstation (Arch Linux, RTX 4060 8 GB, Ada, sm_89; 15 GB RAM; desktop session open), described on [Test environments](test-environments.md) · **Harness:** [`benchmarks/`](../benchmarks/README.md)

Question: compared with an AI engineer doing the same work directly with the libraries (TRL, Unsloth, vLLM, TensorRT-LLM, transformers), what does the platform gain and what does it cost? The same data, the same recipe and the same machine were used. Quality was measured with a scorer that is independent of the platform.

**On other hardware.** The absolute numbers on this page (seconds, tokens per second, megabytes) belong to one small consumer card and will be different on yours: a card with more memory bandwidth decodes faster, and a larger card fits longer sequences. What carries over is the comparison. Every arm ran on the same machine with the same libraries, so the gaps between them (the time the platform layer adds, the cost of serving a LoRA adapter instead of a merged model, the latency of the API proxy, the quality difference) show what Akort adds on top of the plain libraries, not what the card can do. The list of problems the benchmark found applies to every install. To get your own numbers, run the harness on your machine (see *Reproducing* below).

Training is done on PyTorch with Hugging Face transformers + PEFT, or optionally with Unsloth. vLLM and TensorRT-LLM are serving (inference) engines, not training engines; in the benchmark they were measured for serving the trained model.

## Summary

| Topic | Result |
|---|---|
| Quality | The models trained by the platform are the same as the plain TRL / Unsloth models: the ROUGE-L differences have 95% confidence intervals that include zero. Fine-tuning adds +0.08 ROUGE-L over the base ([+0.05, +0.11]) |
| Training speed | HF path: platform 649 s, plain TRL 691 s. Unsloth path: platform 546 s, plain Unsloth 524 s (4% slower) |
| Training memory | The benchmark found a gap, and it was fixed: the platform used ~1.1 GB more VRAM for the same training. With chunked loss the job's share went 5.45 → 4.41 GB (plain TRL 4.20 GB) |
| Platform overhead | 671 s from submission to finish; 649 s of pure training. The gap is ~21 s (3%): queue, container start, data preparation, logging, checkpoint upload, version creation |
| Serving | A platform session is as fast as plain vLLM (same engine, same settings). The API proxy adds ~20 ms to the first token. Serving with LoRA is 17% slower than a merged model at 8 concurrent requests |
| TensorRT-LLM | On this card, with these settings, 6% slower than vLLM (merged model, 8 requests: 464 vs. 493 tokens/s). Heavy to install: ~25 GB, plus a CUDA compiler for kernel compilation. Added after the benchmark as an optional session engine (see *Engine choice* below) |
| Plain transformers | Close to vLLM for a single request (65 tokens/s); with no concurrency, total throughput stays there; vLLM reaches 493 at 8 requests |

## Method

**Data.** `atasoglu/databricks-dolly-15k-tr` (CC BY-SA 3.0). 2,500 rows with seed 42, in `messages` format, from the categories that have a context and whose answer comes from the context (`closed_qa`, `information_extraction`, `summarization`). The split was made with the platform's own function (0.8/0.1/0.1, seed 42): train 2,032, validation 246, test 222. The `split_hash` computed by the platform is the same as the harness's: both sides saw the same rows.

**Recipe.** The resolved configuration of the platform job (the defaults) was given to the plain scripts one to one: Qwen2.5-1.5B-Instruct, bf16 LoRA (r 16, α 32, `attention+mlp`), lr 2e-4 cosine, warmup 0.03, 1 epoch, batch 1 × accumulation 8 (254 steps), 1,024 tokens, `paged_adamw_8bit`, evaluation every 50 steps, seed 42. Dropout is 0.05 on HF and 0 on Unsloth.

**Libraries.** The plain arms ran in the platform's own training images: transformers 5.17, peft 0.21.2, torch 2.6, trl 1.13 (TRL from the platform's preference image). The only difference is the platform layer. The model was downloaded into both sides' caches in advance, so download time does not enter the measurement. Both sides got a 6 GB host RAM limit (see *Host RAM* below).

**Quality.** `benchmarks/score.py`: each adapter does greedy generation (256 tokens) with vLLM 0.28 on the same test set; scores come from rules independent of the platform (word-level ROUGE-L F1, SQuAD-style word F1, exact match; Turkish I/İ case folding, punctuation separated). Differences come from a paired bootstrap with 4,000 samples. vLLM moves by ±0.005 ROUGE-L between two runs of the same model (batching is not deterministic); the differences between arms are about the same size as this noise.

**Serving.** The load uses the same protocol as the platform's capacity measurement (`benchmarks/loadgen.py`, the platform's prompt generator and summarizer): concurrency 1/4/8, 16 requests per level, ~460-token prompts, 128 output tokens with `ignore_eos`, token counts from `usage` in the response. The engines get the same memory share: vLLM `--gpu-memory-utilization 0.6 --max-model-len 4096 --max-num-seqs 8`, TensorRT-LLM `--kv_cache_free_gpu_memory_fraction 0.4 --max_batch_size 8`.

## Training

| Arm | Pure training (s) | Submission → finish (s) | Training loss | Validation loss | VRAM share (MB) | Host RAM peak (MB) |
|---|---|---|---|---|---|---|
| Platform, HF (before the fix) | 700.1 | 730.8 | 1.1910 | 1.1224 | ~6,075 | 2,327 |
| **Platform, HF** | **649.3** | **670.7** | 1.1908 | 1.1215 | **4,408** | 2,344 |
| Plain TRL | 690.8 | 722.2 (script) | 1.1911 | 1.1218 | 4,196 | 2,045 |
| Platform, Unsloth | 545.9 | 590.6 | 1.1909 | 1.1215 | 3,964 | 2,941 |
| Plain Unsloth | 524.4 | 568.1 (script) | 1.1990 | 1.1121 | 4,271 | — |

- The VRAM share is the value after subtracting the device usage before the job started (desktop ~870 MB). For the plain arms it was sampled once per second in a short run.
- The validation loss curves of the platform and plain TRL are almost the same: 1.163 / 1.162 at step 50, 1.128 / 1.128 at step 150, 1.122 / 1.122 at the end.
- Plain Unsloth did not drop the one example whose prompt fills 1,024 tokens; the data differs by 1,024 tokens (871,140 vs. 870,116).
- The platform's VRAM estimate is 5,117 MB on the HF path (16% above the measured share) and 5,190 MB on Unsloth.

**Host RAM.** The platform's automatic job limit is the free memory seen when the job starts, minus 1.5 GB. With the desktop open, this limit dropped to 2,321 MB in one run, and HF training was OOMKilled after 4.5 minutes (peak need ~2.35 GB). The measurement was repeated with an equal 6 GB limit for both sides. The preflight check now reports this situation before the job starts (see below).

## Quality (independent scorer, 222 test examples)

| Model | ROUGE-L | Word F1 | Exact match | Average output (words) |
|---|---|---|---|---|
| Base (untrained) | 0.241 | 0.282 | 0.005 | 59.9 |
| Platform, HF | 0.323 | 0.358 | 0.041 | 31.2 |
| Platform, Unsloth | 0.308 | 0.341 | 0.032 | 31.9 |
| Plain TRL | 0.318 | 0.350 | 0.036 | 32.3 |
| Plain Unsloth | 0.325 | 0.359 | 0.041 | 30.4 |

The references average 37.7 words.

| Difference (ROUGE-L) | Mean | 95% confidence interval |
|---|---|---|
| Platform HF − plain TRL | +0.005 | [−0.005, +0.016] |
| Platform Unsloth − plain Unsloth | −0.017 | [−0.040, +0.004] |
| Platform HF, chunked loss − old loss | +0.002 | [−0.013, +0.018] |
| Platform HF − base | +0.082 | [+0.054, +0.112] |

**Checkpoint selection.** By default the platform takes the model version from the checkpoint with the best validation loss: here step 200 (1.1211), only 0.0004 better than the last step (254, 1.1215). The step-200 models produced shorter answers (27-28 words), and their ROUGE-L came out at 0.315 / 0.317. The table above uses step 254 so that it matches the plain scripts. The difference is at noise level.

**The platform's own evaluation** on the same test set (the step-254 version, 1,024-token prompt, 256-token generation): exact match 0.0405 (the same as the independent scorer), validation loss 1.169, perplexity 3.22. Raw ROUGE-L came out at 0.270: the platform splits text only on whitespace and is sensitive to case and punctuation ("Ankara." does not match "ankara"). Normalized ROUGE-L and exact match are now also written separately to the evaluation results (see below).

## Serving

The measured speed is total output tokens/s; time to first token (TTFT) is p50, in ms.

| Engine | 1 request | 4 requests | 8 requests | TTFT 1 / 8 | Ready in |
|---|---|---|---|---|---|
| Platform session (vLLM + LoRA), the platform's internal measurement | 67 | 247 | 444 | 61 / 314 | 87 s |
| Platform session, through the API proxy | 67 | 244 | 426 | 83 / 354 | |
| Plain vLLM + LoRA (same settings) | 63 | 235 | 420 | 81 / 334 | 86 s |
| Plain vLLM, merged model | 77 | 274 | 493 | 52 / 255 | 68 s |
| TensorRT-LLM 1.2.1 (PyTorch backend), merged model | 72 | 258 | 464 | 54 / 352 | 38 s (after the kernels were compiled) |
| transformers `generate` (no server), merged model | 65 | — | — | 55 / — | |

- The platform session and plain vLLM are the same engine; the difference is measurement noise and Docker port forwarding.
- The API proxy (authentication, permissions, session record) adds ~20 ms to the first token and lowers throughput by ~4% at 8 requests.
- Applying LoRA at run time costs 17% at 8 requests. A platform session now serves the merged export of a LoRA version if one exists (see *Session from a merged model* below).
- The vLLM session uses ~2.96 GB of host RAM while loading and running.
- The ready-made TensorRT-LLM image (~21 GB compressed) did not fit on the reference workstation's disk, so NVIDIA's pip path was used. Obstacles overcome: `tensorrt_llm` replaced torch with its CUDA 12.8 build (the CUDA 13 build was reinstalled); FlashInfer kernels are compiled at run time, so nvcc and the CUDA development headers were needed; TRT-LLM's transformers 4.57 could not read the tokenizer saved by transformers 5.17 (it was given the one from the original repository). The compiled TensorRT engine (`trtllm-build`) was not tried; the default in 1.x is the PyTorch backend.

## Session from a merged model

After the benchmark, a platform session opens with a weights choice (`weights: auto | merged | adapter`; `auto` serves a completed `merged-safetensors` or `vllm-ready` export if one exists). The same version (platform HF, step 254) was opened twice on the same day with the same settings (memory share 0.6, `max_model_len` 4096, `max_num_seqs` 8) and measured with the platform's capacity measurement:

| Session | 1 request | 4 requests | 8 requests | TTFT p50, 1 / 8 requests | Ready in |
|---|---|---|---|---|---|
| Merged (`auto`, `vllm-ready` export) | 75.3 | 272.2 | 490.0 | 70 / 268 ms | 69 s |
| Base + LoRA (`adapter`) | 66.6 | 245.8 | 440.2 | 79 / 343 ms | 81 s |
| Difference | +13% | +11% | +11% | −11% / −22% | −12 s |

The merged session reaches plain vLLM's speed on the merged model (493 tokens/s). The `vllm-ready` export (merge and load verification with vLLM) took 90 seconds. This measurement also found a bug: `vllm-ready` could never complete on this card. The merged model stayed on the GPU in the same process (it could not be freed because the PyTorch cache and the cuBLAS workspace held the block), and the vLLM verification failed with CUDA OOM. After the fix, the reserved memory after the merge drops from 2,944 MB to 0 MB.

## Engine choice: vLLM and TensorRT-LLM in the platform

After the benchmark, TensorRT-LLM was added to the platform as a second session engine (`engine: auto | vllm | tensorrt-llm`). The same base model (Qwen2.5-0.5B-Instruct) was opened on both engines with the same settings (memory share 0.5, `max_model_len` 4096, `max_num_seqs` 8) and measured with the platform's capacity measurement:

| Session | 1 request | 4 requests | 8 requests | TTFT p50, 1 / 8 requests | Ready in |
|---|---|---|---|---|---|
| TensorRT-LLM 1.2.1, first start | 202.7 | 756.4 | 1,355.0 | 22 / 105 ms | 72 s (Hub download and kernel compilation) |
| TensorRT-LLM, second start (kernel cache) | 202.3 | 757.0 | 1,357.3 | 22 / 103 ms | 33 s |
| vLLM 0.28 | 194.9 | 758.2 | 1,334.5 | 36 / 118 ms | 69 s |
| `auto` (chose vLLM) | 193.3 | 751.7 | 1,339.1 | 39 / 112 ms | 69 s |

TensorRT-LLM is clearly ahead on the first token (22 vs. 36 ms at 1 request); the total throughput difference is 1.5% and at noise level. `auto` chooses TensorRT-LLM only if it is at least 5% faster; in this measurement it stayed on vLLM. With the 1.5B merged model, TensorRT-LLM could not start on this machine: it first loads the weights into CPU memory (~2.7 GB + weights), and with the desktop open the automatic host RAM limit is not enough; the platform rejects the session with a reason before opening it.

## RAG reranking: CPU and GPU

TQuAD corpus, fine-tuned e5-small index (MRR@10 0.728 without reranking), vector search, the top 30 candidates are reranked, the top 10 are scored (19,470 query-chunk pairs).

| Reranker | Device | MRR@10 | Recall@10 | nDCG@10 | Time |
|---|---|---|---|---|---|
| BERTurk fine-tuned on the platform | CPU | 0.789 | | | 2 h 11 min |
| mmarco-mMiniLM | CPU | 0.826 | | | |
| `BAAI/bge-reranker-v2-m3` | CPU | | | | Stopped at the 6-hour limit |
| `BAAI/bge-reranker-v2-m3` | GPU | **0.856** | 0.951 | 0.879 | **19 min** |

With `RAG_DEVICE=auto`, RAG jobs run on the GPU if the GPU lane is free, and the record carries the device (`device`). The lowest free memory on the machine during the run was 3.97 GB.

## Problems the benchmark found, and their fixes

| Problem | Effect | Fix |
|---|---|---|
| The platform ran `lm_head` over the whole sequence and kept the logits in fp32; TRL 1.13 by default computes only the labelled tokens, in chunks | +1.1 GB VRAM for the same training; 2,048 tokens × 2 did not fit on this card | `training/common/chunked_loss.py`: chunked loss for SFT and continued pretraining. Share 5,452 → 4,340 MB, steps 7% faster, the same loss and gradients (numerical test in the training image). 2,048 × 2 now runs in 4,848 MB |
| The VRAM estimate assumed full logits | It said 13,458 MB for 2,048 × 2 | With chunked loss the logits are only one chunk: 5,779 MB. Calibration is kept separately per loss method |
| A run's peak VRAM was the device total (including the desktop and an open session) | The estimate calibration was inflated by ~870 MB | The device usage before the job started is subtracted |
| On the desktop, the automatic host RAM limit dropped below what HF training needs | The job was OOMKilled after 4.5 minutes; the preflight check said nothing | The preflight check also estimates host RAM for HF language model training (2,400 MB, calibrated by measurement) and gives a `host_ram_tight` warning |
| The SFT script used two dataloader workers | The data is in memory and tokenized; the workers held ~200 MB of RAM without adding speed | `dataloader_num_workers=0` (host RAM 2,117 → 1,914 MB over 40 steps, same time) |
| A vLLM session opened with the automatic limit was OOMKilled while loading (2,242 MB limit, the engine needs 2,958 MB) | The record only said "closed before the engine was ready" | If the limit will not be enough, the session does not open and closes with a reason; if the engine is still killed, the record says OOMKilled |
| In LLM evaluation, ROUGE-L and exact match were sensitive to case and punctuation | The platform's ROUGE-L was 0.270; ~0.32 with standard normalization | Normalized ROUGE-L and exact match are reported separately (the same rule as the RAG answer metrics); the raw scores did not change |

## What the platform adds to the plain libraries

On the plain path, each of these is written by hand or not done at all:

- **Memory preflight:** VRAM and host RAM estimates; with `auto`, bf16 LoRA if it fits, QLoRA if it does not. Automatic retry, scaled down, on GPU OOM.
- **Traceability:** content and split digests of the dataset (`content_hash`, `split_hash`), a leakage warning, a tokenization preview; an evidence package for every run, library versions, the image's commit; MLflow; the audit log.
- **Checkpoints:** uploaded, old ones cleaned up locally, a retention policy applied; on cancellation, timeout, a full disk or a lost worker, training resumes from the last checkpoint.
- **Evaluation:** baseline, confidence intervals, measurement at the precision that is served, a gold set and a promote gate (it does not compare runs measured at different precisions).
- **Serving and export:** time-limited inference sessions, an OpenAI-compatible proxy, capacity measurement; merged, GGUF and vLLM-ready exports.
- **Organization layer:** multiple users, roles and project permissions, two-person approval, time-limited per-job S3 credentials, network isolation, hardened job containers.

The cost of this in this measurement is ~21 seconds (3%) per training run and the API proxy's ~20 ms of first-token latency.

## Limits

- One machine (the 8 GB reference card, desktop open), one model (1.5B), one dataset, one seed. Small differences between arms (±5% time, ±0.015 ROUGE-L) cannot be told apart from noise in this setup.
- TensorRT-LLM was measured only with the PyTorch backend; the compiled engine and FP8/NVFP4 quantization were not tried. The result may differ on Blackwell (DGX Spark); see *Not done yet* in [hardware/dgx-spark.md](hardware/dgx-spark.md#11-not-done-yet).
- The plain Unsloth script used Unsloth's own data preparation (one more example); not the same rows as the platform.
- This benchmark has not run on the DGX Spark yet. The scripts work the same on aarch64; all dependency stacks resolve with aarch64 wheels (`scripts/check_arm64_wheels.sh`).

## Reproducing

```bash
export BENCH=/srv/bench
benchmarks/run.sh data        # data + platform project and dataset
benchmarks/run.sh platform    # platform HF and Unsloth training runs, adapters
benchmarks/run.sh pure        # plain TRL and plain Unsloth
benchmarks/run.sh score       # independent scorer
benchmarks/run.sh merge && benchmarks/run.sh serve-platform && benchmarks/run.sh serve-vllm
benchmarks/run.sh serve-hf && benchmarks/run.sh serve-trtllm
benchmarks/run.sh report      # $BENCH/summary.json
```

The `report.py` summary of this measurement is in [`benchmarks/results/2026-10-13-rtx4060.json`](../benchmarks/results/2026-10-13-rtx4060.json) (all of the training, quality and serving results). The intermediate files, the merged model and the adapters are not published; only this summary is.
