# Benchmark of Akort against the plain libraries

Compares a fine-tune and serving done on the platform with an AI engineer doing the same
work directly with the libraries. Same data, same recipe, same machine; the time and memory
the platform adds are measured, and result quality is measured with a scorer independent of
the platform. Results and discussion: [`docs/benchmarks.md`](../docs/benchmarks.md).

The published results were measured on the 8 GB reference workstation (RTX 4060, 15 GB RAM)
described on [Test environments](../docs/test-environments.md). Absolute times and speeds
depend on the card; run the harness on your own machine to get numbers for it.

## Arms

| Arm | What | File |
|---|---|---|
| Platform (HF / Unsloth) | Akort training job, through the API | `platform_arm.py train` |
| Plain TRL | transformers + peft + trl `SFTTrainer` | `pure_trl_sft.py` (in the platform's preference image; TRL is there) |
| Plain Unsloth | `FastLanguageModel` + `SFTTrainer` | `pure_unsloth_sft.py` (in the Unsloth image) |
| Platform session | Inference session (vLLM + LoRA): the platform's capacity measurement and API proxy | `platform_arm.py serve` |
| Plain vLLM | `vllm serve`, with LoRA and merged | `run.sh serve-vllm` |
| TensorRT-LLM | `trtllm-serve` (PyTorch backend), merged | `run.sh serve-trtllm`, `trtllm_env.sh` |
| Plain transformers | `model.generate`, no server | `hf_generate.py` |

The plain arms run in the platform's own images: the library versions are the same, the
only difference is the platform layer. Hyperparameters come from the platform job's resolved
configuration (`recipe_flags` in `run.sh`).

## Measurement

- **Data** (`prepare_data.py`): `atasoglu/databricks-dolly-15k-tr` (CC BY-SA 3.0), 2,500 rows
  from the three categories that have context, seed 42. The split is made with the platform's
  own function and compared with the platform's `split_hash`.
- **Quality** (`score.py`): greedy generation with vLLM for every adapter on the same test set;
  ROUGE-L, word F1 and exact match with rules independent of the platform. Each arm's result
  is written right away.
- **Serving** (`loadgen.py`): the same protocol as the platform's capacity measurement
  (concurrency 1/4/8, ~460-token prompt, 128 output tokens with `ignore_eos`).
- **Summary** (`report.py`): collects all outputs in `summary.json`. The summaries of the
  published measurements are kept under `results/`.

## Running

```bash
export BENCH=/srv/bench          # where data and outputs go; large files live here
benchmarks/run.sh data
benchmarks/run.sh platform
benchmarks/run.sh pure
benchmarks/run.sh score
benchmarks/run.sh merge
benchmarks/run.sh serve-platform
benchmarks/run.sh serve-vllm
benchmarks/run.sh serve-hf
benchmarks/run.sh serve-trtllm   # ~25 GB temporary install; the container is deleted after the measurement
benchmarks/run.sh report
```

Notes:

- The platform takes the model version from the checkpoint with the best validation loss.
  The plain scripts save the last step, so for the published measurement (2026-10-13)
  versions were also created from the platform's last-step checkpoints
  (`POST /api/v1/model-versions` with `source_checkpoint_id`).
- With a desktop session open, the platform's automatic host RAM limit can drop below what
  training needs. For equal conditions the GPU worker can be started temporarily with
  `TRAINING_JOB_MEMORY_LIMIT_MB=6144` (as a shell variable, without changing `.env`); the
  plain arms get 6 GB too.
- The plain arms use their own HF cache volumes (`akort-bench-hf`); delete them when done.
- The same scripts run on a DGX Spark; the images are built for aarch64 with
  `make build-training-spark`. On a Spark, install TensorRT-LLM from NVIDIA's Spark image.
