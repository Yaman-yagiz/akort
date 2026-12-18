# Reproduction bundle

[Türkçe](reproduction.tr.md)

Every `TrainingRun` records what you need to repeat it, packaged as a single artifact:
`TrainingRun.repro_json` in the database and `runs/{run_id}/repro/` in MinIO. The run
page offers it for download as the **Reproduction bundle**.

```
repro/repro.json       all information (structure below)
repro/config.json      full resolved configuration
repro/pip-freeze.txt   pip freeze output taken inside the container
```

## `repro.json` structure

```json
{
  "run_id": "...", "job_id": "...",
  "template": {"key": "llm-sft-lora", "version": "1"},
  "git": {"commit": "abc123", "dirty": false, "branch": "main"},
  "image_ref": "akort/training-llm-sft-lora:1",
  "config": { "...full resolved config..." },
  "seed": 42,
  "deterministic": false,
  "library_versions": {
    "python": "3.11.9", "torch": "2.5.1", "transformers": "4.47.1",
    "peft": "0.14.0", "bitsandbytes": "0.45.0", "cuda": "12.4",
    "gpu_name": "NVIDIA GeForce RTX 4060", "gpu_capability": "8.9"
  },
  "host": {"platform": "...", "cpu_count": 16, "ram_total_mb": 32768,
           "gpu_model": "NVIDIA GeForce RTX 4060", "gpu_vram_total_mb": 8188},
  "dataset": {"version_id": "...", "content_hash": "sha256",
              "split_hash": "sha256", "row_count": 200},
  "base_model": {"key": "qwen2.5-1.5b-instruct", "hf_id": "...", "license": "Apache-2.0"},
  "measurements": {"duration_seconds": 1840, "peak_vram_mb": 4120,
                   "avg_gpu_utilization": 91.4, "total_steps": 240,
                   "final_metrics": {"eval/loss": 0.59}},
  "mlflow_run_id": "...",
  "is_mock": false
}
```

The values above are an example; your bundle carries the versions, hardware and
measurements of your own run.

## Reproducing a run

1. `git checkout <commit>`. If the bundle says `dirty: true`, the working tree had
   uncommitted changes, and an exact reproduction cannot be guaranteed.
2. Prepare the same `image_ref` with `docker pull` or `make build-training`.
3. Select the same dataset version by `dataset.content_hash` and `split_hash`. If the
   hashes do not match, the data has changed.
4. Give `config.json` to a new job unchanged, including `seed`.
5. If the run used `deterministic: true`, `torch.use_deterministic_algorithms` was on.
   This makes bit-level reproduction more likely but slows training down.

## Comparison warnings

The experiment comparison (`GET /api/v1/runs/compare`, `services/comparison.py`)
compares the data hashes of the runs and returns two fields:

- `same_data`: all runs have the same `content_hash`. If `false`, the runs used
  different datasets and the comparison is misleading.
- `same_split`: the pair of `content_hash` and `split_hash` is the same too. If `false`,
  the metrics cannot be compared directly.

If a run has no recorded hash, both fields are `false`. The comparison screen shows the
`same_split` value as a badge.

## Limits

- GPU kernels do not add numbers in a fixed order, so even the same seed does not give a
  bit-identical result while `deterministic` is off. Expect reproducibility at the
  metric level, not at the bit level.
- `pip freeze` is taken inside the container, and versions can drift if the base image
  is updated. This is why `image_ref` tags are fixed (`:1`) and `latest` is never used.
