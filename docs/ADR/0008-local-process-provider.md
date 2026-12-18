# ADR-0008: A `local-process` provider for Apple Silicon

[Türkçe](0008-local-process-provider.tr.md)

**Status:** Accepted · **Date:** 2026-09 · **Amended:** 2026-09-19

## Context

One of the project's [ground rules](../../CONTRIBUTING.md#ground-rules) is that training
never runs in the API process: it runs in a separate worker container. On Linux with an
NVIDIA GPU this works without trouble, because the NVIDIA Container Toolkit passes the GPU
into the container.

On Apple Silicon it is not possible. Docker Desktop on macOS runs containers in a Linux
VM, and the Metal (MPS) device cannot be passed into that VM. Inside the container
PyTorch silently falls back to the CPU: training "works" but is 10 to 50 times slower, and
the user cannot see why.

There were two options: no training on a Mac at all, or a relaxed container rule for this
platform only.

## Decision

A third `ComputeProvider`, `local-process`, runs training on the host as a separate child
process. The container rule is relaxed only for MPS and CPU; on NVIDIA, `local-docker`
stays mandatory.

Without container isolation the allowlist check is the only line of defence, so it
applies the same limits as the container runner:

- The script comes only from the template registry versioned in the repository. No
  string from the user is executed as a command.
- `entrypoint` must have the form `python -u /app/<script>.py`. Anything else, such as
  `bash`, `sh` or `node`, is rejected.
- The template key is checked against the `_TEMPLATE_DIRECTORIES` allowlist, and the
  resolved path cannot leave the `training/` tree.
- The process starts without a shell (`create_subprocess_exec`), with an explicit, limited
  set of environment variables, in its own process group. The host environment is not
  passed through as it is.
- Cancelling sends SIGTERM and then SIGKILL to the process group.

The provider stops with a clear error if it runs inside a container: the worker must run
on the host too (`make worker-host`). Stopping is better than silently falling back to
the CPU.

## Consequences

- Real MPS training works on Apple Silicon. `bitsandbytes` depends on CUDA, so there is
  no 4-bit or 8-bit QLoRA; the capacity calculator says so with the
  `bitsandbytes_unavailable` blocker and suggests `none-bf16`.
- `sample_gpu()` returns `None` when there is no measurement. It does not produce a fake
  VRAM value.
- The security surface is larger, because there is no container isolation. In return the
  allowlist tests (`tests/test_local_process.py`) cover path traversal, shell injection
  and attempts to use templates outside the registry.
- Linux machines with NVIDIA GPUs are not affected: there `local-docker` is the default
  and is mandatory.

## Amendment (2026-09-19): measurements and exports on the host

The first real training run through this provider showed three problems. Their fixes are
part of the decision.

### VRAM on unified memory is measured per process

On Apple Silicon the host agent reports the RAM used by the whole system as
`memory_used_mb`. Recorded as the run's peak VRAM, this made a run estimated at 2.6 GB
appear to use 35,865 MB. On unified-memory hosts the provider now measures the memory of
the training process tree; the same run reports 3,057 MB. If there is no process to
measure, it returns `None` and does not fall back to the system-wide value.

### GPU utilization that cannot be measured is unknown, not zero

macOS does not report how busy the GPU is without elevated privileges.
`GpuSample.utilization_percent` is `float | None`, and migration 0005 made the
`gpu_telemetry.utilization_percent` column nullable. The interface and the model card
then show `—` or "not recorded". A flat 0% line during real training would be a made-up
metric.

### Exports that can run on the host are allowed

`_TEMPLATE_DIRECTORIES` first held only training templates, so no export could run with
this provider. Three targets were added: `adapter-only`, `merged-safetensors` and
`huggingface-hub`. `vllm-ready` needs CUDA and is rejected with a clear error before it
starts, instead of half running. `gguf` and `ollama-modelfile` were left out at first
because llama.cpp was only in the image; they now run on the host once `.env` says where
llama.cpp is (`LLAMA_CPP_DIR`, `LLAMA_QUANTIZE`), and without those settings the export
is rejected when it is created.

For the same reason `training/export/export.py` no longer assumes it runs in a container.
The workspace comes from the `WORKSPACE` environment variable (`/workspace` is only the
default), and the root of the `export` package is put first on `sys.path`. On the host
the script's own directory is `sys.path[0]`, so the file `export.py` shadowed the
`export` package and the import failed with `'export' is not a package`.
