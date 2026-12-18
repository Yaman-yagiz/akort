# ADR-0008: A `local-process` provider for Apple Silicon

**Status:** Accepted · **Date:** 2026-09

## Context

One of the fixed rules of the contract: *"Do not run training in the FastAPI process.
Training runs only in a separate worker container."* On the NVIDIA target machine
(NVIDIA GPU + Linux) this rule works without trouble: the NVIDIA Container Toolkit passes
the GPU into the container.

On Apple Silicon this is not possible. Docker Desktop on macOS runs a separate Linux VM,
and the Metal (MPS) device cannot be passed into that VM. Inside the container PyTorch
silently falls back to the CPU: training "works" but is 10-50 times slower, and the user
cannot see why.

There were two options: (a) not support training on a Mac at all, (b) relax the container
rule for this platform only.

## Decision

A third `ComputeProvider` named `local-process` was added. It runs training on the host
as a separate **child process**. The container rule is relaxed **only for MPS/CPU**; on
NVIDIA, `local-docker` stays mandatory.

Because container isolation is dropped, the allowlist check is the only line of defence,
and it applies **the same limits** as the container runner:

- The script to run comes only from the template registry versioned in the repo. No
  string from the user is executed as a command.
- `entrypoint` must have the form `python -u /app/<script>.py`; anything else, such as
  `bash`, `sh` or `node`, is rejected.
- The template key is validated against the `_TEMPLATE_DIRECTORIES` allowlist; the
  resolved path cannot leave the `training/` tree.
- The process is started **without** a shell (`create_subprocess_exec`), with an
  explicitly listed, limited set of environment variables, in its own process group. The
  host environment is not passed through as is.
- Cancellation sends SIGTERM → SIGKILL, in that order, to the process group.

The provider **fails with a clear error if it is run inside a container**: the worker
must also be on the host (`make worker-host`). Stopping was preferred over silently
falling back to the CPU.

## Consequences

- Real MPS training is possible on Apple Silicon. Because `bitsandbytes` depends on CUDA,
  there is no 4-bit/8-bit QLoRA; the capacity calculator says so clearly with the
  `bitsandbytes_unavailable` blocker and suggests `none-bf16`.
- `sample_gpu()` **returns `None`** when there is no measurement; it does not produce a
  fake VRAM value.
- The security surface grew: there is no container isolation. In return, the allowlist
  tests (`tests/test_local_process.py`) cover path traversal, shell injection and
  attempts to use templates outside the registry.
- Linux + NVIDIA machines are not affected; there `local-docker` is the default and is
  mandatory.

## Update (2026-09-19): three fixes from a real run

When the provider was first used for a real training run through the platform, three
things came to light.

**1. The "VRAM" measurement on unified memory was wrong.** On Apple Silicon the host
agent reports the RAM used by *the whole system* as `memory_used_mb`. When this value
was recorded as the run's peak VRAM, a run estimated at 2.6 GB appeared to use
**35,865 MB**. On unified-memory hosts the provider now measures the footprint of the
training process tree: the same run reports **3,057 MB**. If there is no process to
measure, it does not fall back to the system-wide value; it returns `None`.

**2. GPU utilization that could not be measured was written as zero.** macOS does not
report GPU busyness without privileges. `GpuSample.utilization_percent` is now
`float | None`; the `gpu_telemetry.utilization_percent` column was made nullable with
migration 0005. In this case the interface and the model card show `—` / "not
recorded". Seeing a flat 0% line on the chart during real training is a made-up metric,
which Section 0.2 forbids.

**3. Exports could never run with this provider.** `_TEMPLATE_DIRECTORIES` contained
only training templates. Three targets that can honestly run on the host were added:
`adapter-only`, `merged-safetensors`, `huggingface-hub`. `gguf`/`ollama-modelfile`
(llama.cpp is only in the image) and `vllm-ready` (needs CUDA) are **deliberately left
out** — they are rejected with a clear error before they run, instead of half running
and causing confusion.

Related to this, `training/export/export.py` was freed from two container assumptions:
the workspace is now read from the `WORKSPACE` environment variable (`/workspace` is
only the default), and the root of the `export` package is put at the front of
`sys.path` — on the host the script's own directory is `sys.path[0]`, so the
`export.py` file shadowed the `export` package and raised
`'export' is not a package`.
