# ADR-0009: Separate quantization catalogues for training and export

[Türkçe](0009-separate-quantization-catalogues.tr.md)

**Status:** Accepted · **Date:** 2026-09

## Context

When the quantization options were extended, a single list was tempting: the user picks
`4bit-nf4`, `Q4_K_M` or `AWQ` from one drop-down. That list would be wrong, because these
formats answer different questions:

- Training quantization decides how the model's weights are loaded into memory.
  Backpropagation has to work through this format.
- Export quantization is the format of the artifact produced after training ends.

You cannot train with GGUF: llama.cpp is an inference engine and does not compute
gradients. A single list would offer options that do not work, such as training with
`Q4_K_M`.

## Decision

`app/services/quantization.py` keeps two separate catalogues:

- `TRAINING_QUANTIZATIONS` (10 entries): bitsandbytes NF4, FP4 and INT8, GPTQ, AWQ, HQQ,
  torchao-int8, and unquantized bf16, fp16 and fp32.
- `EXPORT_QUANTIZATIONS` (41 entries): 31 graded GGUF formats (F32 down to TQ2_0) plus
  GPTQ, AWQ, FP8, torchao and MLX.

Each training entry states which backends it runs on (`cuda`, `mps`, `rocm`, `cpu`) and
whether it needs a pre-quantized base model. The API serves the two catalogues from
separate endpoints: `/hardware/quantizations/training` and
`/hardware/quantizations/export`.

For backward compatibility, `quantization: "none"` is mapped to `none-bf16`
(`TRAINING_ALIASES`).

## Consequences

- The interface shows two separate selectors and explains the difference between them.
- The backend filters the list, so bitsandbytes formats are not offered on Apple Silicon.
  If one is selected anyway, the capacity calculation rejects it with the
  `bitsandbytes_unavailable` blocker.
- Tests pin the consistency of the catalogues: unique keys, no GGUF in the training list,
  a monotonic bit ladder (Q2 < Q3 < … < Q8) and a sensible bytes-per-parameter value for
  every entry.
