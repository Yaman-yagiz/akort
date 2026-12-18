# ADR-0009: Separate quantization catalogues for training and export

**Status:** Accepted · **Date:** 2026-09

## Context

When the quantization options were extended, it was tempting to keep a single list: the
user picks `4bit-nf4`, `Q4_K_M`, `AWQ`... from one drop-down. That list would be wrong.

These formats do not answer the same question:

- **Training quantization** decides *how* the model's weights are loaded into memory.
  Backpropagation has to work through this format.
- **Export quantization** is the format of the artifact produced *after* training ends.

You cannot train with GGUF — llama.cpp is an inference engine; it does not compute
gradients. A single list would offer the user an option that does not work, such as
"I can train with Q4_K_M".

## Decision

**Two separate catalogues** are kept in `app/services/quantization.py`:

- `TRAINING_QUANTIZATIONS` (10 entries): bitsandbytes NF4/FP4/INT8, GPTQ, AWQ, HQQ,
  torchao-int8 and unquantized bf16/fp16/fp32.
- `EXPORT_QUANTIZATIONS` (41 entries): 31 graded GGUF formats (F32 → TQ2_0) plus GPTQ,
  AWQ, FP8, torchao and MLX.

Each training entry states which backends (`cuda` / `mps` / `rocm` / `cpu`) it runs on
and whether it needs a pre-quantized base model. The API serves the two as separate
endpoints: `/hardware/quantizations/training` and `/hardware/quantizations/export`.

For backward compatibility the value `quantization: "none"` is mapped to `none-bf16`
(`TRAINING_ALIASES`).

## Consequences

- The interface shows two separate selectors and explains the difference between them.
- Thanks to the backend filter, bitsandbytes formats are **not listed** on Apple Silicon;
  if one is selected, the capacity calculation rejects it with the
  `bitsandbytes_unavailable` blocker.
- The consistency of the catalogues is pinned by tests: unique keys, GGUF not being in
  the training list, a monotonic bit ladder (Q2 < Q3 < ... < Q8) and every entry carrying
  a sensible bytes-per-parameter value.
