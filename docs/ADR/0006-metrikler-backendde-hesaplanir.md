# ADR-0006: Evaluation metrics are computed in the backend

**Status:** Accepted · **Date:** 2026-09

## Context

Evaluation results (F1, PR-AUC, FPR at a fixed TPR, calibration, WER/CER, recall@k) come
from real models and from different task types. These calculations can be done either
in the evaluation container or in the backend.

## Decision

The evaluation container **only produces predictions** (`predictions.jsonl`). Scoring,
baseline comparison and error analysis are done in the backend, in
`app/services/metrics_compute.py`.

## Rationale

- **One place, one logic:** The same metric definition applies to all task types and all
  models. A separate implementation per container would produce silent inconsistencies.
- **Testability:** Pure functions; they are tested without a GPU or a container
  (see `backend/tests/test_metrics.py`).
- **Re-scoring:** When a threshold changes or a new metric is added, there is no need to
  run the model again; the stored predictions are scored again.
- **Domain-specific rules:** Rules such as hiding accuracy in cybersecurity, or
  calibration and subgroup analysis in healthcare, are applied in the backend according
  to the project's domain.

## Consequences

- The training container needs the same metrics too (for example per-step WER in ASR).
  So `backend/app/services/metrics_compute.py` is copied to `training/common/metrics.py`
  with `scripts/sync_metrics.py`; `test_metrics_parity.py` verifies that the two files
  stay identical, and this is checked in CI.
- Because `predictions.jsonl` is stored in MinIO, error analysis and drill-down are always
  possible.
