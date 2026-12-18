# ADR-0006: Evaluation metrics are computed in the backend

[Türkçe](0006-metrics-computed-in-backend.tr.md)

**Status:** Accepted · **Date:** 2026-09

## Context

Evaluation results (F1, PR-AUC, FPR at a fixed TPR, calibration, WER/CER, recall@k) come
from real models and from different task types. They can be computed either in the
evaluation container or in the backend.

## Decision

The evaluation container only produces predictions (`predictions.jsonl`). Scoring,
comparison with a baseline and error analysis happen in the backend, in
`app/services/metrics_compute.py`.

## Rationale

- Each metric has one definition, and it applies to every task type and every model. A
  separate implementation in each container would drift apart without anyone noticing.
- The metrics are pure functions, tested without a GPU or a container
  (`backend/tests/test_metrics.py`).
- Changing a threshold or adding a metric does not mean running the model again: the
  stored predictions are scored again.
- Domain rules are applied in the backend according to the project's domain, for example
  hiding accuracy in cybersecurity projects, or calibration and subgroup analysis in
  healthcare projects.

## Consequences

- The training container needs some of the same metrics (for example WER at each step of
  ASR training). `scripts/sync_metrics.py` copies `backend/app/services/metrics_compute.py`
  to `training/common/metrics.py`, and `test_metrics_parity.py` checks in CI that the two
  files stay identical.
- `predictions.jsonl` is stored in MinIO, so error analysis and drill-down are always
  possible.
