# ADR-0003: The MLflow Model Registry is not used

**Status:** Accepted · **Date:** 2026-09

## Context

MLflow is used to track runs, parameters, metrics and artifacts. MLflow also has a Model
Registry component: model versions, stages (staging/production) and a transition flow.

## Decision

MLflow is used **only** for tracking. The Model Registry is **not used**. Model versions,
their states and the promote flow live in the `ModelVersion` table in PostgreSQL.

## Rationale

- **Single source of truth:** A model version's source run, checkpoint, metric snapshot,
  promote reason, export outputs and audit record are already in our own schema. The
  registry would create a second source of truth, and the two systems would have to be
  kept in sync.
- **The promote gate is ours:** Evaluation on the gold set, comparison with the currently
  promoted version and an override with a stated reason — none of these fit cleanly into
  the MLflow Registry's stage model.
- **Mock run isolation:** The rule that versions derived from DEMO runs cannot be promoted
  is expressed explicitly in our own state machine.
- **Authorization:** RBAC and row-level project access are in our own layer; MLflow has
  no authorization of its own.

## Consequences

- `TrainingRun.mlflow_run_id` keeps the link; metric history can be read from MLflow.
- The frontend **does not connect to MLflow directly**; it gets metrics through the
  backend.
- If MLflow is unreachable, training is not blocked; only tracking is lost, and this is
  logged.
