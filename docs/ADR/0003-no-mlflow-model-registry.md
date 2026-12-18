# ADR-0003: The MLflow Model Registry is not used

[Türkçe](0003-no-mlflow-model-registry.tr.md)

**Status:** Accepted · **Date:** 2026-09 · **Related:** [ADR-0019](0019-optional-mlflow.md)

## Context

MLflow tracks runs, parameters, metrics and artifacts. It also has a Model Registry:
model versions, stages (staging, production) and transitions between them.

## Decision

MLflow is used only for tracking. The Model Registry is not used. Model versions, their
states and the promote flow live in Akort's own `ModelVersion` table in PostgreSQL.

## Rationale

- There is one source of truth. A model version's source run, checkpoint, metric
  snapshot, promote reason, export outputs and audit record are already in Akort's
  schema. The registry would be a second source of truth, and the two would have to be
  kept in sync.
- The promote gate belongs to Akort: evaluation on the gold set, comparison with the
  currently promoted version, and an override that needs a written reason. None of these
  fit cleanly into the stage model of the MLflow registry.
- Versions that come from DEMO (mock) runs cannot be promoted. Akort's own state machine
  states this rule explicitly.
- Authorization (roles and access to each project's rows) is in Akort's own layer. MLflow
  has no authorization of its own.

## Consequences

- `TrainingRun.mlflow_run_id` keeps the link to the MLflow run, where the metric history
  can be viewed.
- The frontend never connects to MLflow; it gets metrics from the backend.
- If MLflow cannot be reached, training is not blocked. Only tracking is lost, and this
  is logged.
- MLflow later became an optional mirror that is off by default
  ([ADR-0019](0019-optional-mlflow.md)).
