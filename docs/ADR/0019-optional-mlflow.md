# ADR-0019: MLflow is an optional mirror, off by default

[Türkçe](0019-optional-mlflow.tr.md)

**Status:** Accepted · **Date:** 2026-10-17 · **Related:** [ADR-0003](0003-no-mlflow-model-registry.md)

## Context

MLflow ran in every install from the first version.

- The worker opened an MLflow run for every training run and wrote its parameters; the
  training script wrote metrics live.
- Akort's source of truth, however, has been PostgreSQL from the start: runs, metric
  series, model versions. The Model Registry is not used
  ([ADR-0003](0003-no-mlflow-model-registry.md)).
- The interface read nothing from MLflow. A helper for reading metrics existed in the
  code, but nothing called it.
- MLflow has no authentication and serves artifacts with the MinIO root identity, so it
  was bound to `127.0.0.1` and reached through an SSH tunnel.
- On the two Linux test machines ([test environments](../test-environments.md)) MLflow
  had collected 18 experiments with 170 runs (DGX Spark) and 68 experiments with 285 runs
  (RTX 4060 workstation), all written automatically, and no one was using the MLflow
  interface to look at them.

So every install carried a container, an image and a readiness dependency that the
product did not benefit from.

## Decision

1. MLflow is an optional mirror. The only setting is `MLFLOW_TRACKING_URI`:
   - Empty (the default on a new install): off. The MLflow service does not start,
     Akort does not write to it, and `/health/ready` does not check it.
   - `http://mlflow:5000`: Akort's own MLflow service. `scripts/compose.sh` turns on the
     `mlflow` compose profile by itself. Profiles are passed as flags, so
     `COMPOSE_PROFILES` in `.env` and `--profile` on the command line still work.
   - Any other address: your own MLflow server. Akort writes there, and the local service
     does not start.
2. No data is lost while it is off. Past runs stay in PostgreSQL's `mlflow` schema and
   are visible again when the service is turned back on.
3. The unused metric-reading helper was removed. No code path reads from MLflow.

## Consequences

- To switch MLflow off on an existing install, empty the value in `.env`
  (`MLFLOW_TRACKING_URI=`) and stop the `mlflow` container. To turn it on, set the value
  to `http://mlflow:5000` and run `./scripts/compose.sh up -d`.
- `MLFLOW_TRACKING_URI` reaches the training container empty. `Reporter` does not write
  to MLflow, and the Hugging Face Trainer's MLflow integration is off anyway
  (`report_to=[]`).
- The **MLflow run** field on the run's **Configuration** tab stays empty while MLflow
  is off.
