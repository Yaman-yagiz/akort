# ADR-0019: MLflow is an optional mirror, off by default

**Status:** Accepted · **Date:** 2026-10-17 · **Related:** [ADR-0003](0003-mlflow-registry-kullanilmiyor.md)

## Context

Since the first version, MLflow ran in every install.

- The worker opened an MLflow run for every training and wrote the parameters; the
  training script wrote metrics live.
- The platform's source of truth, however, has been PostgreSQL from the start: runs,
  metric series, model versions. The Model Registry is not used (ADR-0003).
- The interface read nothing from MLflow. A metric-reading helper existed in the code but
  was not called from anywhere.
- MLflow has no authentication and serves artifacts with the MinIO root identity. So it
  was bound only to `127.0.0.1` and opened through an SSH tunnel.
- Measurement (2026-10-17): 18 experiments / 170 runs on the Spark, 68 / 285 on the Arch;
  all written automatically. Nobody in the office is known to use the MLflow interface.

Result: every install carried a container, an image and a dependency in the readiness
check, but the product did not benefit from them.

## Decision

1. MLflow is **an optional mirror**. The only setting is `MLFLOW_TRACKING_URI`:
   - **Empty (the default on a new install):** off. The MLflow service does not start,
     the platform does not write to it, and `/health/ready` does not check it.
   - **`http://mlflow:5000`:** the platform's own service. `scripts/compose.sh` turns on
     the `mlflow` compose profile by itself. Profiles are passed as flags;
     `COMPOSE_PROFILES` in `.env` and `--profile` on the command line are kept.
   - **Another address:** the organization's own MLflow server. The platform writes
     there, and the local service does not start.
2. No data is lost while it is off. Past runs stay in PostgreSQL's `mlflow` schema and
   are visible when the service is turned on again.
3. The unused metric-reading helper was removed. There is no path that reads from MLflow.

## Consequences

- The Spark and the Arch were switched off on 2026-10-17: `MLFLOW_TRACKING_URI=` in
  `.env`, and the `mlflow` container was stopped. To turn it on, set the value to
  `http://mlflow:5000` and run `./scripts/compose.sh up -d`.
- `MLFLOW_TRACKING_URI` reaches the training container empty. `Reporter` does not write
  to MLflow; the HF Trainer's MLflow integration is off anyway (`report_to=[]`).
- The **MLflow run** field in the run's **Configuration** summary stays empty while it is
  off.
