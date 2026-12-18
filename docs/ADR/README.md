# Architecture decision records

[Türkçe](README.tr.md)

An architecture decision record (ADR) is a short note on one design decision: the
situation that called for it, what was chosen and what follows from it. Read them to learn
why the code is built the way it is before you change it. Write a new record, in the same
layout (status, date, context, decision, consequences), when your change alters how Akort
is structured or what is in its scope, such as a new service, a new dependency or a
different trust boundary, and mark the record it replaces as superseded instead of
rewriting it.

| No | Decision | Status |
|---|---|---|
| [0001](0001-vite-over-nextjs.md) | Vite instead of Next.js for the frontend | Accepted |
| [0002](0002-arq-over-celery.md) | arq instead of Celery for the job queues | Accepted |
| [0003](0003-no-mlflow-model-registry.md) | Akort keeps its own model registry; the MLflow Model Registry is not used | Accepted |
| [0004](0004-in-app-jwt-instead-of-keycloak.md) | In-app JWT authentication instead of Keycloak | Partly superseded by 0013, 0017 |
| [0005](0005-compute-provider-interface.md) | A `ComputeProvider` interface, with a mock provider that replays a recorded run | Accepted |
| [0006](0006-metrics-computed-in-backend.md) | Evaluation metrics are computed in the backend | Accepted |
| [0007](0007-host-hardware-agent.md) | A host agent measures the real hardware | Accepted |
| [0008](0008-local-process-provider.md) | A `local-process` provider for Apple Silicon (training on the host) | Accepted |
| [0009](0009-separate-quantization-catalogues.md) | Separate quantization catalogues for training and export | Accepted |
| [0010](0010-encrypted-user-secrets.md) | User tokens are entered in the interface and stored encrypted | Accepted |
| [0011](0011-hugging-face-hub-publishing.md) | Publishing to the Hugging Face Hub is an export target | Accepted |
| [0012](0012-rag-scope.md) | RAG: retrieval is measured; no chat service | Partly superseded by 0016 |
| [0013](0013-oidc-sso.md) | Single sign-on through an OIDC client, without hosting Keycloak | Accepted |
| [0014](0014-single-machine-and-install-profiles.md) | One machine per install, install profiles, inference sessions for development; on the DGX Spark, jobs later run side by side under a memory budget (6 slots) | Accepted |
| [0015](0015-two-step-verification.md) | Two-step verification (TOTP and recovery codes) for local accounts, required per role | Accepted |
| [0016](0016-chat-with-documents.md) | Chat with documents for development: embedding and reranking sessions, live search, the same prompt as in measurement | Accepted |
| [0017](0017-rbac.md) | Permission-based access: a catalogue of 40 permissions, built-in and custom roles, project roles, routes closed by default | Accepted |
| [0018](0018-gpu-selection-within-a-machine.md) | Several GPUs in one machine: card selection and a budget per card; no pooling across machines | Accepted |
| [0019](0019-optional-mlflow.md) | MLflow is an optional mirror, off by default; one setting, `MLFLOW_TRACKING_URI` | Accepted |
