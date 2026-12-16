# Architecture decision records

Each record is short: context, decision, consequences. When a decision changes, a new
record is written and the old one is marked as superseded. The records themselves are
in Turkish; the table gives each decision in English.

*Mimari karar kayıtları: her kayıt kısa tutulur (bağlam, karar, sonuçlar). Karar
değişirse yeni bir kayıt yazılır ve eskisi "değiştirildi" olarak işaretlenir. Kayıtlar
Türkçedir.*

| No | Decision | Status |
|---|---|---|
| [0001](0001-vite-secimi.md) | Vite instead of Next.js for the frontend | Accepted |
| [0002](0002-arq-secimi.md) | arq instead of Celery for job queues | Accepted |
| [0003](0003-mlflow-registry-kullanilmiyor.md) | The MLflow model registry is not used; Akort has its own | Accepted |
| [0004](0004-keycloak-cikarildi.md) | In-app JWT authentication instead of Keycloak | Partly superseded by 0013, 0017 |
| [0005](0005-compute-provider-soyutlamasi.md) | A `ComputeProvider` interface, with a mock provider that replays a recorded run | Accepted |
| [0006](0006-metrikler-backendde-hesaplanir.md) | Evaluation metrics are computed in the backend | Accepted |
| [0007](0007-host-donanim-ajani.md) | A host agent measures the real hardware | Accepted |
| [0008](0008-local-process-saglayicisi.md) | A `local-process` provider for Apple Silicon (training on the host) | Accepted |
| [0009](0009-quantization-katalog-ayrimi.md) | Separate quantization catalogues for training and export | Accepted |
| [0010](0010-kimlik-bilgileri-sifreli-saklanir.md) | User tokens are entered in the interface and stored encrypted | Accepted |
| [0011](0011-huggingface-hub-yayinlama.md) | Publishing to the Hugging Face Hub is an export target | Accepted |
| [0012](0012-rag-kapsami.md) | RAG: retrieval is evaluated; no chat service | Partly superseded by 0016 |
| [0013](0013-oidc-sso.md) | Single sign-on through an OIDC client, without hosting Keycloak | Accepted |
| [0014](0014-ofis-ici-tek-makine-ve-kurulum-profilleri.md) | One machine per install, install profiles, inference sessions for development; DGX Spark later moved to a memory budget (6 slots, jobs side by side) | Accepted |
| [0015](0015-iki-adimli-dogrulama.md) | Two-step verification (TOTP and recovery codes) for local accounts, required per role | Accepted |
| [0016](0016-gelistirme-amacli-belgelerle-sohbet.md) | Chat with documents for development: embedding/reranking session, live search, the same prompt as measured | Accepted |
| [0017](0017-rbac.md) | Permission-based access: a 40-permission catalogue, built-in and custom roles, project roles, routes closed by default | Accepted |
| [0018](0018-makine-ici-kart-secimi.md) | Several GPUs in one machine: card selection and a budget per card; no pooling across machines | Accepted |
| [0019](0019-mlflow-istege-bagli.md) | MLflow is an optional mirror, off by default; one setting, `MLFLOW_TRACKING_URI` | Accepted |
