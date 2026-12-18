# ADR-0011: Publishing to the Hugging Face Hub

**Status:** Accepted · **Date:** 2026-09

## Context

The platform trained, evaluated and exported a model, but the output was a local file.
The way to share a trained model was to download the file and upload it by hand — and in
a repository uploaded by hand, the model card, the license and the provenance are usually
lost.

## Decision

Publishing was added as **a new export target** (`huggingface-hub`), not as a separate
job type. This way the queue, cancellation, log streaming, artifact records and auditing
go through paths that already work.

The upload runs in its own container (`akort/export-hf-hub:1`) and **computes nothing**:
it takes the weights and the model card the platform has already produced and uploads
them. Producing new weights is the job of the merge/gguf exports.

### Why a separate, small image

This is the **only** export target that goes outside the network. The CUDA-based
training image is ~8 GB and contains a compiler, CUDA libraries and PyTorch — none of
which are needed to upload a file. Only `huggingface_hub` is installed on top of
`akort/training-base-cpu:1`.

### Gates

Publishing cannot be undone. Even if the repository is deleted, the weights may already
have been downloaded, cached and indexed. So it has stricter rules than the other targets
(`app/services/hub_publish.py`):

| Rule | Why |
|---|---|
| A DEMO (mock) version cannot be published | The weights do not come from real training |
| An HF token must be set | Write access is needed (ADR-0010) |
| The base model's license must be known | Risk of distributing weights you have no right to |
| The source checkpoint must not be deleted | There is nothing to upload |
| The repository is **private by default** | Making it public by mistake is the one error that cannot be undone |
| Unverified version → warning | Not a block: uploading a draft to a private repository is legitimate |

The model card **cannot be turned off**. The license and the restrictions have to travel
with the weights; `include_model_card` is always forced to `true` in the configuration.

### Interface

The gates are shown as soon as the form opens — not after the user has typed the
repository name and submitted. When "Public" is selected, a clear warning explains what
will happen, and the submit button changes colour.

## Consequences

- The token is passed only into the container environment; it is not written to
  `config.json` and does not end up in the log.
- The list of files to upload is written to the log **before the upload starts**: the
  user sees what will leave before the job ends.
- Platform-internal files, such as the optimizer state and `trainer_state.json`, are not
  uploaded.
- On the Hub, the weights, `README.md` (the model card) and the license files sit
  together.
- The platform still **does not do serving**; publishing is a distribution step, not a
  service.
