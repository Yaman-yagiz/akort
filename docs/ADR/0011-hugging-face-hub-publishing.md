# ADR-0011: Publishing to the Hugging Face Hub

[Türkçe](0011-hugging-face-hub-publishing.tr.md)

**Status:** Accepted · **Date:** 2026-09

## Context

Akort could train, evaluate and export a model, but the result was a local file. To share
it you downloaded the file and uploaded it by hand, and a repository uploaded by hand
usually loses the model card, the license and the provenance.

## Decision

Publishing is a new export target (`huggingface-hub`), not a separate job type. The
queue, cancellation, log streaming, artifact records and audit log therefore use paths
that already work.

The upload runs in its own container (`akort/export-hf-hub:1`) and computes nothing: it
uploads the weights and the model card that Akort has already produced. New weights come
from the merge and GGUF exports.

### A separate, small image

This is the only export target that sends data outside the network. The CUDA training
image is about 8 GB and contains a compiler, CUDA libraries and PyTorch, none of which
are needed to upload a file. The upload image is `akort/training-base-cpu:1` with only
`huggingface_hub` added.

### Gates

Publishing cannot be undone. Even if the repository is deleted, the weights may already
have been downloaded, cached and indexed. So this target has stricter rules than the
others (`app/services/hub_publish.py`):

| Rule | Why |
|---|---|
| A DEMO (mock) version cannot be published | The weights do not come from real training |
| An HF token must be set | Write access is needed ([ADR-0010](0010-encrypted-user-secrets.md)) |
| The base model's license must be known | Otherwise you may distribute weights you have no right to |
| The source checkpoint must not be deleted | There would be nothing to upload |
| The repository is private by default | Making it public by mistake is the one error that cannot be undone |
| An unverified version gets a warning | Not a block: uploading a draft to a private repository is legitimate |

The model card cannot be turned off. The license and the restrictions have to travel
with the weights, so `include_model_card` is always forced to `true` in the
configuration.

### Interface

The form shows the gates as soon as it opens, not after the user has typed a repository
name and submitted. Choosing **Public** shows a warning that explains what will happen,
and the submit button changes colour.

## Consequences

- The token is passed only into the container environment. It is not written to
  `config.json` and does not end up in the log.
- The list of files to upload is written to the log before the upload starts, so the user
  sees what will leave the machine before the job ends.
- Files that only matter inside Akort, such as the optimizer state and
  `trainer_state.json`, are not uploaded.
- On the Hub, the weights, `README.md` (the model card) and the license files sit
  together.
- Akort still does not serve models. Publishing is a distribution step, not a service.
