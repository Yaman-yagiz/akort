# Changelog

All notable changes to Akort are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

To upgrade an install, pull the new version and run `./run.sh` again; see the
[install guide](docs/install.md#upgrading).

## [Unreleased]

### Security

- transformers 5.17.0 → 5.27.1 for CVE-2026-145808 (`transformers serve`, which Akort does
  not run), with huggingface_hub 2.8.0, tokenizers 0.23.3 and peft 0.22.0. The optional
  Unsloth images stay on transformers 5.17.0, the newest version their Unsloth release
  allows.
- Training, evaluation and export jobs do not load "Hub kernels". transformers 5.25 and later
  download that code from the Hub by default while a model loads; the training base image and
  the host worker turn it off (`USE_HUB_KERNELS=NO`).
- The documentation website's `domutils` is 4.1.2 (six vulnerabilities, build time only).

## [1.4.4] - 2026-12-23

### Added

- A model version can be deleted (**Delete** on its page, or
  `POST /api/v1/model-versions/{id}/delete`, with the version's full name typed to confirm).
  Deleting a training said "delete the versions first", but versions could only be archived,
  so a training with a version, its checkpoints and its files could never go. The version
  record and its model card are deleted; the weights stay with the training until it is
  deleted too. A version that is promoted, exported or evaluated, or that trainings, a RAG
  index or a pending approval still use, is kept and the reason is shown. A deleted version's
  number is not given out again (migration `0042`).

### Changed

- The browser demo's evaluation pages show real measurements: two training runs of a log
  classifier (`microsoft/deberta-v3-base`) on the sample data, 3 and 10 epochs, and their
  gold-set evaluations (accuracy 0.71 and 1.00 on 51 test logs, with confidence intervals),
  kept in `scripts/demo_showcase_runs.json`. The tour's evaluation step describes them.

## [1.4.3] - 2026-12-21

### Fixed

- A GGUF export of a model with a large vocabulary could be stopped for lack of memory on a
  small machine: `llama-quantize` keeps a slab of each tensor of up to 8 GB, and Muse Glimmer
  1.5's token table took it to 10.2 GB with the model's own structures, over the 10.9 GB the
  job got on a 16 GB machine. Under a memory limit the slab is now made smaller (the limit
  minus 4 GB, `--max-buffer-size`); the files are byte for byte the same. If memory still runs
  out, the export's error names its limit and the settings that set it.

## [1.4.2] - 2026-12-20

### Added

- A browser demo at https://yaman-yagiz.github.io/akort/demo/: the real interface,
  built with `npm run build:demo`, answers every API request from recorded responses and
  opens with a guided tour (English and Turkish) that walks through datasets, the memory
  preflight, a finished run, evaluation, the registry, a GGUF export with its quality
  report, inference and the guide, linking each step to its guide chapter. Nothing runs
  there: anything that would start or change work says it is a demo. The recording comes
  from `scripts/demo_capture.py`, which starts a throwaway install with the demo seed and
  one real GGUF export (Muse Glimmer 1.5 30B), visits every page in headless Chrome and
  refuses to write a recording that holds a secret of that install. The documentation
  site workflow builds and publishes the demo with the site. The normal build bundles
  none of it.

### Fixed

- A GGUF export now ships a `USAGE_POLICY*` file with the license files, as it already did
  for `USE_POLICY*`. Muse Glimmer 1.5's model card names its `USAGE_POLICY.md` next to the
  Apache 2.0 license, and the export left it out.
- Without a hardware measurement, the Hardware page started on the 8 GB assumption even
  when the installation is set to a profile (`DEFAULT_HARDWARE_PROFILE`, as on a DGX
  Spark), while the preflight planned jobs with that profile. The page now starts on the
  same profile and says it was not measured; `GET /v1/hardware/active` returns the profile
  jobs are planned with and its source.
- The "How to use" commands of a GGUF export with an importance matrix opened the
  `*.imatrix.gguf` file with llama.cpp and Ollama, because it was the first GGUF in the
  list. They now open the first model file; the importance matrix and a vision projector
  (`mmproj*`) are skipped.

## [1.4.1] - 2026-12-20

### Fixed

- The disk check of a GGUF conversion added the download, the reference and the Q8_0 for
  the importance matrix together. A series in parts deletes the download once the
  reference exists, so its Q8_0 never sits next to the download: Muse Glimmer 1.5 30B
  needs 111 GiB that way, and the check asked for 140 GiB and refused it on a disk with
  137 GiB free. The conversion and the importance matrix are now checked as two moments;
  without parts the cached download still counts at both.

## [1.4.0] - 2026-12-20

### Added

- The GGUF quality report checks whether the saved reference reproduces the reference's
  own perplexity on the evaluation text (`reference_check`). llama.cpp saves the
  reference's probabilities only down to 16 below the most likely token's logit; on text
  the model finds very unlikely, such as raw text for an instruction-tuned model, the
  actual next token often falls below that floor and the perplexity recomputed from the
  file comes out lower: Gemma 4 12B on raw Turkish text gave 106.3 instead of 127.7. The
  quality table and the model card draft now say so when the two differ by more than
  5 %, and every type gets its perplexity ratio to the reference's own perplexity
  (`ppl_ratio_reference`), which the **PPL / reference** column shows.
- An export from a base model checks the disk before it downloads anything. If the
  download still missing, the reference and the Q8_0 for the importance matrix do not fit
  in the free space, it stops at once and says how much it needs. A 27B model used to fill
  the disk an hour into the job; Qwen4-35B-A3B needs about 230 GB for its download and
  BF16 reference alone.
- A GGUF series from a base model can be compared with other GGUF releases of the same
  model on your own text (**Compare with other GGUF files**, at most four). Each file is
  looked up on the Hub before the job starts; after the series is measured it is
  downloaded at the repository's current commit, measured against the same reference on
  the same evaluation text, and deleted. Nothing is uploaded or published. The quality
  table and the model card draft list the results with the commit they were measured at;
  a file of another model or tokenizer gets the reason instead of stopping the export.

## [1.3.0] - 2026-12-20

### Added

- The new generation of open models enters the catalog: Gemma 4 (`gemma4`, and
  `gemma4_unified` for the 12B), Qwen4 (`qwen4_moe`) and Muse Glimmer 1.5
  (`muse_glimmer`). They are vision-language models, so they enter inference-only, as
  Gemma 3 27B does: they can be converted to GGUF and served for text prompts, and no
  training template offers them. They used to be refused with `multimodal_unsupported`.
  On the test machines Gemma 4 12B was converted to GGUF and measured, and Google's
  Gemma 4 E2B GGUF answered in a llama.cpp session; Qwen4 and Muse Glimmer 1.5 were not
  converted. Converting Gemma 4 E2B or E4B needs about 20 GB of memory (their per-layer
  embedding table), more than an export job gets on a 16 GB machine.

### Changed

- A session whose engine cannot load the model's architecture is refused before it
  starts (`inference_engine_architecture`), with the way to serve it instead. The vLLM in
  this release (0.28) loads Gemma 4 and Muse Glimmer but not Qwen4, and TensorRT-LLM was
  not run with any of the three. Such a session used to start and fail while loading the
  model. Qwen4 is served with llama.cpp: convert it to GGUF, add the GGUF to the catalog
  as a local model and open that.

### Fixed

- A vLLM session of an inference-only model with full weights (a vision-language model
  such as Gemma 4 or Gemma 3 27B) skipped the memory check, because the check was meant
  only for pre-quantized weights. On an 8 GB card a Gemma 4 E2B session (10 GB of BF16
  weights) was admitted and vLLM ran out of memory while building the model; it is now
  refused before it starts (`inference_model_too_large`). Pre-quantized weights (NVFP4,
  FP8) are recorded when a model is added from the Hub (`weights_quantization`) and still
  skip the check, as their size is not parameters x dtype. A pre-quantized
  vision-language model added before this release is checked as if its weights were
  full; add it again to record its quantization.

## [1.2.2] - 2026-12-19

### Fixed

- A publish to the Hugging Face Hub now sets the access gate and the visibility before it uploads
  any file. A series built privately in parts could outgrow a free account's private storage
  limit (about 100 GB), and the part meant to open it was refused, because the files were
  uploaded while the repository was still private. A new public, gated repository was also public
  without its gate until the upload ended; it now starts private, gets its gate, then opens.
- A publish that hits the account's private storage limit stops with a message that says so and
  how to go on, instead of a raw HTTP 403.

## [1.2.1] - 2026-12-19

### Fixed

- The imatrix and quality steps of a GGUF export no longer run out of memory on a model larger
  than the job's memory. llama.cpp copies some types (`Q4_0`, `Q4_K`, `IQ4_NL`; `Q8_0` on Arm)
  into a faster in-memory layout that cannot be paged out, so measuring a 27B `Q4_K_M` (15 GB) on
  a 16 GB machine ended with an out-of-memory error. A file larger than three quarters of the
  memory limit is now read with `--no-repack`, which keeps the weights memory-mapped.

## [1.2.0] - 2026-12-19

### Added

- A GGUF series of a large base model can be made in parts. A 27B model's download (55 GB),
  BF16 reference (55 GB) and eight finished types (~140 GB) do not fit on a workstation disk
  at once. With "Keep the conversion for the next part", an export keeps the BF16 reference,
  the importance matrix and the reference probabilities in the shared model cache and deletes
  the download once the reference exists; the next export of the same model reuses them and
  only makes, measures and uploads its own types. A kept file is reused only for the same
  model, intermediate type, file prefix and llama.cpp build, and the same text and chunk
  settings; otherwise it is made again. The last part deletes the kept files.
- Publishing a GGUF series to the Hub can add a part to an existing repository: the
  `SHA256SUMS` list keeps the earlier entries, the quality report is merged, and a part
  measured against another reference, on another text or from another revision of the
  original model is refused before any large file is uploaded. The card draft can read the
  repository and list every file in it.
- A vision-language model whose language model the platform knows (Gemma 3 27B: `gemma3`
  with a `gemma3_text` language model) enters the catalog inference-only instead of being
  refused. It can be converted to GGUF and served by vLLM for text prompts; no training
  template offers it, because the templates cannot train the vision tower.

### Changed

- A GGUF export that computes an importance matrix deletes its Q8_0 right after the matrix
  when Q8_0 is not one of the requested types (29 GB for a 27B model).
- The visibility of a Hub repository follows the publish: publishing to an existing private
  repository with "Public" chosen opens it. It used to stay as it was.
- Run comparison and the promotion gate decide whether a difference is real with a paired
  test. Both results were measured on the same examples, so the two prediction files are
  matched by example id and the 95% interval of the per-example difference decides
  (paired bootstrap, 1000 draws, fixed seed); a winner is named only when it excludes zero.
  The comparison used to require two separate intervals not to overlap, which ignores that
  a hard example is hard for both models: in a simulation with 500 shared examples and a
  true gap of about 4.5 points it found the gap in 3.5% of the trials, the paired interval
  in 56%. With no true gap the paired interval named a winner in 3.3% of the trials. The
  paired test covers accuracy, F1, exact match, the judge score, eval loss and perplexity;
  other metrics (ROUGE-L, WER, AUC, nDCG) and files that cannot be matched keep the overlap
  rule, and the verdict says why. The promote window shows a "Paired difference (95%)" row.

### Fixed

- The train/test leakage scan missed Turkish rows that differed from a training row only
  in letter case. It folded text with `casefold()`, which turns "İ" into "i" plus a
  combining dot that the punctuation filter then split off: "İSTANBUL" became "i stanbul"
  and did not match "istanbul", and "IRMAK" did not match "ırmak". The scan now uses the
  same folding as the normalized answer metrics. Run validation again on an existing
  dataset version to rescan it.
- Normalized exact match and ROUGE-L also fold text that was lowercased by Python or
  JavaScript, where "İ" becomes "i" plus a combining dot.

## [1.1.1] - 2026-12-18

### Fixed

- The 1.1.0 images were built but not published: the signing step named a version of the
  cosign installer that does not exist, so the release tags were never created and
  `./run.sh` fell back to building locally. The release workflow now pins an existing
  version, and 1.1.1 publishes the images.
- In the English interface, six "Read more" links (overfitting, instruction mix and guard,
  chat with documents, instruction probe) opened the guide chapter at the top instead of the
  section. Guide links now pick the section anchor for the interface language.
- The note on tabular algorithms said those runs use the CPU queue; every training run
  waits in the training queue. The note on missing bitsandbytes now says the model loads in
  fp32.

### Changed

- The English in-app guide covers everything the Turkish one does, and statements in the
  Turkish guide that no longer matched the code were corrected (memory estimates, the
  preflight note on open inference sessions, defaults, the model catalog, quoted messages).
- The architecture, operations, backup and security docs, the contracts and the decision
  records are available in Turkish. Decision records have English file names.
- A new "Test environments" page names the three machines the measurements in the docs
  come from (a Linux workstation with an 8 GB RTX 4060, an NVIDIA DGX Spark and a MacBook
  Pro), and each measured value names its machine.

## [1.1.0] - 2026-12-18

### Added

- Prebuilt images. Each release publishes every image an install needs, the API, web and
  worker images and the training, export and inference images, to the GitHub Container
  Registry for x86_64 and arm64 (the arm64 CUDA images on NVIDIA's NGC base, as on a DGX
  Spark), with an SBOM, provenance and a cosign signature. `./run.sh` pulls the images of
  the checked-out release instead of building about 20 images, and builds them as before
  with `--build` (air-gapped installs), on a commit between releases or when a pull fails.
  The Unsloth and TensorRT-LLM images stay build-on-request. See the install guide,
  "Prebuilt images".
- A documentation website, <https://yaman-yagiz.github.io/akort/>, in English and Turkish
  with full-text search: the in-app guide, the install and hardware guides, operations,
  architecture, contracts, decision records and every HTTP API endpoint. It is built from
  `docs/` and the guide on each push to `main` (`make docs-site` builds it locally).

### Fixed

- Publishing to the Hugging Face Hub no longer stalls on a slow or shared uplink. The upload
  client could open dozens of connections that timed out on a few MB/s office line; a publish
  now opens a fixed number, set by `HUB_UPLOAD_CONCURRENCY` (default 4, `0` lets the client
  decide).
- A Hub publish retries an upload or the final commit after a network error instead of
  failing the whole job; parts already sent are not sent again.
- The English interface showed the server's Turkish message for 80 error codes (inference
  sessions, local model uploads, roles, judge sessions and more). Every code the API returns
  now has a text in English and Turkish, and a test fails when a new code arrives without
  one.

### Changed

- `./run.sh` on NVIDIA and DGX Spark now also gets the training, export and inference images
  (pulled, or built with `make`) after the services are up; `make build-training-all
  build-export` is no longer a separate install step. `make up` pulls the API and web
  images too. The prebuilt llama.cpp engine covers Ampere and newer cards; a local build
  still targets the machine's own card.
- The llama.cpp engine image no longer recompiles on every commit: the commit label is set
  after the compile step.
- Backend dependencies: Starlette 1.10, Uvicorn 0.56, Pydantic 2.14, SQLAlchemy 2.1.10,
  Alembic 1.20, asyncpg 0.32, arq 0.28, pgvector 0.5, MLflow client 2.22 and other minor
  and patch updates. Tooling: ruff 0.17 (the code is reformatted and checked with its newer
  rules), mypy 1.20.
- Frontend minor and patch updates, among them TanStack Query and Virtual, lucide-react,
  Tailwind CSS and Vitest.
- FastAPI 0.168 (from 0.136). FastAPI now includes routers lazily; the permission check,
  API token scopes, the audit log and the Prometheus `path` label read each route through
  FastAPI's route contexts, so they keep the full route template
  (`/api/v1/projects/{project_id}`). Uploaded file fields are `format: binary` in the
  OpenAPI schema.
- SQLAlchemy moves from 2.0 to 2.1. The database schema and the migrations are unchanged, so
  an upgrade needs no extra step.
- The code base is in English: comments, docstrings, server and log messages, test names,
  the ADRs and the docs. New English versions of the benchmark guide and the DGX Spark and
  NVIDIA Linux hardware guides sit next to their Turkish originals. The Turkish interface,
  the Turkish guide and the `*.tr.md` documents are unchanged.
- API-visible text changes that came with it: server `message` fields are English (the
  interface still builds its own text from each `code`); template names, descriptions and
  tags are English (tags: `audio`, `classification`, `tabular`, `primary`,
  `domain-adaptation`, `alignment`, `vision`); export job `stage` values are `preparing`,
  `running`, `completed`, `cancelled`; a project name with no usable characters gets the
  slug `project`; training logs print `stage:`, `ERROR` and `WARNING` instead of the
  Turkish words. Records written before the upgrade keep their Turkish text, and job
  failure summaries still recognise it.
- `OIDC_PROVIDER_NAME` is empty by default; the login button then shows a localized
  default ("Corporate SSO" / "Kurumsal SSO").
- New installs seed the demo project as "Cybersecurity Demo"; an existing demo project
  keeps its name and is not duplicated.
- The demo content is English: the demo datasets (instructions, preference pairs, the
  security corpus, NER, reranking, triage and incident response dialogues, spoken alerts
  with the labels `critical`, `warning`, `info`, `resolved`), the log lines and sample
  generations of the recorded DEMO run (its numbers and timing are unchanged) and the
  default sample prompts of `llm-sft-lora`. One dataset stays Turkish on purpose to show
  multilingual support: the ASR sample, now named "Turkish Spoken SOC Reports (ASR
  sample)". An existing install keeps the demo data it was seeded with under its current
  names; re-seeding creates no duplicates.
- The DEMO run of a new install points at the instruction dataset it was recorded on; it
  used to point at the ShareGPT dataset.

## [1.0.0] - 2026-12-17

The first public release.

### Platform

- One machine, many users: accounts, project roles, an audit log, MFA, OIDC single sign-on
  and scoped API tokens. Two-person approval for promoting and publishing models.
- Install profiles for Linux with NVIDIA GPUs, NVIDIA DGX Spark and Apple Silicon, and a
  GPU-free demo that replays a recorded run.
- Encrypted secrets, jobs in containers with dropped capabilities and a read-only root file
  system, and storage credentials scoped to a single job.
- Backups with restore drills, Prometheus and Grafana, TLS for office networks.
- The interface and the built-in guide in English and Turkish.

### Data and labeling

- Dataset upload and import from Hugging Face and Kaggle, validation, versioning, splits,
  leakage checks, datasheets and a tokenization preview.
- Labeling projects for text classification and transcript correction.

### Training and evaluation

- 11 training templates: LLM SFT (LoRA/QLoRA), preference tuning (ORPO/DPO/KTO), continued
  pretraining, text classification, NER, embeddings, reranking, image classification,
  speech recognition, audio classification and tabular models.
- A memory preflight for every run, one automatic retry after an out-of-memory error, and
  an optional Unsloth backend on NVIDIA.
- Hyperparameter sweeps, gold sets, metrics with confidence intervals, an LLM judge
  checked against human scores, and RAG evaluation with pgvector.
- A capacity calculator with 23 hardware profiles, based on measured hardware.

### Models and exports

- A model registry with lineage, stages, a promotion checklist and model cards.
- Exports: LoRA adapter, merged safetensors, GGUF, Ollama Modelfile, vLLM-ready and a
  self-contained bundle; publishing to the Hugging Face Hub.
- GGUF from open base models without training: importance matrix (imatrix), a quality
  measurement of every file against the original weights (KL divergence, perplexity, same
  top token), a draft model card and a single-commit publish to the Hub.
- Time-limited inference sessions with vLLM, TensorRT-LLM or llama.cpp behind an
  OpenAI-compatible endpoint.

### Security

- Pillow 13.0.0 in the image classification image, which fixes the known vulnerabilities
  of 11.0.0. If you installed from `main` before this release, rebuild that image with
  `make build-training-vision`.
- i18next 26.7.2 in the web interface.
- The dependency audit in CI now covers every pinned training requirement.

[Unreleased]: https://github.com/Yaman-yagiz/akort/compare/v1.4.4...HEAD
[1.4.4]: https://github.com/Yaman-yagiz/akort/compare/v1.4.3...v1.4.4
[1.4.3]: https://github.com/Yaman-yagiz/akort/compare/v1.4.2...v1.4.3
[1.4.2]: https://github.com/Yaman-yagiz/akort/compare/v1.4.1...v1.4.2
[1.4.1]: https://github.com/Yaman-yagiz/akort/compare/v1.4.0...v1.4.1
[1.4.0]: https://github.com/Yaman-yagiz/akort/compare/v1.3.0...v1.4.0
[1.3.0]: https://github.com/Yaman-yagiz/akort/compare/v1.2.2...v1.3.0
[1.2.2]: https://github.com/Yaman-yagiz/akort/compare/v1.2.1...v1.2.2
[1.2.1]: https://github.com/Yaman-yagiz/akort/compare/v1.2.0...v1.2.1
[1.2.0]: https://github.com/Yaman-yagiz/akort/compare/v1.1.1...v1.2.0
[1.1.1]: https://github.com/Yaman-yagiz/akort/compare/v1.1.0...v1.1.1
[1.1.0]: https://github.com/Yaman-yagiz/akort/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/Yaman-yagiz/akort/releases/tag/v1.0.0
