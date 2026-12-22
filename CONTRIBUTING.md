# Contributing to Akort

Thanks for your interest. Bug reports, ideas, documentation fixes and code are all
welcome. This page covers how to set up a development environment, the checks a change
has to pass, and the few rules the project does not bend.

For security problems, do **not** open a public issue; follow [SECURITY.md](SECURITY.md).

## Ground rules

A pull request that breaks one of these rules will not be merged, however useful it is
otherwise.

1. **No simulated training.** No `time.sleep()` progress, no random loss or accuracy, no
   placeholder metrics. Every number comes from a real run. The mock provider replays a
   recorded run and is always labelled as a demo; it never stands in for the real runner.
2. **Training never runs in the API process.** Jobs run in separate workers, inside job
   containers (or host processes on macOS).
3. **Every schema change is an Alembic migration.** Never `Base.metadata.create_all()`.
4. **The API never executes commands it receives.** No endpoint runs a string from a user
   as a shell or Docker command. Jobs start only from templates versioned in this
   repository.
5. **Secrets never reach the browser.** Storage credentials, Hugging Face tokens and API
   keys never appear in a response.
6. **No half-finished features.** A feature is either complete, tested and documented, or
   it is not merged.
7. **Do not guess and present it as measured.** If something cannot be measured (memory
   bandwidth, a license), say so instead of inventing a value.

## Development setup

You need Docker 26+ with Compose v2, Python 3.11 or 3.12, Node.js 22 or newer
(`.nvmrc` pins 24) and `make`.

```bash
git clone https://github.com/Yaman-yagiz/akort.git
cd akort
make setup          # backend/.venv, frontend/node_modules and the pre-commit hook
./run.sh --dev      # services with hot reload: API --reload, Vite dev server on :5173
```

Without a GPU, `./run.sh --demo` runs the whole interface with a recorded training run.
On Apple Silicon, `./run.sh --mac` plus `make setup-training-host` and two
`make worker-host` terminals run real training on MPS (see the
[install guide](docs/install.md#mac-apple-silicon-mac)).

## Checks

The single list of checks lives in the `Makefile`; CI runs the same targets.

```bash
make ci             # everything CI runs: static checks first, then tests
make ci-static      # lint, unused code, end-of-life versions, OpenAPI, compose
make test           # backend (pytest + testcontainers) and frontend (vitest) with coverage thresholds
make test-unit      # backend unit tests only, no Docker needed
make format         # format the code
make openapi        # regenerate docs/api/openapi.json after an API change
```

| Check | When | What runs |
|---|---|---|
| pre-commit hook | every commit | ruff and prettier on staged files; rejects new files over 512 KB and merge markers |
| `make ci-static` | before tests | ruff, mypy, eslint, prettier, tsc, unused code (vulture, knip), end-of-life check, OpenAPI sync, compose validation |
| `make ci-tests` | after static checks | backend and frontend tests with coverage thresholds, frontend build |
| `make test-live` | against a running install | real training, downloads and exports end to end (`backend/tests_live`) |

Backend integration tests start real PostgreSQL, Valkey and MinIO containers through
`testcontainers`, so Docker must be running. Coverage thresholds
(`backend/pyproject.toml`, `frontend/vitest.config.ts`) only move up.

Live tests open their own `QA …` projects and remove them at the end. Run them against
a development install, never against data you care about.

## Code and text style

- Python: ruff (lint and format) and mypy with `disallow_untyped_defs`. TypeScript:
  `strict`, eslint and prettier.
- Code-level text is English: comments, docstrings, server and log messages, test names
  and messages, commit messages and documentation. Turkish belongs only in the Turkish
  interface (`frontend/src/i18n/tr.ts`), the Turkish guide (`frontend/src/content/kilavuz/`),
  the `*.tr.md` documents and Turkish sample data (Turkish text that the platform processes,
  such as RAG stopwords or the instruction probes).
- Every error code the API can return needs a text in both interface languages
  (`errors.<code>`); `backend/tests/test_error_code_texts.py` checks it.
- The interface is bilingual. Every new string goes into both
  `frontend/src/i18n/en.ts` and `frontend/src/i18n/tr.ts`; a test checks that the two
  have the same keys.
- When you change behaviour a user can see, update the in-app guide in the same pull
  request: `frontend/src/content/guide-en/` (English) and `frontend/src/content/kilavuz/`
  (Turkish, more detailed). `frontend/src/content/guide.test.ts` checks that both have
  every chapter and that every internal link resolves.
- Keep error messages concrete: say what happened and what to do next.

## Writing documentation

Documentation fixes are welcome, from a typo to a new page. Before you write, read
[docs/writing-style.md](docs/writing-style.md) ([Türkçe](docs/writing-style.tr.md)): it
describes the readers, the voice, what to leave out and how to quote measured numbers.
When a page has a Turkish version (a `*.tr.md` twin, or the Turkish guide), change both in
the same pull request so they keep saying the same things.

## Documentation website

The [documentation website](https://yaman-yagiz.github.io/akort/) is built with Astro
Starlight from the files the repository and the app already use: `docs/` (a `*.tr.md` file
is the Turkish version of its `*.md` twin) and the in-app guide. Edit those; `docs-site/`
holds only the site's configuration, its landing pages (`docs-site/authored/`) and the sync
script that converts the sources at build time. You need Node.js 22.23.4 or newer.

```bash
make docs-site-dev                # live preview on http://localhost:4321/akort/, follows your edits
make docs-site                    # what CI runs: transform tests, build with link check, search index
cd docs-site && npm run preview   # serve that build; search works here, not in the dev server
```

Link between documents with relative paths (`[backups](backup.md)`, `../install.md#tls`),
and from the guide with in-app routes (`/app/docs/<chapter>#<anchor>`); the sync turns them
into site URLs, and a link that leads nowhere fails the build. A new file under `docs/`
also needs a place in the sidebar (`docs-site/scripts/lib/sidebar.mjs`); the sync fails
until it has one.

## Browser demo

The [browser demo](https://yaman-yagiz.github.io/akort/demo/) is the frontend built with
`npm run build:demo`: it answers the API from `frontend/src/demo/recording.json` and opens
with the guided tour in `frontend/src/demo/tourSteps.ts`. The documentation site workflow
publishes it below the site. When a page asks the API for something the recording does not
hold, the demo says so; record again after changing what a page requests:

```bash
backend/.venv/bin/python scripts/demo_capture.py    # needs Docker, Chrome and frontend/node_modules
cd frontend && npm run build:demo && npx vite preview --outDir dist-demo --base /akort/demo/
```

The capture starts a throwaway install with the demo seed, the real export in
`scripts/demo_showcase_export.json` and the real training runs and evaluations in
`scripts/demo_showcase_runs.json`, visits every page and writes the recording; it refuses
to write one that holds a secret of that install. `--data-dir` sets the disk the demo
shows as the data disk (use an empty volume, not your system disk).

## Adding a training template

Templates are code, not user input. A user only fills in the validated parameters of an
existing template.

1. **Config schema:** `backend/app/templates/<key>.py`. Derive from the shared config
   classes, set `extra="forbid"` and give every numeric field a range.
2. **Register it:** add the module to `load_registry()` in
   `backend/app/templates/base.py`. The `image_ref` you set (for example
   `akort/training-my-template:1`) joins the image allowlist.
3. **Training script:** `training/<key>/train.py`. Use `common/reporter.py` and
   `common/callbacks.py` instead of writing the protocol by hand. Exit codes: `0`
   success, `1` error, `2` out of memory, `3` cancelled.
4. **Dockerfile:** `training/<key>/Dockerfile`, based on `akort/training-base:1`
   (or `akort/training-base-cpu:1` when the template does not need a GPU), and add it to
   the matching `build-training-*` target in the `Makefile`. So that releases publish
   it, add it to the `derived` matrix in `.github/workflows/release.yml` and to `JOBS`
   (and its build target) in `scripts/images.sh`; the tests say what is missing.
5. **macOS:** to run it on Apple Silicon, add the template key to
   `_TEMPLATE_DIRECTORIES` in `backend/app/compute/local_process.py`.
6. **Verify:** `make ci`, then `./scripts/compose.sh exec api python -m app.cli sync-templates`
   and a real run (`make smoke-train`, or `make smoke-train-docker` on NVIDIA).

The full protocol between the platform and a job container is in
[docs/contracts/training-container.md](docs/contracts/training-container.md).

## Pull requests

- Keep a pull request to one change, with tests that fail without it.
- Describe what changed and why, and how you verified it (commands, hardware).
- `make ci` must pass.
- By submitting a contribution you agree that it is licensed under the
  [Apache License 2.0](LICENSE), the license of this project.
