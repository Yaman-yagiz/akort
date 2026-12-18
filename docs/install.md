# Install guide

[Türkçe](install.tr.md)

Akort runs on one machine. An **install profile** decides what runs where. You pick it
once; it is written to `.env`, and every later command (`./run.sh`, `make`, backups)
uses the same set of compose files.

| Profile | Machine | Typical use | Training runs in |
|---|---|---|---|
| `spark` | NVIDIA DGX Spark (GB10, aarch64, 128 GB unified memory) | Team server on your local network | Containers with GPU access |
| `nvidia` | x86_64 Linux with an NVIDIA GPU | Workstation, or a second server | Containers with GPU access |
| `mac` | Apple Silicon Mac | Development, small models | Host processes with MPS |
| `demo` | Any machine without a GPU | Trying the interface, UI work | Nothing: a recorded run is replayed |

Without a profile, Akort picks one from the machine: macOS on arm64 → `mac`; Linux with
the NVIDIA container runtime → `spark` on aarch64, `nvidia` on x86_64; anything else →
`demo`. `make profile` shows the active profile and its compose files.

The `nvidia`, `spark` and `mac` profiles were each tested on one reference machine,
described on [Test environments](test-environments.md). Times and sizes on this page
are approximate and depend on your hardware and network.

## Requirements

- Docker Engine 26+ (Docker Desktop on macOS) with Compose v2.
- About 20 GB of free disk for the services, plus about 45 GB (x86_64) or 55 GB (DGX Spark)
  for the CUDA job images ([Prebuilt images](#prebuilt-images)).
- For `nvidia` and `spark`: an NVIDIA driver (580 or newer for RTX 50xx and DGX Spark)
  and the NVIDIA Container Toolkit.
- For `mac` and for development: Python 3.11 or 3.12, Node.js 22+ and `make`.
- A current browser: Chrome/Edge 111+, Safari 16.4+ or Firefox 128+.

## First start

```bash
git clone https://github.com/Yaman-yagiz/akort.git
cd akort
./run.sh --<profile>
```

The first run:

- generates every secret (`SECRET_KEY`, `ENCRYPTION_KEY`, database, object store, queue
  and Grafana passwords) and the first admin password at random. The password is
  printed once and kept in `.env` as `SEED_ADMIN_PASSWORD`. The admin account is
  `admin@example.com`; change the password after the first login (Settings → Password);
- pulls the prebuilt images of the checked-out release, or builds them
  ([Prebuilt images](#prebuilt-images));
- applies the database migrations and creates the template catalog, a demo project and
  a recorded demo run;
- waits until every service is healthy and prints the addresses.

Running `./run.sh` again updates an install; it never overwrites secrets.

Prebuilt images exist for releases. A clone of the default branch is usually a few commits
past the last release; `./run.sh` then builds the images instead. To use the prebuilt ones,
check out the latest release first:

```bash
git checkout "$(git describe --tags --abbrev=0)"
```

The `mac` and `demo` profiles also create two demo accounts with known passwords for
local development: `researcher@example.com` / `researcher12345` and
`viewer@example.com` / `viewer12345`. Server profiles do not.

## Linux with an NVIDIA GPU (`nvidia`)

1. Install the NVIDIA driver, Docker and the NVIDIA Container Toolkit, then register
   the runtime and restart Docker:

   ```bash
   sudo nvidia-ctk runtime configure --runtime=docker
   sudo systemctl restart docker
   docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi   # must print your GPU
   ```

   Reboot after a driver update; until then containers fail with
   `Driver/library version mismatch`.

2. Start:

   ```bash
   ./run.sh --nvidia            # only this machine can reach it (default)
   ./run.sh --nvidia --lan      # or serve your local network, like a server
   ```

   Once the services are up, `./run.sh` gets the training, export and inference images
   (about 20 GB to download the first time). Their base is PyTorch 2.6 with CUDA 12.4,
   for Ampere and Ada cards (RTX 30xx, 40xx). RTX 50xx and other Blackwell cards need the
   NGC base, which has no prebuilt x86_64 variant: `./run.sh` sees the card and builds
   the job images here with `TRAINING_BASE=ngc` (an hour or more). By hand:
   `make build-training-all build-export TRAINING_BASE=ngc`.

More detail (driver and Docker setup, disk space for the images, a first-run checklist,
what an 8 GB card can train): [hardware/nvidia-linux.md](hardware/nvidia-linux.md).

## NVIDIA DGX Spark (`spark`)

```bash
./run.sh --spark                 # generates .env, starts, waits until healthy, gets the images
```

The arm64 job images are built on NVIDIA's NGC PyTorch base, like
`make build-training-spark` builds them on the machine (`./run.sh --spark --build` does
that instead of pulling).

The `spark` profile treats the machine as a team server:

- It serves your local network over HTTPS: the interface at `https://<server>` and the
  S3 API at `https://<server>:9443`. It creates an internal certificate authority and a
  server certificate (`volumes/tls/`); add the CA to each team computer once (see
  [TLS](#tls)). The server name comes from `hostname -f`; use
  `./run.sh --spark --host akort.office` for another name.
- It sets `ENVIRONMENT=prod`: the API refuses to start with a default or weak secret,
  with demo accounts, or with `CORS_ORIGINS=*`.
- Jobs share the unified memory: up to 6 jobs run side by side
  (`GPU_WORKER_MAX_JOBS=6`) as long as their estimated memory fits the budget; the
  others wait in the **Waiting for memory** stage. Open inference sessions take their
  share from the same budget.

Detailed notes (driver, unified memory, verification checklist):
[hardware/dgx-spark.md](hardware/dgx-spark.md).

## Mac (Apple Silicon, `mac`)

Docker on macOS cannot pass the Metal device into a container, so training runs as host
processes ([ADR-0008](ADR/0008-local-process-provider.md)):

```bash
make setup                   # backend and frontend environments
make setup-training-host     # training/.venv: PyTorch with MPS (~1.5 GB)
./run.sh --mac               # services in Docker, all bound to 127.0.0.1
make worker-host q=gpu       # second terminal: training
make worker-host q=cpu       # third terminal: validation, exports, RAG indexing
make agent                   # optional, fourth terminal: measures the real Mac hardware
```

Without the host agent, the platform sees the Docker VM's CPU and memory instead of the
Mac's.

Limits on Apple Silicon:

- No bitsandbytes, so no 4-bit or 8-bit QLoRA; the preflight says so and suggests bf16
  LoRA. Models load in fp32 outside CUDA.
- `vllm-ready` exports need CUDA and are refused up front.
- GGUF and Ollama exports need llama.cpp on the host. Tell Akort where it is:

  ```bash
  brew install llama.cpp                            # llama-quantize, llama-server
  git clone https://github.com/ggml-org/llama.cpp   # convert_hf_to_gguf.py
  ```

  ```ini
  # .env
  LLAMA_CPP_DIR=/Users/<you>/llama.cpp
  LLAMA_QUANTIZE=/opt/homebrew/bin/llama-quantize
  ```

  Then restart the services (`./run.sh`) and the host workers.

Host environments are not refreshed by `git pull`. `make worker-host` compares the
pinned versions in `backend/.venv` and `training/.venv` with the repository and refuses
to start when they differ; run `make setup-backend setup-training-host` after updating.

## Demo without a GPU (`demo`)

```bash
./run.sh --demo
```

No real training happens. The whole interface works with the event stream of a recorded
real run, and every demo item is labelled as such
([ADR-0005](ADR/0005-compute-provider-interface.md)).

## Day-to-day commands

| Task | Command |
|---|---|
| Start or update | `./run.sh` (profile from `.env`) |
| Get the images without starting | `make images` (`make images BUILD=1` builds them) |
| Stop (data is kept) | `./run.sh --stop` |
| Status | `./run.sh --status` |
| Logs | `make logs` |
| Monitoring (Prometheus, Alertmanager, Grafana) | `make up-monitoring` |
| Backup | `make backup` (see [backup.md](backup.md)) |
| Profile and compose files | `make profile` |
| Any compose command | `./scripts/compose.sh <command>`, e.g. `./scripts/compose.sh exec api bash` |

Do not run `docker compose -f infra/docker-compose.yml …` directly: the profile's extra
compose files (GPU, unified-memory limits, data directory, TLS) would be left out.

If `./run.sh` cannot confirm the start, it reads `/health/ready` and tells you which case
it is: the API never came up, the API is up but a dependency (PostgreSQL, Valkey, MinIO)
is not ready, or the API answered something unexpected. The last log lines of the failing
service follow.

## Upgrading

To the next release, with prebuilt images:

```bash
git fetch --tags
git checkout v1.0.1          # the new release
./run.sh
```

Following the default branch instead (`git pull`, then `./run.sh`) builds the images on
the machine.

`./run.sh` pulls (or builds) the API and web images, applies new migrations on start,
then gets the job images of the new version; an upgrade downloads only the layers that
changed. `docker image prune` afterwards frees the previous version's images. If jobs
are running, it asks first: stopping a worker stops its job container (training writes a
cancel checkpoint) and marks the job `orphaned`; the run page then offers to resume from
the last checkpoint.

### Upgrading from DaVinci

Akort was called DaVinci before its first public release. Container, volume, network and
image names changed from `davinci` to `akort`, and the `DAVINCI_*` settings are now
`AKORT_*`. Docker cannot rename volumes, so a script copies the data:

```bash
make backup                            # with the old code, before anything else
./scripts/compose.sh down              # stop the old stack with the OLD code; volumes are kept
# stop host workers too if you use them (macOS)
git pull
scripts/migrate_compose_project.sh --dry-run    # see the plan
scripts/migrate_compose_project.sh              # copy volumes, update .env, retag images
./run.sh
```

Stop the old stack before `git pull`: the new compose files use the new names and would
not match the old containers and networks. The copy needs free disk space roughly equal to
the old volumes; the old volumes stay until you delete them.

The script copies each `davinci_<name>` volume into an empty `akort_<name>` volume and
compares file counts and sizes; it never writes over a volume that has data and stops if
a running container still uses an old volume. It backs up `.env` and changes only the
project name, network names, image names and setting names; secrets stay as they are.
It adds `akort/*` tags to your local `davinci/*` images, so the training images need no
rebuild. The queue store moves from Redis to Valkey, which cannot read Redis 7.4 data,
so the queue starts empty (anything durable lives in PostgreSQL; queued jobs are picked
up again). Old volumes are not deleted; remove them with the printed
`docker volume rm` commands once the new install works. API tokens that start with
`dvt_` keep working until they expire; new tokens start with `akt_`. Backups taken
with DaVinci restore as before.

Three names that other systems see also changed:

- Outgoing webhooks are signed with `X-Akort-Signature` and `X-Akort-Timestamp` (also
  `X-Akort-Event`, `X-Akort-Delivery`) instead of `X-DaVinci-*`; update your receivers.
- Prometheus metrics start with `akort_` instead of `mtp_`. The bundled Grafana
  dashboards and alerts use the new names; update your own queries.
- The web UI keeps its session and settings under new browser keys, so everyone signs in
  once more and chooses the language again.

## Prebuilt images

Each release publishes every image an install needs to the GitHub Container Registry,
for linux/amd64 and linux/arm64, with an SBOM, a provenance attestation and a keyless
cosign signature. Approximate sizes (download / on disk):

| Images | x86_64 | arm64 (DGX Spark; Mac: API and web only) |
|---|---|---|
| API (also the workers) and web | 0.5 / 1.7 GB | 0.5 / 1.7 GB |
| Training, evaluation, export and RAG: 16 images on one shared CUDA base | 6 / 13 GB, PyTorch 2.6 + CUDA 12.4 | 12 / 25 GB, NGC PyTorch 25.11 |
| vLLM (export check and inference sessions) | 9 / 20 GB | 10 / 20 GB |
| llama.cpp (GGUF sessions; Ampere and newer) | 4 / 9 GB | 4 / 9 GB |

`./run.sh` pulls the images of the checked-out commit
(`ghcr.io/yaman-yagiz/akort-<name>:sha-<commit>`) and tags them with the names the
platform runs (`akort/<name>:1`), so the allowlist, the image labels and the
reproducibility records work as for a local build. Workers still never pull: they start
only allowlisted images that are already on the machine. The `mac` and `demo` profiles
need only the API and web images.

`./run.sh` builds the images on the machine instead, as it always did, when:

- you ask for it: `./run.sh --build`, or `AKORT_BUILD_IMAGES=1` in `.env`. Air-gapped
  installs use this; the build still needs the public base images (Python, Node.js,
  nginx, PyTorch or NGC, vLLM, CUDA), from a mirror;
- the checkout has local changes, or is a commit between releases;
- the registry cannot be reached, or an image is missing for this architecture. One
  missing image builds only its own family of images.

Building takes from a few minutes (API and web) to over an hour for the job images
(llama.cpp compiles its CUDA kernels). Two images are never prebuilt: the Unsloth images
(AGPL-3.0 files, see [hardware/nvidia-linux.md](hardware/nvidia-linux.md);
`make build-training-unsloth`) and TensorRT-LLM (25–60 GB; `make build-inference-trtllm`).

Other settings: `AKORT_IMAGE_REGISTRY` points to an organisation mirror (images are
named `<prefix>-<name>`, default prefix `ghcr.io/yaman-yagiz/akort`), and
`AKORT_IMAGE_TAG=1.0.1 ./run.sh` pulls a given tag once. To check a signature:

```bash
cosign verify ghcr.io/yaman-yagiz/akort-api:1.0.1 \
  --certificate-identity-regexp '^https://github.com/Yaman-yagiz/akort/\.github/workflows/release\.yml@' \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com
```

### Publishing the images (maintainers and forks)

Pushing a `v*` tag runs [the release workflow](../.github/workflows/release.yml). It builds
each image natively on GitHub's x86_64 and arm64 runners (about 45 jobs, 2–3 hours, mostly
llama.cpp and the NGC base) and publishes `<version>`, the channel tag `1` (not for
pre-releases) and `sha-<commit>`. A manual run (Actions → Release images → Run workflow)
publishes `sha-<commit>` for a branch. A failed image does not stop the others; the last
job lists what is incomplete, and installs build what they cannot pull.

Packages pushed from a personal account start private. After the first run, open each
package once (your profile → Packages → `akort-<name>` → Package settings → Change
visibility → Public): `akort-api`, `akort-web`, the 19 job images that
`scripts/images.sh --list jobs` prints, `akort-training-base` and `akort-training-base-cpu`.
Until then pulls fail and installs build the images themselves.

## Data on another disk

Put an absolute path in `.env`; the data-directory compose file is then added to every
command:

```bash
AKORT_DATA_DIR=/srv/akort
sudo install -d -o 1000 -g 1000 /srv/akort/{workspaces,hf-cache,checkpoints}
sudo install -d /srv/akort/{postgres,redis,s3}
```

Data in existing named volumes does not move by itself: take a backup (`make backup`),
set the path, then restore it (`scripts/restore.sh --yes <backup>`).

## Encryption at rest (optional)

Persistent data (PostgreSQL including vectors, objects, checkpoints, the model cache) is
not encrypted by Akort itself. Two layers can be added:

1. **The data disk:** keep `AKORT_DATA_DIR` (or Docker's data root) on a LUKS-encrypted
   file system. The easiest way is to choose disk encryption when installing the OS.
2. **The object store:** MinIO encrypts objects with SSE-S3:

   ```bash
   echo "MINIO_KMS_SECRET_KEY=akort-sse:$(openssl rand -base64 32)" >> .env
   ./run.sh
   make encrypt-objects        # encrypts objects written before
   make verify-encryption      # checks both layers; exits 1 and says what is missing
   ```

   **If the key is lost, encrypted objects cannot be read.** Keep `MINIO_KMS_SECRET_KEY`,
   like `SECRET_KEY` and `ENCRYPTION_KEY`, apart from the backups (in a password
   manager).

## Local models

To add models from outside the Hugging Face Hub (GGUF files from LM Studio or Ollama,
your own HF-format folders, uploads from the browser), set one or both directories.
Both are absolute host paths, mounted at the same path into the API, the workers and
job containers:

| Setting | Contents | Access |
|---|---|---|
| `LOCAL_MODELS_DIR` | HF folders and `.gguf` files; uploads go to `uploads/` | API writes, jobs read |
| `OLLAMA_MODELS_DIR` | An Ollama store (`manifests/` + `blobs/`, usually `~/.ollama/models`) | Read-only everywhere |

A new install sets `LOCAL_MODELS_DIR=<repo>/volumes/models`. The directory must belong to
uid 1000. Restart the services after changing either setting. GGUF models open in
inference sessions with llama.cpp: build its engine image once on NVIDIA
(`make build-inference-llamacpp`); on a Mac, `llama-server` from `brew install llama.cpp`
is used.

## TLS

TLS is on by default for installs that serve the network (`AKORT_TLS=1`); turn it on or
off with `./run.sh --tls` or `./run.sh --no-tls`.

`./run.sh` calls `scripts/make_certs.sh` on every start (by hand: `make certs`):

- `volumes/tls/ca/ca.crt` is the internal CA. Its key never leaves the server and is not
  mounted into any container. The CA can only sign this install's names and private IP
  ranges (name constraints), so even a stolen key cannot issue a certificate for
  another site in your team's browsers.
- The server certificate (825 days) covers the server name, `localhost`, the machine's
  names and private IPs. It is renewed by itself 30 days before expiry or when the
  server name changes. Add a name with `make certs HOST=akort.office.local`.

Add the CA to each team computer once (`ca.crt` is not secret). First compare its
fingerprint with the server:
`openssl x509 -in volumes/tls/ca/ca.crt -noout -fingerprint -sha256`.

| System | Command |
|---|---|
| macOS | `sudo security add-trusted-cert -d -r trustRoot -k /Library/Keychains/System.keychain ca.crt` |
| Windows | `certutil -addstore -f Root ca.crt` (administrator PowerShell) |
| Ubuntu / Debian | `sudo cp ca.crt /usr/local/share/ca-certificates/akort.crt && sudo update-ca-certificates` |
| Arch / Fedora | `sudo trust anchor --store ca.crt` |
| Firefox | Settings → Privacy & Security → Certificates → View Certificates → Authorities → Import |

To use your organisation's own certificate, put it (with its chain) at
`volumes/tls/server/server.crt` and its key at `volumes/tls/server/server.key`
(mode `600`). The script does not touch a certificate it did not sign; it only checks
expiry and names, and warns. `AKORT_TLS_DIR` points to another directory.

Ports: `WEB_TLS_PORT` (443) and `S3_TLS_PORT` (9443). With TLS, port 8080 only
redirects to HTTPS and MinIO's plain port (9000) binds to `127.0.0.1`.

### Opening an existing install to the network

```bash
./run.sh --lan --host <server-name> --tls
```

This sets the network settings and `ENVIRONMENT=prod`. It never changes existing
secrets: the database and object store were created with them. If they are still the
example values, the script warns and the API refuses to start. Change them in this
order: the admin password (in the interface), the PostgreSQL password
(`ALTER USER … WITH PASSWORD` and `POSTGRES_PASSWORD` in `.env`), `MINIO_ROOT_PASSWORD`,
then `SECRET_KEY` (every session ends and stored Hugging Face tokens must be entered
again). Make sure `SEED_DEMO_USERS=false` and delete demo accounts in
Settings → Users. Then run `./run.sh`.

Only nginx is reachable from the network: the interface on 443 (the API is under
`/api/`) and the S3 API on 9443 (signed requests only). The API, MinIO console,
Prometheus, Grafana and MLflow listen on `127.0.0.1`; reach them over an SSH tunnel:

```bash
ssh -L 9001:127.0.0.1:9001 -L 3000:127.0.0.1:3000 you@<server>
# MinIO console http://localhost:9001 · Grafana http://localhost:3000
```

## Single sign-on (optional)

If your organisation has an OpenID Connect provider (Entra ID, Keycloak, …), connect it
with the `OIDC_*` settings in `.env` ([ADR-0013](ADR/0013-oidc-sso.md)). Local accounts
keep working; SSO is never required.

## MLflow (optional)

Run tracking in MLflow is off by default ([ADR-0019](ADR/0019-optional-mlflow.md)).
To mirror runs into MLflow, set `MLFLOW_TRACKING_URI=http://mlflow:5000` in `.env`.
MLflow has no authentication and serves artifacts with the object store's root
credentials, so it only listens on `127.0.0.1`.
