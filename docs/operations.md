# Operations runbook

[Türkçe](operations.tr.md)

Akort runs on one machine, so a reboot, a power cut or a Docker restart affects every
service at once. This runbook covers those cases and the other problems you are most
likely to meet. Run the commands from the repository root, and send compose commands
through `./scripts/compose.sh` (for example `./scripts/compose.sh exec api bash`) so the
profile's compose files are included.

## Daily checks

```bash
./run.sh --status                          # service states
curl -s localhost:8000/health/ready | jq   # are the dependencies healthy?
```

The **Infrastructure** page shows the GPU model, VRAM, utilisation, temperature and
throttling, CPU, RAM, disk (checkpoint space separately), active jobs, queues and worker
heartbeats.

## The machine restarted or the power failed

1. Services come back by themselves (`restart: unless-stopped`).
2. On start, the API marks jobs whose heartbeat is stale as `orphaned`.
3. **Infrastructure** → **Disconnected jobs** → **Resume** continues a job from its last
   checkpoint.

To run the sweep by hand:

```bash
./scripts/compose.sh exec api python -m app.cli sweep-orphans
```

## The disk is full

Symptom: new jobs are refused with `disk_threshold_exceeded`. The default threshold is
85% (`DISK_USAGE_THRESHOLD_PERCENT`).

```bash
# What takes the space?
curl -s localhost:8000/api/v1/infrastructure -H "Authorization: Bearer $TOKEN" | jq .disk

# Collect checkpoints outside the retention policy now
./scripts/compose.sh exec -T worker-cpu python - <<'PY'
import asyncio
from app.workers.tasks import gc_checkpoints
print(asyncio.run(gc_checkpoints({})))
PY
```

For a lasting fix, lower the runs' `keep_last_n`, remove the protection from checkpoints
you no longer need, and delete old exports.

## Training runs out of memory

1. The platform halves the batch size and doubles gradient accumulation, so the effective
   batch stays the same, and queues the job once more as a new run. That run carries an
   `auto-downscaled` tag and shows what changed.
2. A second out-of-memory error fails the job for good.
3. The **VRAM usage over time** chart on the run page shows when the peak happened:
   - during `loading_model`: the model is too big; switch to 4-bit;
   - a slow climb during `training`: lower `max_seq_length` or the batch size;
   - a jump during `evaluating`: lower the evaluation batch size or the generation length.

## The GPU is not visible

```bash
nvidia-smi
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
./scripts/compose.sh logs worker-gpu | grep -i nvml
```

- `Driver/library version mismatch`: the driver was updated; reboot.
- `could not select device driver`: run `sudo nvidia-ctk runtime configure --runtime=docker`,
  then `sudo systemctl restart docker`.
- The driver and CUDA versions are empty on the **Infrastructure** page: the worker cannot
  read NVML. It must run with GPU access.

## The object store is unreachable

```bash
./scripts/compose.sh logs minio
./scripts/compose.sh logs api | grep -E "s3.bucket"
```

The API creates the buckets on start, in the background and with retries. Until that
succeeds, the log shows `s3.buckets_unavailable`. Download links are signed for
`S3_PUBLIC_ENDPOINT`, which the browser must be able to reach. When you connect from
another computer, set it to the machine's real address.

## The queue does not move

```bash
./scripts/compose.sh logs worker-gpu --tail=50
./scripts/compose.sh exec redis valkey-cli -a "$REDIS_PASSWORD" zcard arq:queue:gpu
```

- A worker runs but takes no job: its log must show that it connected to the queue. The
  usual cause is a wrong `REDIS_PASSWORD` in a host worker's environment.
- A job hangs in `preparing`: the dataset may not download. Read the worker log.
- On macOS, the host workers (`make worker-host`) must be running.

## Upgrading

```bash
git pull
./run.sh            # rebuilds the API and web images; migrations run on start
```

Rebuild the training images when `training/` has changed. Every migration has a
downgrade; if something goes wrong, run `./scripts/compose.sh exec api alembic downgrade -1`.

If your install still uses the name DaVinci (the project's name before its first public
release), follow [Upgrading from DaVinci](install.md#upgrading-from-davinci) in the
install guide.

## Rotating keys

There are two keys, and you rotate them independently:

- `SECRET_KEY` signs sessions (access, refresh, MFA) and job tokens, each kind with its
  own HKDF sub-key.
- `ENCRYPTION_KEY` encrypts the secrets stored in the database: Hugging Face tokens,
  webhook URLs and secrets, MFA secrets and recovery-code hashes.

### `SECRET_KEY`, without logging everyone out

1. In `.env`, put the new value in `SECRET_KEY` and the old one in `SECRET_KEY_PREVIOUS`.
2. Run `./run.sh`. Old sessions and the tokens of running jobs stay valid; new ones use
   the new key.
3. Once the refresh-token lifetime (`REFRESH_TOKEN_TTL_DAYS`) and your longest job have
   passed, empty `SECRET_KEY_PREVIOUS` and restart.

### `ENCRYPTION_KEY`, keeping stored secrets readable

1. Put the new value in `ENCRYPTION_KEY` and the old one in `ENCRYPTION_KEY_PREVIOUS`,
   then run `./run.sh`.
2. `make rotate-secrets` re-encrypts every stored secret with the new key and prints the
   counts. If a record cannot be read, it exits with 1 and changes nothing.
3. Empty `ENCRYPTION_KEY_PREVIOUS` and restart.

MFA recovery codes are stored as hashes and cannot be re-encrypted. They keep working
while the old key is listed, and move to the new key as users regenerate them. Once the
old key is removed, old codes stop working; users create new ones in
**Settings** → **Two-step verification** → **New recovery codes**.

## Image provenance, scanning and SBOMs

Every image carries the commit it was built from in the OCI label
`org.opencontainers.image.revision`, with `-dirty` added when the working tree had
uncommitted changes. Containers have no `.git`, so the reproduction bundle reads the
commit from this label:

```bash
docker inspect -f '{{ index .Config.Labels "org.opencontainers.image.revision" }}' akort/api:1
```

A job that ran on a platform image built from a dirty tree is marked *not reproducible*.

`make scan-images` runs Trivy, which exits with 1 on a fixable critical vulnerability,
and writes a CycloneDX SBOM (software bill of materials) per image into `sbom/`. By
default it scans the API and web images. Training images are large; add them when you
need them:

```bash
make scan-images SCAN_IMAGES="akort/api:1 akort/web:1 akort/training-llm-sft-lora:1"
```
