# Backups and restore drills

[Türkçe](backup.tr.md)

A backup is only worth something if it restores. Run the drill (`make restore-drill`)
as often as you take backups.

## What is backed up

| Part | Where | In the backup | Note |
|---|---|---|---|
| Platform database | PostgreSQL, `public` schema | Yes | Users, projects, runs, evaluations, audit log |
| MLflow metadata | PostgreSQL, `mlflow` schema | Yes | Same dump |
| Datasets | MinIO bucket `datasets` | Yes | |
| Checkpoints, logs, reproduction bundles | MinIO bucket `artifacts` | Yes (default) | `--skip-checkpoints` leaves out weights; a promoted model is a checkpoint too |
| Exports | MinIO bucket `exports` | Yes | |
| Audio feature cache | MinIO bucket `cache` | No | Recomputed during training |
| Hugging Face model cache | Volume `akort_hf-cache` (or `<AKORT_DATA_DIR>/hf-cache`) | No | Downloaded again; refill it before running jobs on an offline install |
| Job queue | Valkey | No | Interrupted jobs show as `orphaned` and resume from their last checkpoint |
| **`SECRET_KEY`, `ENCRYPTION_KEY`, `MINIO_KMS_SECRET_KEY`** | `.env` | **No, on purpose** | See below. Objects are copied decrypted, so keep the backup disk encrypted |

### Why the keys are not in the backup

Secrets stored in the database (Hugging Face and Kaggle tokens, webhook secrets and
URLs, MFA secrets) are encrypted with a key derived from `ENCRYPTION_KEY`, or from
`SECRET_KEY` on older installs. A key stored next to the data it protects protects
nothing.

1. Keep the keys apart from the backups: in a password manager or your organisation's
   secret store.
2. The backup holds only the key fingerprints (`manifest.json`). A restore checks that one
   of `ENCRYPTION_KEY`, `ENCRYPTION_KEY_PREVIOUS` or `SECRET_KEY` in `.env` is the key
   that encrypted the backup's secrets.
3. If the key is lost, the data still comes back. Only the encrypted secrets cannot be
   read, and an admin enters them again. The restore stops unless you pass
   `--accept-key-mismatch`.
4. With object encryption (`MINIO_KMS_SECRET_KEY`), objects are copied decrypted, so the
   restore does not need that key. If the key of the live object store is lost, though,
   its objects can only come back from a backup.

## Taking a backup

```bash
make backup                    # into ./backups/<timestamp>
make backup dest=/mnt/backup   # onto another disk
```

The script:

1. dumps the database with `pg_dump -Fc` (platform and MLflow in one file) and records
   every table's row count from the same snapshot;
2. copies the buckets and compares the number of copied objects with the source; object
   metadata (content type, the platform's SHA-256) goes into `objects/.meta/<bucket>.jsonl`;
3. writes `manifest.json`: schema revision, git commit, the dump's SHA-256, key
   fingerprints, row and object counts.

The order matters: the database comes first, then the objects, so every object the
database mentions is in the copy. `backups/` is in `.gitignore`; move your backups to
encrypted storage.

Example schedule (every night at 02:30, keep 14 days):

```cron
30 2 * * * cd /opt/akort && scripts/backup.sh --dest /mnt/backup >> /var/log/akort-backup.log 2>&1
0 4 * * * find /mnt/backup -maxdepth 1 -type d -mtime +14 -exec rm -rf {} +
```

## Drill: proving the backup restores

```bash
make restore-drill b=backups/20260923T215435Z
```

The drill does not touch the running install. It starts an empty PostgreSQL and an empty
MinIO on a temporary network, restores the backup into them and checks that:

- the dump's SHA-256 matches the manifest (the backup is intact);
- the key fingerprint matches (the secrets can be decrypted);
- the schema revision is the same;
- every table's row count and every bucket's object count are the same.

It then removes the temporary containers and network and prints how long the restore
took. That is your measured recovery time. The drill runs `pg_restore --exit-on-error`,
because a restore that silently stops half way is exactly what a drill must catch.

The object copy uses `scripts/s3_mirror.py` inside the platform's own API image (boto3),
so it needs no extra image and works with any S3-compatible store. Credentials travel in
the environment, never on the command line. Build the API image first (`./run.sh` does
this).

## Restoring after a disaster

```bash
# 1. On macOS, stop the host workers (make worker-host).
# 2. Make sure .env has the key that took the backup.
scripts/restore.sh --yes backups/20260923T215435Z
```

The script checks the dump and the key fingerprint, stops the services that write (API,
workers, web, MLflow), drops and recreates the database and restores the dump. It then
makes the buckets equal to the backup (`--remove` also deletes objects written after the
backup), compares the row and object counts with the manifest and starts the services
again.

Afterwards:

- check that the services are healthy (`./run.sh --status`);
- check that the schema is at the expected revision
  (`./scripts/compose.sh exec api alembic current`; a newer code version migrates on
  start);
- look for `orphaned` jobs on the **Infrastructure** page.

## Version compatibility

A backup records its schema revision. Restoring into **newer** code works: the API
applies the newer migrations on start. Restoring into **older** code is not supported.
