# ADR-0018: Several GPUs: card selection within a machine; no pooling across machines

**Status:** Accepted · **Date:** 2026-10-15

## Context

The user asked about two scenarios: detecting several graphics cards and using them
together when needed, and running a job on a selected card when not. A review showed that
these are two separate questions.

- **Within a machine.** The job container got all the cards in the machine. The training
  script pinned the model to card 0 (`device_map={"": 0}`). The memory ledger, telemetry
  and preflight also assumed a single card. On a two-card machine the second card stayed
  idle, and two jobs running at the same time landed on the same card and failed with
  OOM.
- **Across machines (Spark + Arch).** The two machines in the office are connected over
  Wi-Fi. Measurement: 28 ms average and 88 ms worst-case latency; ~27 MB/s throughput. The
  CPU architectures differ (arm64 GB10, x86 desktop). The desktop has 15 GB of RAM and is
  the user's daily machine. Data-parallel training syncs gradients at every step; for a
  1.5B model this means hundreds of MB per step. Over this link two machines train more
  slowly than one.

## Decision

1. **No pooling across machines.**
   - What it would take to revisit this: a wired link of at least 10 GbE (preferably
     InfiniBand/RoCE), the same architecture, Postgres/Redis/S3 over a shared network and
     an install layer for remote workers.
   - For the DGX Spark the natural path is two Sparks connected with ConnectX-7
     (docs/hardware/dgx-spark.md N4).
2. **Card selection within a machine** (`services/gpu_devices.py`):
   - **Inventory:** the heartbeat (15 s) writes each card to
     `compute_nodes.meta_json["devices"]` (index, UUID, memory, current usage).
   - **Request:** training and inference sessions take a `device_index`; if left empty,
     Automatic. Evaluation, export and RAG are placed automatically. A card that does not
     exist gets `gpu_device_unknown` in preflight.
   - **Budget:** the memory ledger keeps a separate budget for each card. An Automatic job
     goes to the emptiest of the cards it fits on; a job that asks for a card waits on that
     card. While the ledger is off (one slot), an Automatic job goes to the card where
     sessions take the least space. The session share and the preflight capacity are
     based on the card's memory.
   - **Container:** it sees only its own card (`DeviceRequest(device_ids=[UUID])`;
     `cuda:0` inside). The training scripts do not change.
   - **Telemetry:** telemetry and peak memory are read from the job's card
     (`gpu_telemetry.device_index`).
3. **Splitting one job across two cards (DDP/FSDP, vLLM tensor parallelism) is not
   offered in this version.** These paths will not be opened until they are verified on a
   two-card machine.

## Consequences

- On a single-card machine (Arch RTX 4060, Spark GB10) the behaviour stays the same; the
  selector is not shown. The only difference is that the container gets the card by
  UUID. This was verified live on both machines: Automatic and "GPU 0" training runs and a
  vLLM session.
- Multi-card behaviour is tested with a fake two-card NVML (24 GB + 12 GB). Live
  verification should be done on the first real two-card machine.
- Migration 0036: the `requested_device_index` / `device_index` fields; they are added to
  the `memory_reservations`, `training_jobs`, `training_runs`, `inference_sessions` and
  `gpu_telemetry` tables.
