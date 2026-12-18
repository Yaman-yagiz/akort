# ADR-0018: Several GPUs: card selection within a machine, no pooling across machines

[Türkçe](0018-gpu-selection-within-a-machine.tr.md)

**Status:** Accepted · **Date:** 2026-10-15

## Context

Two scenarios came up: detecting several graphics cards and using them together when
needed, and running a job on a card you choose. A review showed that these are separate
questions.

- Within a machine. The job container got every card in the machine. The training script
  pinned the model to card 0 (`device_map={"": 0}`), and the memory ledger, telemetry and
  preflight all assumed a single card. On a two-card machine the second card stayed idle,
  and two jobs running at the same time landed on the same card and failed with
  out-of-memory errors.
- Across machines. The two Linux test machines
  ([test environments](../test-environments.md)), the DGX Spark and the RTX 4060
  workstation, were connected over Wi-Fi: 28 ms average and 88 ms worst-case latency,
  about 27 MB/s throughput. Their CPU architectures differ (arm64 GB10, x86_64), and the
  workstation has 15 GB of RAM. Data-parallel training synchronizes gradients at every
  step, which for a 1.5B model means hundreds of MB per step. Over this link two machines
  train more slowly than one.

## Decision

1. No pooling across machines.
   - Revisiting this would take a wired link of at least 10 GbE (preferably InfiniBand or
     RoCE), the same CPU architecture, Postgres, Redis and S3 on a shared network, and an
     install layer for remote workers.
   - For the DGX Spark the natural path is two Sparks connected with ConnectX-7 (see the
     roadmap in the [DGX Spark guide](../hardware/dgx-spark.md)).
2. Card selection within a machine (`services/gpu_devices.py`):
   - Inventory: the heartbeat (every 15 s) writes each card to
     `compute_nodes.meta_json["devices"]` (index, UUID, memory, current usage).
   - Request: training runs and inference sessions take a `device_index`; left empty, it
     means Automatic. Evaluation, export and RAG are placed automatically. A card that
     does not exist gets `gpu_device_unknown` in preflight.
   - Budget: the memory ledger keeps a separate budget for each card. An Automatic job
     goes to the emptiest card it fits on; a job that asks for a card waits for that
     card. While the ledger is off (one slot), an Automatic job goes to the card where
     sessions take the least memory. The session share and the preflight capacity are
     based on the chosen card's memory.
   - Container: it sees only its own card (`DeviceRequest(device_ids=[UUID])`, which is
     `cuda:0` inside). The training scripts do not change.
   - Telemetry: telemetry and peak memory are read from the job's card
     (`gpu_telemetry.device_index`).
3. Splitting one job across two cards (DDP, FSDP, vLLM tensor parallelism) is not offered
   in this version. These paths stay closed until they are verified on a two-card
   machine.

## Consequences

- On a single-card machine (the RTX 4060 workstation, the GB10 in the DGX Spark) the
  behaviour stays the same and the selector is not shown. The only difference is that
  the container gets its card by UUID. This was verified on both machines with Automatic
  and "GPU 0" training runs and a vLLM session.
- Multi-card behaviour is tested with a fake two-card NVML (24 GB and 12 GB). It should
  be verified on the first real two-card machine.
- Migration 0036 adds the `requested_device_index` and `device_index` fields to the
  `memory_reservations`, `training_jobs`, `training_runs`, `inference_sessions` and
  `gpu_telemetry` tables.
