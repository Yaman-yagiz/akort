# ADR-0007: A host agent for measuring the real hardware

**Status:** Accepted · **Date:** 2026-09

## Context

The platform answers the user's question "which model can you train on this machine?".
If the answer is wrong, the user is set up for an OOM hours into a run. So the CPU / RAM /
disk / GPU values that feed the calculation must belong to the **real machine**.

The problem was measured: on this project's development machine the API container saw 8
cores, 4.8 GB RAM and 62.8 GB disk. The real machine has 18 cores, 48 GB RAM and 926 GB
disk. The gap is not a bug but a natural result of Docker Desktop's architecture on macOS
and Windows: the container runs in a separate Linux VM and cannot see the host hardware.
Even on Linux, the container sees cgroup limits, not host totals.

Silently showing a wrong value is worse than showing nothing.

## Decision

A three-tier measurement chain was chosen, and **every measurement carries its source**.

### 1. Host agent (`agent/host_agent.py`) — preferred

A small HTTP server that runs on the host, written with the standard library only.

- It listens on `127.0.0.1` and is not exposed outside.
- It requires Bearer authentication with `AKORT_AGENT_TOKEN`.
- It is **read-only**: no endpoint runs a command or writes a file. The API rule that a
  string coming from the user is never executed as a command (Section 0.2) applies here
  too.
- It reads NVIDIA GPU telemetry with `pynvml` and Apple GPU information with
  `system_profiler`.
- It **actually measures** memory bandwidth (STREAM-copy with numpy); it does not read it
  from a table.

### 2. Host mount (Linux only)

`infra/docker-compose.hostmetrics.yml` mounts the host's `/proc` and `/` directories
**read-only**; `psutil` reads host values through `PROCFS_PATH`. It needs no agent, but
it gives no GPU telemetry.

### 3. Reading inside the container — last resort

A value is still produced, but it is marked `source: container` and `trustworthy: false`,
and the interface shows a clear warning.

## Consequences

- Every measurement carries the `source` (`host-agent` / `host-mount` / `container` /
  `unknown`) and `trustworthy` fields. The interface shows an untrusted measurement with a
  badge and a warning.
- **No hardware profile is derived** from an untrusted measurement (`/hardware/detected`
  returns `null`). Instead of producing a made-up profile, the user is directed to start
  the agent.
- Unmeasured memory bandwidth stays `null`; in that case the tokens/s estimate is **not
  shown at all** (Section 0.2: made-up metrics are forbidden). For this reason the Apple
  M5 family profiles carry no bandwidth and explain why in a note.
- The agent is optional; if it is not running, the platform keeps working, only the
  measurement quality drops, and this is stated clearly.
