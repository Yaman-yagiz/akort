# ADR-0007: A host agent measures the real hardware

[Türkçe](0007-host-hardware-agent.tr.md)

**Status:** Accepted · **Date:** 2026-09

## Context

Akort answers the question "which model can I train on this machine?". A wrong answer
sets the user up for an out-of-memory error hours into a run, so the CPU, RAM, disk and
GPU values behind the calculation must come from the real machine.

The gap was measured. On the MacBook Pro used for development
([test environments](../test-environments.md)), the API container saw 8 cores, 4.8 GB of
RAM and 62.8 GB of disk; the machine has 18 cores, 48 GB of RAM and 926 GB of disk. This
is not a bug but how Docker Desktop works on macOS and Windows: containers run in a
separate Linux VM and cannot see the host hardware. Even on Linux a container sees cgroup
limits, not the host totals.

Silently showing a wrong value is worse than showing nothing.

## Decision

Measurements come from a chain of three sources, in order of preference, and every
measurement records which source it came from.

### 1. Host agent (`agent/host_agent.py`), preferred

A small HTTP server that runs on the host. The server itself comes from the Python
standard library; it needs `psutil`, and uses `pynvml` and numpy when they are installed.

- It listens on `127.0.0.1` and is not exposed outside the machine.
- It requires Bearer authentication with `AKORT_AGENT_TOKEN`.
- It is read-only: no endpoint runs a command or writes a file. The project rule that the
  API never executes a string it receives
  ([ground rules](../../CONTRIBUTING.md#ground-rules)) applies here too.
- It reads NVIDIA GPU telemetry with `pynvml` and Apple GPU information with
  `system_profiler`.
- It measures memory bandwidth (a STREAM-style copy with numpy) instead of looking it up
  in a table.

### 2. Host mount (Linux only)

`infra/docker-compose.hostmetrics.yml` mounts the host's `/proc` and `/` read-only, and
`psutil` reads host values through `PROCFS_PATH`. No agent is needed, but there is no GPU
telemetry.

### 3. Reading inside the container, last resort

A value is still produced, but it is marked `source: container` and `trustworthy: false`,
and the interface shows a clear warning.

## Consequences

- Every measurement carries the fields `source` (`host-agent`, `host-mount`, `container`
  or `unknown`) and `trustworthy`. The interface marks an untrusted measurement with a
  badge and a warning.
- No hardware profile is derived from an untrusted measurement: `/hardware/detected`
  returns `null`, and instead of a made-up profile the user is asked to start the agent.
- Memory bandwidth that was not measured stays `null`, and then the tokens/s estimate is
  not shown at all, because Akort does not show numbers it did not measure. For the same
  reason the Apple M5 family profiles carry no bandwidth, and a note explains why.
- The agent is optional. Without it the platform keeps working, the measurements are less
  reliable, and the interface says so.
