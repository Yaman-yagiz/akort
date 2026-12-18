"""Queue measurement, node backend and the bitsandbytes block.

Three bugs showed up together: a user started training on macOS with the
default configuration, the job was queued but the sidebar queue counter
stayed at 0, and training failed with `PackageNotFoundError: bitsandbytes`.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest
from app.compute.base import NodeInfo
from app.models.infra import ComputeNode
from app.services.nodes import apply_node_info
from app.services.training_jobs import _needs_bitsandbytes

# --- Queue key --------------------------------------------------------------


async def test_queue_length_uses_the_key_arq_actually_writes() -> None:
    """arq uses the queue NAME as the Redis key.

    The code looked for `arq:queue:gpu`; since such a key was never created
    the value ALWAYS came back as 0 - including the sidebar pulse, the dashboard
    counter and the Prometheus gauge.
    """
    from app.services.queue import QUEUE_GPU, get_redis, queue_length

    redis = await get_redis()
    await redis.delete(QUEUE_GPU)
    assert await queue_length(QUEUE_GPU) == 0

    await redis.zadd(QUEUE_GPU, {"is-1": 1.0, "is-2": 2.0})
    try:
        assert await queue_length(QUEUE_GPU) == 2
    finally:
        await redis.delete(QUEUE_GPU)


async def test_cron_entries_do_not_inflate_the_queue_count() -> None:
    """arq writes periodic tasks to the same sorted set.

    Counted with `zcard`, an empty queue would randomly show 1-2: the pulse and
    system status tasks enter and leave within seconds.
    """
    from app.services.queue import QUEUE_GPU, get_redis, queue_length

    redis = await get_redis()
    await redis.delete(QUEUE_GPU)
    await redis.zadd(
        QUEUE_GPU,
        {
            "cron:node_heartbeat:1789855650123": 1.0,
            "cron:publish_system_state:1789855660123": 2.0,
            "gercek-is": 3.0,
        },
    )
    try:
        assert await queue_length(QUEUE_GPU) == 1
    finally:
        await redis.delete(QUEUE_GPU)


async def test_running_job_is_not_counted_as_waiting() -> None:
    """arq also keeps the running job in the queue and deletes it when done.

    The "Queue" label means WAITING jobs; the running job is shown separately
    as `active_runs`. Adding the two would mean saying "1 in queue" even while
    a single job runs.
    """
    from app.services.queue import QUEUE_GPU, get_redis, queue_length

    redis = await get_redis()
    await redis.delete(QUEUE_GPU)
    await redis.zadd(QUEUE_GPU, {"kosan": 1.0, "bekleyen": 2.0})
    await redis.set("arq:in-progress:kosan", "1")
    try:
        assert await queue_length(QUEUE_GPU) == 1
    finally:
        await redis.delete(QUEUE_GPU, "arq:in-progress:kosan")


# --- Node backend -----------------------------------------------------------


def _node() -> ComputeNode:
    return ComputeNode(hostname="test", backend="cuda", unified_memory=False)


def test_provider_backend_is_persisted() -> None:
    """If the provider says MPS, the node must NOT STAY CUDA.

    Two separate code paths updated the node and both skipped the `backend`
    field; since the column default is 'cuda', an Apple Silicon machine
    showed up as CUDA.
    """
    node = _node()
    apply_node_info(
        node,
        NodeInfo(
            hostname="mac",
            gpu_model="Apple M5 Pro",
            gpu_count=1,
            vram_total_mb=49152,
            cpu_cores=12,
            ram_total_mb=49152,
            meta={"backend": "mps", "unified_memory": True, "platform": "macOS-26"},
        ),
    )
    assert node.backend == "mps"
    assert node.unified_memory is True
    assert node.platform == "macOS-26"


def test_providers_that_do_not_report_a_backend_keep_the_current_value() -> None:
    """`local-docker` and `mock` do not report a backend; the CUDA assumption is correct."""
    node = _node()
    apply_node_info(
        node,
        NodeInfo(
            hostname="x",
            gpu_model="RTX 4060",
            gpu_count=1,
            vram_total_mb=8188,
            cpu_cores=8,
            ram_total_mb=32000,
            meta={"docker": True},
        ),
    )
    assert node.backend == "cuda"


# --- bitsandbytes block -----------------------------------------------------


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ({"quantization": "4bit-nf4", "optim": "paged_adamw_8bit"}, ["quantization", "optim"]),
        ({"quantization": "8bit", "optim": "adamw_torch"}, ["quantization"]),
        ({"quantization": "none", "optim": "paged_adamw_8bit"}, ["optim"]),
        ({"quantization": "none", "optim": "adamw_8bit"}, ["optim"]),
        ({"quantization": "none", "optim": "adamw_torch"}, []),
        ({"quantization": "none", "optim": "adafactor"}, []),
    ],
)
def test_bitsandbytes_dependency_is_detected(config: dict[str, Any], expected: list[str]) -> None:
    """The template DEFAULT needs bitsandbytes; this should have been caught."""
    assert _needs_bitsandbytes(config) == expected


def test_template_default_requires_bitsandbytes() -> None:
    """The root of the complaint: the default configuration does not run without CUDA.

    This test is a reminder to review the block when the default changes.
    """
    from app.templates import get_template

    default = get_template("llm-sft-lora").config_model().model_dump()
    # 2026-10-09: the quantization default is `auto`; on a node without bitsandbytes
    # it resolves to `none` (preflight and `hardware_defaults`). The optimizer still
    # needs bitsandbytes; on that node it is switched to `adamw_torch`
    # (`test_training_defaults.py`).
    assert _needs_bitsandbytes(default) == ["optim"]


def test_the_host_llama_server_reaches_the_node_record() -> None:
    """The Mac host worker reports `llama-server`; if it is not written to the record
    a GGUF session is never offered. Live (2026-10-25, Mac): the key was dropped because
    it was not on the allow list, and the session form did not show llama.cpp."""
    from app.services.inference_engines import NODE_META_LLAMA_SERVER

    node = _node()
    info = NodeInfo(
        hostname="mac",
        gpu_model="Apple M5 Pro",
        gpu_count=1,
        vram_total_mb=49152,
        cpu_cores=12,
        ram_total_mb=49152,
        meta={"backend": "mps", NODE_META_LLAMA_SERVER: "/opt/homebrew/bin/llama-server"},
    )
    apply_node_info(node, info)
    assert node.meta_json[NODE_META_LLAMA_SERVER] == "/opt/homebrew/bin/llama-server"
    # When the binary is removed (None) the old path does not remain.
    apply_node_info(node, dataclasses.replace(info, meta={NODE_META_LLAMA_SERVER: None}))
    assert node.meta_json[NODE_META_LLAMA_SERVER] is None


def test_every_capability_a_provider_reports_is_persisted() -> None:
    """Keys that providers report and services read are on the allow list."""
    from app.services.inference_engines import NODE_META_IMAGES, NODE_META_LLAMA_SERVER
    from app.services.nodes import NODE_META_KEYS
    from app.services.training_backend import NODE_META_IMAGES as UNSLOTH_IMAGES

    for key in (NODE_META_IMAGES, NODE_META_LLAMA_SERVER, UNSLOTH_IMAGES):
        assert key in NODE_META_KEYS, key
