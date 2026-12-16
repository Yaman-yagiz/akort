"""Kuyruk olcumu, dugum arka ucu ve bitsandbytes engeli.

Uc hata bir arada ortaya cikti: kullanici macOS'ta varsayilan
konfigurasyonla egitim baslatti, is kuyruga alindi ama kenar cubugundaki
kuyruk sayaci 0 kaldi ve egitim `PackageNotFoundError: bitsandbytes` ile
dustu.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest
from app.compute.base import NodeInfo
from app.models.infra import ComputeNode
from app.services.nodes import apply_node_info
from app.services.training_jobs import _needs_bitsandbytes

# --- Kuyruk anahtari --------------------------------------------------------


async def test_queue_length_uses_the_key_arq_actually_writes() -> None:
    """arq kuyruk ADINI Redis anahtari olarak kullanir.

    Kod `arq:queue:gpu` ariyordu; boyle bir anahtar hic olusmadigi icin
    deger HEP 0 doniyordu - kenar cubugu nabzi, pano sayaci ve Prometheus
    gauge'i dahil.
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
    """arq periyodik gorevleri ayni sorted set'e yazar.

    `zcard` ile sayilirsa bos bir kuyruk rastgele 1-2 gorunurdu: nabiz ve
    sistem durumu gorevleri saniyeler icinde girip cikiyor.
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
    """arq calisan isi de kuyrukta tutar, bitince siler.

    "Kuyruk" etiketi BEKLEYEN isi ifade eder; calisan is ayrica
    `active_runs` olarak gosteriliyor. Ikisini toplamak, tek is kosarken
    bile "kuyrukta 1 var" demek olurdu.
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


# --- Dugum arka ucu ---------------------------------------------------------


def _node() -> ComputeNode:
    return ComputeNode(hostname="test", backend="cuda", unified_memory=False)


def test_provider_backend_is_persisted() -> None:
    """Saglayici MPS diyorsa dugum CUDA olarak KALMAMALI.

    Iki ayri kod yolu dugumu guncelliyordu ve ikisi de `backend`
    alanini atliyordu; sutunun varsayilani 'cuda' oldugu icin Apple
    Silicon bir makine CUDA gorunuyordu.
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
    """`local-docker` ve `mock` arka ucu bildirmez; CUDA varsayimi dogru."""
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


# --- bitsandbytes engeli ----------------------------------------------------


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
    """Sablonun VARSAYILANI bitsandbytes ister; bu yakalanmaliydi."""
    assert _needs_bitsandbytes(config) == expected


def test_template_default_requires_bitsandbytes() -> None:
    """Sikayetin koku: varsayilan konfigurasyon CUDA'siz calismaz.

    Bu test, varsayilan degistiginde engeli gozden gecirmeyi hatirlatir.
    """
    from app.templates import get_template

    default = get_template("llm-sft-lora").config_model().model_dump()
    # 2026-10-09: quantization varsayilani `auto`; bitsandbytes'siz dugumde
    # `none`a cozulur (on kontrol ve `hardware_defaults`). Optimizer hala
    # bitsandbytes ister; o dugumde `adamw_torch`a cekilir
    # (`test_training_defaults.py`).
    assert _needs_bitsandbytes(default) == ["optim"]


def test_the_host_llama_server_reaches_the_node_record() -> None:
    """Mac host worker'i `llama-server`'i bildirir; kayda yazilmazsa GGUF oturumu
    hic sunulmaz. Canli (2026-10-25, Mac): anahtar izin listesinde olmadigi icin
    atiliyordu, oturum formu llama.cpp'yi gostermiyordu."""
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
    # Ikili kaldirilinca (None) eski yol kalmaz.
    apply_node_info(node, dataclasses.replace(info, meta={NODE_META_LLAMA_SERVER: None}))
    assert node.meta_json[NODE_META_LLAMA_SERVER] is None


def test_every_capability_a_provider_reports_is_persisted() -> None:
    """Saglayicilarin bildirdigi ve servislerin okudugu anahtarlar izin listesinde."""
    from app.services.inference_engines import NODE_META_IMAGES, NODE_META_LLAMA_SERVER
    from app.services.nodes import NODE_META_KEYS
    from app.services.training_backend import NODE_META_IMAGES as UNSLOTH_IMAGES

    for key in (NODE_META_IMAGES, NODE_META_LLAMA_SERVER, UNSLOTH_IMAGES):
        assert key in NODE_META_KEYS, key
