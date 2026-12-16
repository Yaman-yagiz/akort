"""Donanim / kapasite API testleri (istek 2, 5, 6).

Kullanicinin gordugu soru: "elimdeki makinede hangi modeli egitebilirim?"
Bu uclar, Hugging Face'teki benzer hesaplayicilarin yaptigini yapar; fark,
sayilarin gercek bir olcume ve sabitlenmis bir formule dayanmasidir.
"""

from __future__ import annotations

from typing import Any


async def post(client: Any, headers: dict[str, str], path: str, payload: dict[str, Any]) -> Any:
    return await client.post(f"/api/v1{path}", json=payload, headers=headers)


async def test_profiles_require_authentication(client: Any) -> None:
    response = await client.get("/api/v1/hardware/profiles")
    assert response.status_code == 401


async def test_profiles_include_the_reference_gpu(
    client: Any, researcher_headers: dict[str, str]
) -> None:
    response = await client.get("/api/v1/hardware/profiles", headers=researcher_headers)
    assert response.status_code == 200
    profiles = response.json()
    by_key = {p["key"]: p for p in profiles}
    assert "rtx-4060-8gb" in by_key
    # Hicbir urun "hedef donanim" olarak ayricalikli degildir; yalnizca
    # olcum yapilamadiginda kullanilan yedek isaretlidir.
    assert by_key["rtx-4060-8gb"]["is_fallback"] is False
    assert by_key["fallback-8gb"]["is_fallback"] is True
    # CUDA, MPS ve CPU'nun tamami temsil edilir.
    assert {p["backend"] for p in profiles} >= {"cuda", "mps", "cpu"}


async def test_profile_notes_carry_codes_for_the_interface(
    client: Any, researcher_headers: dict[str, str]
) -> None:
    """Notlar ASCII Turkce metindi; arayuz onlari koddan kendi dilinde kurar.

    `notes` eski istemciler icin aynen kalir; `note_items` ayni notlari ayni
    sirayla kod ve sayilarla tasir (yanit semasi alani suzmemeli).
    """
    response = await client.get("/api/v1/hardware/profiles", headers=researcher_headers)
    by_key = {p["key"]: p for p in response.json()}
    fallback = by_key["fallback-8gb"]
    assert fallback["notes"] == [item["message"] for item in fallback["note_items"]]
    assert fallback["note_items"][0]["code"] == "fallback_assumed"
    assert fallback["note_items"][0]["detail"] == {"assumed_memory_gb": 8}
    apple = next(p for p in by_key.values() if p["backend"] == "mps")
    assert "mps_no_bitsandbytes" in {item["code"] for item in apple["note_items"]}


async def test_profiles_never_leak_secrets(client: Any, researcher_headers: dict[str, str]) -> None:
    """Bolum 0.2: hicbir yanitta sir yer almaz."""
    response = await client.get("/api/v1/hardware/profiles", headers=researcher_headers)
    body = response.text.lower()
    for marker in ("secret", "password", "access_key", "hf_token", "authorization"):
        assert marker not in body


async def test_training_catalog_can_be_filtered_by_backend(
    client: Any, researcher_headers: dict[str, str]
) -> None:
    response = await client.get(
        "/api/v1/hardware/quantizations/training?backend=mps", headers=researcher_headers
    )
    assert response.status_code == 200
    keys = {row["key"] for row in response.json()}
    assert "4bit-nf4" not in keys, "MPS'te bitsandbytes yok"
    assert "none-bf16" in keys


async def test_export_catalog_lists_the_full_gguf_ladder(
    client: Any, researcher_headers: dict[str, str]
) -> None:
    response = await client.get(
        "/api/v1/hardware/quantizations/export?target=gguf", headers=researcher_headers
    )
    assert response.status_code == 200
    keys = {row["key"] for row in response.json()}
    assert {"Q2_K", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0", "F16"} <= keys


async def test_host_metrics_report_their_source(
    client: Any, researcher_headers: dict[str, str]
) -> None:
    """Her olcum nereden geldigini soyler; kullanici guvenip guvenmeyecegini bilir."""
    response = await client.get("/api/v1/hardware/metrics", headers=researcher_headers)
    assert response.status_code == 200
    body = response.json()
    assert body["source"] in {"host-agent", "host-mount", "container", "unknown"}
    assert isinstance(body["trustworthy"], bool)
    assert body["source_description"]


async def test_capacity_for_the_reference_gpu(
    client: Any, researcher_headers: dict[str, str]
) -> None:
    response = await post(
        client,
        researcher_headers,
        "/hardware/capacity",
        {
            "hardware_profile": "rtx-4060-8gb",
            "param_count": 1_540_000_000,
            "hidden_size": 1536,
            "num_layers": 28,
            "vocab_size": 151936,
            "num_attention_heads": 12,
            "num_key_value_heads": 2,
            "quantization": "4bit-nf4",
            "max_seq_length": 1024,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["hardware"]["key"] == "rtx-4060-8gb"
    assert body["training"]["feasible"] is True
    assert body["training"]["zone"] == "green"
    assert body["recommended_config"]["quantization"]
    assert len(body["quantization_matrix"]) >= 8


async def test_capacity_on_apple_blocks_bitsandbytes(
    client: Any, researcher_headers: dict[str, str]
) -> None:
    response = await post(
        client,
        researcher_headers,
        "/hardware/capacity",
        {
            "hardware_profile": "apple-m4-pro-48gb",
            "param_count": 7_250_000_000,
            "quantization": "4bit-nf4",
            "max_seq_length": 1024,
        },
    )
    assert response.status_code == 200
    body = response.json()
    codes = {blocker["code"] for blocker in body["training"]["blockers"]}
    assert "bitsandbytes_unavailable" in codes
    assert body["training"]["feasible"] is False
    # Yine de calisan bir oneri sunulur.
    assert body["recommended_config"]["quantization"].startswith("none-")


async def test_capacity_accepts_a_custom_machine(
    client: Any, researcher_headers: dict[str, str]
) -> None:
    response = await post(
        client,
        researcher_headers,
        "/hardware/capacity",
        {
            "custom_hardware": {
                "name": "Kendi kartim",
                "backend": "cuda",
                "accelerator_memory_mb": 24_576,
                "system_ram_mb": 65_536,
                "cpu_cores": 16,
                "memory_bandwidth_gbps": 1008.0,
            },
            "param_count": 7_250_000_000,
            "quantization": "4bit-nf4",
            "max_seq_length": 2048,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["hardware"]["key"] == "custom"
    assert body["hardware"]["accelerator_memory_mb"] == 24_576
    assert body["training"]["feasible"] is True


async def test_capacity_requires_a_model_shape(
    client: Any, researcher_headers: dict[str, str]
) -> None:
    response = await post(
        client, researcher_headers, "/hardware/capacity", {"hardware_profile": "rtx-4060-8gb"}
    )
    assert response.status_code == 422
    assert response.json()["code"] == "model_shape_required"


async def test_unknown_profile_is_rejected(client: Any, researcher_headers: dict[str, str]) -> None:
    response = await post(
        client,
        researcher_headers,
        "/hardware/capacity",
        {"hardware_profile": "rtx-9999-256gb", "param_count": 1_000_000_000},
    )
    assert response.status_code == 404
    assert response.json()["code"] == "unknown_hardware_profile"


async def test_compatibility_matrix_covers_the_catalog(
    client: Any, researcher_headers: dict[str, str]
) -> None:
    response = await post(
        client,
        researcher_headers,
        "/hardware/compatibility",
        {"hardware_profile": "rtx-4060-8gb", "param_count": 1_000_000_000},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["rows"], "Katalog bos olmamali"
    assert body["trainable_count"] <= len(body["rows"])
    row = body["rows"][0]
    assert {"trainable", "inferable", "training_zone", "best_training_quantization"} <= set(row)


async def test_compatibility_differs_between_machines(
    client: Any, researcher_headers: dict[str, str]
) -> None:
    """Hesaplayicinin tum anlami bu: donanim degisince cevap degisir."""
    payload = {"param_count": 1_000_000_000}
    small = await post(
        client,
        researcher_headers,
        "/hardware/compatibility",
        {**payload, "hardware_profile": "apple-m1-8gb"},
    )
    large = await post(
        client,
        researcher_headers,
        "/hardware/compatibility",
        {**payload, "hardware_profile": "apple-m4-max-128gb"},
    )
    assert small.status_code == large.status_code == 200
    assert large.json()["trainable_count"] >= small.json()["trainable_count"]


def test_verification_rule_is_a_single_definition() -> None:
    """ "Bu GPU'da dogrulandi" tek kuralla kurulur: olcum GPU'su == aktif GPU."""
    from app.services.hardware import verified_on_active_gpu

    assert verified_on_active_gpu("NVIDIA GeForce RTX 4060", "NVIDIA GeForce RTX 4060")
    assert verified_on_active_gpu(" NVIDIA GeForce RTX 4060 ", "NVIDIA GeForce RTX 4060")
    # Baska makinedeki olcum, olcum yok ve olculemeyen makine: iddia yok.
    assert not verified_on_active_gpu("NVIDIA GeForce RTX 4060", "Apple M5 Pro")
    assert not verified_on_active_gpu(None, "Apple M5 Pro")
    assert not verified_on_active_gpu("", "Apple M5 Pro")
    assert not verified_on_active_gpu("NVIDIA GeForce RTX 4060", None)


async def test_compatibility_matrix_computes_verification_for_this_machine(
    client: Any, researcher_headers: dict[str, str], monkeypatch: Any
) -> None:
    """Uyumluluk matrisi saklanan bayragi degil, liste API'siyle ayni hesabi dondurur.

    Gercek sikayet: Apple M5 Pro'da taban model listesi "dogrulanmis model
    yok" derken Donanim ekranindaki matris RTX 4060 olcumlerini "bu GPU'da
    dogrulandi" diye isaretliyordu.
    """
    from app.core.config import settings
    from app.seed.models_catalog import CATALOG_MEASUREMENT_GPU

    payload = {"hardware_profile": "rtx-4060-8gb", "param_count": 1_000_000_000}

    monkeypatch.setattr(settings, "gpu_name", "Apple M5 Pro")
    rows = (await post(client, researcher_headers, "/hardware/compatibility", payload)).json()[
        "rows"
    ]
    assert rows
    assert not any(row["is_verified_on_this_gpu"] for row in rows)
    listed = (
        await client.get("/api/v1/base-models?verified_only=true", headers=researcher_headers)
    ).json()
    assert listed["total"] == 0

    monkeypatch.setattr(settings, "gpu_name", CATALOG_MEASUREMENT_GPU)
    rows = (await post(client, researcher_headers, "/hardware/compatibility", payload)).json()[
        "rows"
    ]
    matrix_verified = {row["key"] for row in rows if row["is_verified_on_this_gpu"]}
    listed = (
        await client.get(
            "/api/v1/base-models?verified_only=true&limit=200", headers=researcher_headers
        )
    ).json()
    # Iki ekran ayni modelleri dogrulanmis sayar.
    assert matrix_verified
    assert matrix_verified == {item["key"] for item in listed["items"]}


async def test_viewer_can_read_capacity(client: Any, viewer_headers: dict[str, str]) -> None:
    """Hesaplayici salt okunur bir aractir; viewer da kullanabilir."""
    response = await post(
        client,
        viewer_headers,
        "/hardware/capacity",
        {"hardware_profile": "rtx-4060-8gb", "param_count": 1_000_000_000},
    )
    assert response.status_code == 200


# --- Metrik yansitma --------------------------------------------------------


async def test_worker_only_counters_are_mirrored_for_prometheus(
    client: Any, admin_headers: dict[str, str]
) -> None:
    """Job sayilari ve sureleri `/metrics` uzerinden gorunmeli.

    Gercek sorun: `akort_jobs_total` ve `akort_job_duration_seconds` yalnizca
    WORKER surecinde artiyordu; Prometheus ise sadece API'yi topluyor.
    Grafana panosundaki "Job sonuclari" ve "Job suresi p90" panelleri
    kalici olarak bostu. Ayni bilgi artik veritabanindan turetilir.
    """
    body = (await client.get("/metrics")).text

    assert "akort_jobs_by_outcome" in body
    assert "akort_job_duration_p90_seconds" in body


async def test_dashboard_panels_query_metrics_that_the_api_exposes() -> None:
    """Pano sorgulari ile yayinlanan metrik adlari ayrisamaz."""
    import json
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    dashboard = json.loads(
        (root / "infra/grafana/provisioning/dashboards/akort-overview.json").read_text()
    )
    exposed = set(
        re.findall(r"^(mtp_\w+) = ", (root / "backend/app/core/metrics.py").read_text(), re.M)
    )
    # Degisken adlari degil, metrik adlari karsilastirilir.
    declared = set(re.findall(r'"(mtp_\w+)"', (root / "backend/app/core/metrics.py").read_text()))

    used: set[str] = set()
    for panel in dashboard.get("panels", []):
        for target in panel.get("targets", []):
            used.update(re.findall(r"\bmtp_\w+", target.get("expr", "")))

    # Histogram/counter turevleri (_bucket, _total) taban ada indirgenir.
    normalised = {
        name.removesuffix("_bucket").removesuffix("_sum").removesuffix("_count") for name in used
    }
    unknown = normalised - declared - exposed
    assert not unknown, f"panoda tanimsiz metrik: {sorted(unknown)}"
