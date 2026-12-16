"""Olculmus VRAM tepe kayitlari ve profilin KENDINI ZEHIRLEMESI.

Bulunan gercek hata: ses, ASR ve gorsel sablonlarinin konfigurasyonunda
`max_seq_length` alani YOKTUR. Kosu bitince olculen tepe VRAM profile
yazilirken `"seq": None` kaydediliyordu. Sonraki on-ucusta tahminci
`int(m.get("seq", seq_len))` cagiriyor; anahtar VARSA `.get` varsayilana
DUSMEZ ve `int(None)` bir TypeError'dir.

Sonuc: bir modeli ses veya gorsel sablonuyla BIR KEZ egitmek, o model
icin on-ucusu kalici olarak 500'e dusuruyordu. whisper-small gercekten
bu duruma dusmustu ve ASR egitimi API'den baslatilamiyordu.
"""

from __future__ import annotations

import inspect

import pytest
from app.services.vram import ModelShape, estimate_vram

WHISPER = ModelShape(
    param_count=244_000_000,
    hidden_size=768,
    num_layers=12,
    vocab_size=51865,
    num_attention_heads=12,
    num_key_value_heads=None,
    context_length=448,
)


def _estimate(profile: dict, **overrides):
    kwargs = {
        "shape": WHISPER,
        "quantization": "none",
        "lora_r": 8,
        "target_modules": ["q_proj", "v_proj"],
        "batch_size": 1,
        "seq_len": 448,
        "gradient_checkpointing": True,
        "optim": "adamw_torch",
        "capacity_mb": 8188,
        "profile": profile,
    }
    kwargs.update(overrides)
    return estimate_vram(**kwargs)


BASE_PROFILE = {"overhead_mb": 800, "safety_factor": 1.15, "bytes_per_param": {"none": 2.0}}


def test_a_null_seq_measurement_does_not_crash_the_estimator() -> None:
    """Hatanin kendisi: whisper-small profilinin gercek hali."""
    profile = {
        **BASE_PROFILE,
        "measured_peaks": [
            {"seq": 448, "batch": 4, "peak_mb": 4800, "quantization": "none"},
            {"seq": None, "batch": 1, "peak_mb": 1042, "quantization": "none"},
        ],
    }
    result = _estimate(profile)
    assert result.total_mb > 0


def test_a_null_batch_measurement_does_not_crash_either() -> None:
    """Ayni kusurun ikiz alani; biri duzeltilip digeri unutulmamali."""
    profile = {
        **BASE_PROFILE,
        "measured_peaks": [{"seq": 448, "batch": None, "peak_mb": 1042, "quantization": "none"}],
    }
    assert _estimate(profile).total_mb > 0


def test_a_measurement_missing_the_key_entirely_is_fine() -> None:
    """Duzeltmeden sonra yazici alani HIC yazmiyor; okuyucu bunu kaldirmali."""
    profile = {
        **BASE_PROFILE,
        "measured_peaks": [{"peak_mb": 1042, "quantization": "none", "run_id": "x"}],
    }
    assert _estimate(profile).total_mb > 0


def test_calibration_still_uses_a_usable_measurement() -> None:
    """Dayaniklilik olcumu ETKISIZLESTIRMEMELI: kalibrasyon calismali."""
    calibrated = _estimate(
        {
            **BASE_PROFILE,
            "measured_peaks": [{"seq": 448, "batch": 1, "peak_mb": 4800, "quantization": "none"}],
        }
    )
    plain = _estimate({**BASE_PROFILE, "measured_peaks": []})
    assert calibrated.method == "calibrated"
    assert calibrated.total_mb != plain.total_mb


def test_the_nearest_measurement_wins() -> None:
    """Bozuk kayit, gecerli olanin secilmesini engellememeli."""
    profile = {
        **BASE_PROFILE,
        "measured_peaks": [
            {"seq": None, "batch": None, "peak_mb": 9999, "quantization": "none"},
            {"seq": 448, "batch": 1, "peak_mb": 4800, "quantization": "none"},
        ],
    }
    result = _estimate(profile)
    assert result.method == "calibrated"
    assert (result.calibrated_from or {}).get("peak_mb") == 4800


def test_the_writer_never_stores_a_null_dimension() -> None:
    """Sozlesmenin yazan ucu.

    Okuyucuyu dayanikli yapmak yetmez: yazici olculmeyen bir boyutu
    `None` olarak KAYDETMEMELIDIR, yoksa profil her kosuda biraz daha
    anlamsizlasir.
    """
    from app.workers import runner

    source = inspect.getsource(runner._write_back_vram_profile)
    assert '"seq": config.get("max_seq_length")' not in source
    assert "isinstance(value, int)" in source


@pytest.mark.parametrize("quantization", ["none", "4bit-nf4", "8bit"])
def test_every_quantization_path_survives_a_poisoned_profile(quantization: str) -> None:
    """Cokme yalnizca quantization ESLESINCE oluyordu; hepsi denenir."""
    profile = {
        "overhead_mb": 800,
        "safety_factor": 1.15,
        "bytes_per_param": {"none": 2.0, "4bit-nf4": 0.55, "8bit": 1.05},
        "measured_peaks": [
            {"seq": None, "batch": 1, "peak_mb": 1042, "quantization": q}
            for q in ("none", "4bit-nf4", "8bit")
        ],
    }
    assert _estimate(profile, quantization=quantization).total_mb > 0


# --- Yazicinin tekillestirme mantigi --------------------------------------


def _write_entry(config: dict, peak_mb: int, existing: list[dict]) -> list[dict]:
    """`_write_back_vram_profile`in saf cekirdegini taklit eder.

    Gercek fonksiyon DB'ye baglidir; burada yalnizca imza/tekillestirme
    mantigi sinanir - KeyError'in ciktigi yer tam olarak orasiydi.
    """
    entry: dict = {"quantization": config.get("quantization", "none"), "peak_mb": peak_mb}
    for field, key in (("max_seq_length", "seq"), ("per_device_batch_size", "batch")):
        value = config.get(field)
        if isinstance(value, int) and not isinstance(value, bool):
            entry[key] = value
    signature = (entry["quantization"], entry.get("seq"), entry.get("batch"))
    kept = [
        m for m in existing if (m.get("quantization"), m.get("seq"), m.get("batch")) != signature
    ]
    return [*kept, entry]


def test_an_entry_without_seq_does_not_raise_on_deduplication() -> None:
    """ASR konfigurasyonunda `max_seq_length` yoktur.

    Ilk duzeltme alani kayittan cikardi ama tekillestirme hala
    `entry["seq"]` okuyordu -> KeyError. Hata tum kosu gorevini
    dusuruyordu: egitim basariyla bitmisken job hic `completed`
    olmuyor, 90 saniye sonra orphan supurucusu yakaliyor ve
    kullaniciya "Worker heartbeat'i kesildi" deniyordu.
    """
    result = _write_entry({"quantization": "none", "per_device_batch_size": 1}, 1042, [])
    assert result == [{"quantization": "none", "peak_mb": 1042, "batch": 1}]
    assert "seq" not in result[0]


def test_the_same_shape_replaces_the_older_measurement() -> None:
    existing = [{"quantization": "none", "seq": 512, "batch": 2, "peak_mb": 1000}]
    result = _write_entry(
        {"quantization": "none", "max_seq_length": 512, "per_device_batch_size": 2},
        2000,
        existing,
    )
    assert len(result) == 1
    assert result[0]["peak_mb"] == 2000


def test_a_different_shape_is_kept_alongside() -> None:
    existing = [{"quantization": "none", "seq": 512, "batch": 2, "peak_mb": 1000}]
    result = _write_entry(
        {"quantization": "none", "max_seq_length": 256, "per_device_batch_size": 2},
        2000,
        existing,
    )
    assert len(result) == 2


def test_two_dimensionless_runs_of_the_same_model_collapse() -> None:
    """Ses kosulari boyut tasimaz; her kosu yeni satir eklememeli."""
    first = _write_entry({"quantization": "none", "per_device_batch_size": 1}, 1000, [])
    second = _write_entry({"quantization": "none", "per_device_batch_size": 1}, 1300, first)
    assert len(second) == 1
    assert second[0]["peak_mb"] == 1300
