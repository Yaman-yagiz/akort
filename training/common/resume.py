"""Checkpoint'ten devam (resume) sozlesmesi - TUM sablonlar icin tek yer.

`supports_resume=True` ilan eden bir sablonda "Devam ettir", egitim
DURUMUNUN (agirliklar, optimizer, zamanlayici, adim sayaci, RNG) geri
yuklenmesi demektir. Canli yasandi (BUG-training-16): `llm-orpo-lora`,
`embedding-finetune`, `audio-classification` ve `asr-whisper-lora`
betikleri `resume_from_checkpoint` alanini HIC okumuyordu; step-2
checkpoint'inden "devam eden" ORPO kosusunun loss adimlari [1, 2, 3, 4]
idi - devam sessizce sifirdan yeniden egitime donusuyordu.

Digerleri okuyordu ama indirme bos donerse YINE sessizce sifirdan
basliyordu. Bu modul iki kurali birden uygular:

  1. Devam istendiyse checkpoint indirilir ve Trainer'a verilir.
  2. Indirilemiyorsa ya da bir Trainer checkpoint'i degilse egitim
     DURUR ve nedeni soylenir: "devam" diye sifirdan egitmek, kullanicinin
     sectigi sey degildir.

Sozlesme statik testle korunur: `supports_resume=True` olan her sablonun
betigi `prepare_resume` cagirir ve sonucu `trainer.train(
resume_from_checkpoint=...)`a verir
(`backend/tests/test_template_script_contract.py`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from common.reporter import OUTPUT_DIR, Reporter, download_prefix

TRAINER_STATE = "trainer_state.json"


class ResumeUnavailable(RuntimeError):
    """Devam istendi ama checkpoint kullanilamiyor."""


def _state_file(root: Path) -> Path | None:
    direct = root / TRAINER_STATE
    if direct.is_file():
        return direct
    return next(iter(sorted(root.rglob(TRAINER_STATE))), None)


def prepare_resume(spec: dict[str, Any], reporter: Reporter) -> str | None:
    """Devam checkpoint'ini indirir; Trainer'a verilecek yerel yolu dondurur.

    Devam istenmediyse None. Istendiyse ve kullanilamiyorsa
    `ResumeUnavailable` - asla sessizce None.
    """
    prefix = spec.get("resume_from_checkpoint")
    if not prefix:
        return None
    local = OUTPUT_DIR / "resume"
    downloaded = download_prefix(str(prefix), local)
    if not downloaded:
        raise ResumeUnavailable(
            f"Devam checkpoint'i indirilemedi ya da bos: {prefix}. Egitim "
            "durduruldu - sifirdan baslamak 'devam' degil, yeni bir egitimdir."
        )
    state_file = _state_file(local)
    if state_file is None:
        raise ResumeUnavailable(
            f"{prefix} bir egitim checkpoint'i degil ({TRAINER_STATE} yok); "
            "optimizer ve adim sayaci geri yuklenemez."
        )
    try:
        state = json.loads(state_file.read_text(encoding="utf-8"))
        step = int(state.get("global_step") or 0)
    except (ValueError, TypeError) as exc:
        raise ResumeUnavailable(f"{TRAINER_STATE} okunamadi: {exc}") from exc
    reporter.log(
        f"Checkpoint'ten devam ediliyor: adim {step} ({downloaded} dosya). "
        "Optimizer, zamanlayici ve adim sayaci geri yukleniyor."
    )
    return str(state_file.parent)
