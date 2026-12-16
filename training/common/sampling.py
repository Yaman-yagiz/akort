"""Periyodik uretim ornekleme (Bolum 7.3c).

Bu kod `llm_sft_lora/train.py` icinde yasiyordu. `llm-orpo-lora` sablonu
`supports_generation_samples=True` ILAN EDIYOR ama ne konfigurasyonunda
`sample_prompts` alani vardi ne de betiginde ornekleme kodu: "Uretim
ornekleri" sekmesi o sablonda KALICI OLARAK bostu. Vaat edilen ama
verilmeyen bir ozellik, hic olmayan bir ozellikten kotudur - kullanici
onu bekler ve boslugu kendi hatasi sanir.

Kodu kopyalamak yerine ortak module tasindi: ayni sozlesmeyi iki yerde
tutmak bu projede defalarca ayrisma uretti.
"""

from __future__ import annotations

import contextlib
import json
from typing import Any

import torch

from common import training_backend
from common.reporter import OUTPUT_DIR, Reporter, upload_file


def capture_rng_state() -> dict[str, Any]:
    """Uretim oncesi rastgelelik durumunu saklar (bkz. `sample`)."""
    states: dict[str, Any] = {"cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        states["cuda"] = torch.cuda.get_rng_state_all()
    mps = getattr(torch, "mps", None)
    if mps is not None and torch.backends.mps.is_available():
        with contextlib.suppress(Exception):
            states["mps"] = mps.get_rng_state()
    return states


def restore_rng_state(states: dict[str, Any]) -> None:
    torch.set_rng_state(states["cpu"])
    if "cuda" in states:
        torch.cuda.set_rng_state_all(states["cuda"])
    if "mps" in states:
        with contextlib.suppress(Exception):
            torch.mps.set_rng_state(states["mps"])


def build_sampler(reporter: Reporter, config: dict[str, Any], artifact_prefix: str) -> Any:
    """Periyodik uretim ornekleme (Bolum 7.3c)."""
    prompts = list(config.get("sample_prompts") or [])
    max_new_tokens = int(config.get("sample_max_new_tokens", 128))
    temperature = float(config.get("sample_temperature", 0.7))
    system_prompt = config.get("system_prompt")

    def sample(step: int, model: Any, tokenizer: Any) -> None:
        if model is None or tokenizer is None or not prompts:
            return
        model.eval()
        records: list[dict[str, Any]] = []
        # Ornekleme RNG akisini TUKETMEMELI. `do_sample=True` ile uretim
        # rastgele sayi ceker; durum geri yuklenmezse sonraki adimlarin
        # dropout cekimleri kayar ve ayni seed'le iki kosu farkli loss
        # verir. Platform "ayni seed, ayni sonuc" sozu veriyor (repro
        # paketi, run.seed); olcum araci bu sozu bozamaz.
        rng_states = capture_rng_state()
        # Unsloth modeli uretimden once cikarim kipine alinir, sonra geri doner.
        with torch.no_grad(), training_backend.generation(model):
            for prompt in prompts:
                messages = []
                if system_prompt:
                    messages.append({"role": "system", "content": system_prompt})
                messages.append({"role": "user", "content": prompt})
                text = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                inputs = tokenizer(text, return_tensors="pt").to(model.device)
                generated = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=temperature > 0,
                    temperature=max(temperature, 1e-5),
                    pad_token_id=tokenizer.pad_token_id,
                )
                completion = tokenizer.decode(
                    generated[0][inputs["input_ids"].shape[1] :],
                    skip_special_tokens=True,
                )
                records.append({"step": step, "prompt": prompt, "output": completion})
        restore_rng_state(rng_states)
        model.train()

        local = OUTPUT_DIR / "samples" / f"step-{step}.jsonl"
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
            encoding="utf-8",
        )
        key = f"{artifact_prefix}/samples/step-{step}.jsonl"
        upload_file(local, key)
        reporter.sample_generation(
            step=step,
            artifact_key=key,
            count=len(records),
            size_bytes=local.stat().st_size,
        )

    return sample
