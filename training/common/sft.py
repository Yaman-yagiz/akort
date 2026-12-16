"""SFT ornegi: sohbet sablonu, label maskesi ve ogrenilemez orneklerin ayiklanmasi.

torch'a bagli degildir; egitim betigi (`llm_sft_lora/train.py`) bunu bir
`torch.utils.data.Dataset` icinde kullanir, backend testleri dogrudan sinar.

Ogrenilemez ornek: `train_on_completions_only` acikken istem `max_seq_length`i
doldurur ve cevabin hicbir token'i kalmaz. O ornegin kaybi 0/0 = NaN olur;
batch 1'de tek bir boyle ornek gradyani NaN yapar ve LoRA agirliklarini kalici
olarak bozar. Canli: hukuk veri setinde istem uzun kanun metni tasiyordu,
orneklerin %81'i cevapsiz kaldi; kayip ilk adimlardan itibaren NaN'di ve
arayuzde 0.0 gorundu. Bu ornekler artik veri kumesine HIC alinmaz.
"""

from __future__ import annotations

import random
from typing import Any

from common.data import build_messages

IGNORE_INDEX = -100
# Karisim satirinin kendi formati (alan verisinden farkli olabilir: messages).
MIX_FORMAT_KEY = "__mix_format__"
# Ogrenilemez orneklerin bu oranini asan egitim bolumu egitilmez: ogrenilecek
# veri pratikte kalmamistir, bu bir yapilandirma hatasidir (or. cok uzun istem).
MAX_UNLEARNABLE_RATIO = 0.5


def _render(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    generation: bool,
    chat_template: str | None,
) -> str:
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": generation}
    if chat_template:
        kwargs["chat_template"] = chat_template
    return str(tokenizer.apply_chat_template(messages, **kwargs))


def _encode(tokenizer: Any, text: str) -> list[int]:
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


def encode_example(
    tokenizer: Any,
    row: dict[str, Any],
    *,
    dataset_format: str,
    max_seq_length: int,
    system_prompt: str | None,
    train_on_completions_only: bool,
    chat_template: str | None,
) -> dict[str, list[int]]:
    """input_ids / attention_mask / labels; `max_seq_length`ten sonrasi kesilir."""
    messages = build_messages(row, dataset_format, system_prompt)
    full_ids = _encode(
        tokenizer, _render(tokenizer, messages, generation=False, chat_template=chat_template)
    )
    if train_on_completions_only:
        labels = [IGNORE_INDEX] * len(full_ids)
        for position, message in enumerate(messages):
            if message["role"] != "assistant":
                continue
            prefix = _render(
                tokenizer, messages[:position], generation=True, chat_template=chat_template
            )
            upto = _render(
                tokenizer, messages[: position + 1], generation=False, chat_template=chat_template
            )
            prefix_len = len(_encode(tokenizer, prefix))
            upto_len = len(_encode(tokenizer, upto))
            for i in range(prefix_len, min(upto_len, len(labels))):
                labels[i] = full_ids[i]
    else:
        labels = list(full_ids)
    input_ids = full_ids[:max_seq_length]
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels[:max_seq_length],
    }


def is_learnable(example: dict[str, list[int]]) -> bool:
    """Kayba giren en az bir token var mi."""
    return any(label != IGNORE_INDEX for label in example["labels"])


def unlearnable_message(name: str, dropped: int, total: int, max_seq_length: int) -> str:
    return (
        f"{dropped}/{total} {name} orneginde istem max_seq_length ({max_seq_length}) "
        "sinirini dolduruyor ve cevabin hicbir token'i kalmiyor; bu ornekler cikarildi."
    )


def unlearnable_failure(dropped: int, total: int, max_seq_length: int) -> str | None:
    """Egitim bolumunun cogunlugu ogrenilemezse egitimi durduran hata metni."""
    if not total or dropped / total <= MAX_UNLEARNABLE_RATIO:
        return None
    return (
        f"{dropped}/{total} egitim orneginde cevap max_seq_length ({max_seq_length}) "
        "sinirinda tamamen kesiliyor; bu orneklerden ogrenilecek token kalmiyor. "
        "max_seq_length'i artirin ya da istemi uzatan alani (or. input) veri setinden "
        "cikarin."
    )


# --- Talimat koruma karisimi ------------------------------------------------------


def mix_count(domain_rows: int, ratio: float, available: int) -> int:
    """Kac genel ornek: sonuc kumede genel payi `ratio` olacak kadar (eldeki kadar)."""
    if domain_rows <= 0 or ratio <= 0 or available <= 0:
        return 0
    wanted = round(domain_rows * ratio / (1 - ratio))
    return max(0, min(wanted, available))


def mix_rows(
    domain: list[dict[str, Any]],
    general: list[dict[str, Any]],
    *,
    ratio: float,
    seed: int,
    general_format: str,
) -> tuple[list[dict[str, Any]], int]:
    """Alan verisine genel talimat ornekleri karistirir; (karisik kume, eklenen sayi).

    Neden: hep ayni kalipta (Turkce hukuk sorusu -> Turkce cevap) cok epoch
    egitilen model talimat izlemeyi kaybediyordu (felaket boyutunda unutma).
    Ornekleme ve karistirma sabit tohumla yapilir: ayni girdi, ayni kume.
    """
    count = mix_count(len(domain), ratio, len(general))
    if count == 0:
        return list(domain), 0
    rng = random.Random(seed)
    picked = [{**row, MIX_FORMAT_KEY: general_format} for row in rng.sample(general, count)]
    combined = [*domain, *picked]
    rng.shuffle(combined)
    return combined, count


def row_options(row: dict[str, Any], options: dict[str, Any]) -> dict[str, Any]:
    """Satirin kodlama ayarlari: karisim satiri kendi formatini ve sistem istemini kullanir.

    Sablonun sistem istemi alan verisi icindir; genel ornegin uzerine yazilsa
    ogretilmek istenen cesitlilik (farkli sistem istemleri) kaybolurdu.
    """
    mixed_format = row.get(MIX_FORMAT_KEY)
    if not mixed_format:
        return options
    return {**options, "dataset_format": str(mixed_format), "system_prompt": None}
