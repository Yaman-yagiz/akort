"""Degerlendirme container'i (`evaluation-only` sablonu).

Yalnizca TAHMIN uretir; puanlama backend'de yapilir. Cikti:
`predictions.jsonl` (her satir bir ornek) -> MinIO.

Satir semasi (gorev tipine gore alanlar):
  {"id", "text"?, "y_true", "y_pred", "y_score"?, "loss"?, "duration"?,
   "processing_seconds"?, "relevance"?, <subgroup alanlari>}
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, "/app")

from common.data import build_messages, load_dataset_rows
from common.device import full_precision_kwarg
from common.reporter import (
    EXIT_CANCELLED,
    EXIT_ERROR,
    EXIT_SUCCESS,
    OUTPUT_DIR,
    Reporter,
    ReporterConfig,
    download_prefix,
    load_config,
    set_seed,
    upload_file,
    write_versions,
)


class EvaluationCancelled(RuntimeError):
    """Platform konteyneri durdurdu (SIGTERM): kalan ornekler uretilmez."""


def stop_if_cancelled(reporter: Reporter) -> None:
    """Her ornekten once: iptal geldiyse olcumu birak.

    Konteyner SIGTERM'i yakaliyor (`CancellationToken`) ama donguler bayraga
    bakmiyordu; iptal edilen olcum sonuna kadar kosup 0 ile cikiyordu
    (canli, 2026-10-09). Donguye giren bir model icin bu, durdurma suresi
    (`JOB_CONTAINER_STOP_GRACE_SECONDS`) dolup SIGKILL gelene kadar
    GPU'nun tutulmasi demekti.
    """
    if reporter.should_stop():
        raise EvaluationCancelled("Degerlendirme iptal edildi; kalan ornekler uretilmedi.")


def resolve_weights(spec: dict[str, Any], reporter: Reporter, *, subdir: str) -> Path | None:
    """Degerlendirilecek AGIRLIKLARI indirir ve dogrular.

    Bu fonksiyon tek bir sozu tutar: **istenen agirlik yoksa SESSIZCE
    baskasi olculmez.**

    Eskiden uc gorev tipi uc farkli sekilde davraniyordu:
      - siniflandirma: `adapter_dir.exists() else spec["base_model"]`
        (checkpoint inmezse sessizce TABAN MODELI olcuyordu),
      - ASR: `spec.get("base_model") or str(adapter_dir)`
        (taban modeli HER ZAMAN tercih ediyordu),
      - LLM: adapter bulunmazsa sessizce taban modeli birakiyordu.

    Sonuc gercekten yasandi: egitim `eval/accuracy 0.5366` derken
    degerlendirme `accuracy 0.0` dedi ve tahminlerin hepsi `LABEL_1`
    cikti - yani hic egitilmemis bir baslik olculmustu. Kullanici
    egitiminin basarisiz oldugunu sanir; oysa olcum hic yapilmamistir.

    Doner: indirilen dizin, ya da checkpoint HIC istenmediyse None
    (taban modelin bilincli olarak olculdugu durum).
    """
    prefix = spec.get("checkpoint_prefix")
    if not prefix:
        # Checkpoint hic istenmemis: taban model olculecek. Bu bilincli
        # bir secim olabilir (referans olcumu) ama YAZILIR.
        reporter.log(
            "Checkpoint verilmedi; TABAN MODEL olculuyor. "
            "Sonuclar ince ayarli modeli TEMSIL ETMEZ."
        )
        return None

    target = OUTPUT_DIR / subdir
    downloaded = download_prefix(prefix, target)
    if not downloaded or not target.exists() or not any(target.rglob("*")):
        raise RuntimeError(
            f"Checkpoint indirilemedi: {prefix}. Degerlendirme durduruldu - "
            "taban modele dusup baska bir modeli olcmektense hic olcmemek dogrudur."
        )
    reporter.log(f"Checkpoint indirildi: {downloaded} dosya ({prefix}).")
    return target


def weights_label(directory: Path | None, base_ref: str | None) -> str:
    """Raporlara yazilacak "ne olculdu" etiketi."""
    if directory is None:
        return f"base:{base_ref}"
    return f"checkpoint:{directory.name}"


def load_model_and_tokenizer(spec: dict[str, Any], reporter: Reporter) -> tuple[Any, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    base_ref = spec.get("base_model")
    if not base_ref:
        raise RuntimeError("Taban model referansi yok.")

    adapter_dir = resolve_weights(spec, reporter, subdir="adapter")

    config = spec.get("config") or {}
    # Platform her zaman yazar (varsayilan: sunulan hassasiyet, bf16). Eksikse
    # de sunulan hassasiyet: 4-bit tabanla olcum sunulan modeli olcmez.
    quantization = config.get("quantization", "none")
    quantization_config = None
    if quantization == "4bit-nf4":
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    elif quantization == "8bit":
        quantization_config = BitsAndBytesConfig(load_in_8bit=True)

    tokenizer = AutoTokenizer.from_pretrained(base_ref, token=os.environ.get("HF_TOKEN") or None)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_ref,
        quantization_config=quantization_config,
        dtype=torch.bfloat16,
        device_map={"": 0} if torch.cuda.is_available() else None,
        token=os.environ.get("HF_TOKEN") or None,
    )
    if adapter_dir is not None:
        configs = list(adapter_dir.rglob("adapter_config.json"))
        if not configs:
            # Checkpoint indi ama adapter yok: bu bir TAM MODEL
            # checkpoint'i olabilir (llm-continued-pretrain gibi) ya da
            # bozuk bir yukleme. Sessizce taban modeli olcmek yerine
            # tam modeli oradan yuklemeyi dene.
            if any(adapter_dir.rglob("config.json")):
                root = next(adapter_dir.rglob("config.json")).parent
                model = AutoModelForCausalLM.from_pretrained(
                    str(root),
                    quantization_config=quantization_config,
                    dtype=torch.bfloat16,
                    device_map={"": 0} if torch.cuda.is_available() else None,
                )
                reporter.log(f"Tam model checkpoint'i yuklendi: {root}")
            else:
                raise RuntimeError(
                    "Checkpoint indi ama ne adapter ne tam model bulundu: "
                    f"{sorted(p.name for p in adapter_dir.rglob('*'))[:10]}"
                )
        else:
            from peft import PeftModel

            adapter_root = configs[0].parent
            model = PeftModel.from_pretrained(model, str(adapter_root))
            reporter.log(f"LoRA adapter yuklendi: {adapter_root}")
    model.eval()
    return model, tokenizer


# Uretim tabanli puanlamaya uygun gorev tipleri. Backend'deki
# `EVALUABLE_TASK_TYPES` ile ayni kumeyi tarif eder.
EVALUABLE_LLM_TASKS = frozenset({"llm-sft"})

IGNORE_INDEX = -100
# Backend `evaluation.LOSS_SCOPE_COMPLETION` ile ayni deger.
LOSS_SCOPE_COMPLETION = "completion"


def completion_labels(
    tokenizer: Any, messages: list[dict[str, str]]
) -> tuple[list[int], list[int]]:
    """Egitimdeki `SftDataset` (train_on_completions_only) ile AYNI maske.

    Asistan mesajlarinin tokenlari etiket olur, geri kalan her sey
    (sistem, kullanici, sablon) IGNORE_INDEX ile maskelenir. Kodlama da
    egitimdeki gibi `add_special_tokens=False`: sablon ozel tokenlari
    zaten yazar; ikinci bir BOS eklenmesi kaybi degistirirdi.
    """

    def render(chunk: list[dict[str, str]], *, generation: bool = False) -> str:
        return tokenizer.apply_chat_template(
            chunk, tokenize=False, add_generation_prompt=generation
        )

    def encode(text: str) -> list[int]:
        return list(tokenizer(text, add_special_tokens=False)["input_ids"])

    full_ids = encode(render(messages))
    labels = [IGNORE_INDEX] * len(full_ids)
    for position, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        prefix_len = len(encode(render(messages[:position], generation=True))) if position else 0
        upto_len = len(encode(render(messages[: position + 1])))
        for i in range(prefix_len, min(upto_len, len(labels))):
            labels[i] = full_ids[i]
    return full_ids, labels


def prompt_and_reference(
    messages: list[dict[str, str]],
) -> tuple[list[dict[str, str]], str]:
    """Uretilecek istem ve referans: SON asistan yanitina kadarki konusma.

    Cok turlu sohbette onceki asistan yanitlari istemde kalir; model yalnizca
    son yaniti uretir. Eskiden istemden BUTUN asistan mesajlari atiliyordu:
    model art arda kullanici mesajlari goruyor, kendi onceki yanitlarini
    gormuyordu (canli, 2026-10-09: SOC verisinin hepsi 2-3 turlu).
    """
    last = max((i for i, m in enumerate(messages) if m["role"] == "assistant"), default=None)
    if last is None:
        return list(messages), ""
    return list(messages[:last]), messages[last]["content"]


def split_reasoning(text: str) -> tuple[str, str | None]:
    """Cevabin basindaki dusunme blogunu (`<think>...</think>`) ayirir.

    Qwen3 gibi melez modellerin sablonu egitimde her asistan cevabinin basina
    bos bir blok yazar (`<think>\n\n</think>\n\n`); model bunu ogrenir ve uretirken
    de yazar. Etiketler ozel token sayilmadigi icin metinde kalir ve ROUGE ile
    yargic cevabi etiketlerle birlikte olcer. Puan cevaba verilir; ham metin
    ayrica saklanir. Kapanmamis blok (butce dusunurken bitti) cevap
    uretilmedi demektir: cevap bos doner.
    """
    stripped = text.lstrip()
    if not stripped.startswith("<think>"):
        return text, None
    end = stripped.find("</think>")
    if end < 0:
        return "", stripped[len("<think>") :]
    return stripped[end + len("</think>") :].lstrip(), stripped[len("<think>") : end]


def evaluate_llm(
    spec: dict[str, Any], rows: list[dict[str, Any]], reporter: Reporter
) -> list[dict[str, Any]]:
    model, tokenizer = load_model_and_tokenizer(spec, reporter)
    config = spec.get("config") or {}
    dataset_format = (spec.get("dataset") or {}).get("format", "instruction")
    max_new_tokens = int(config.get("generation_max_new_tokens", 128))
    predictions: list[dict[str, Any]] = []

    for index, row in enumerate(rows):
        stop_if_cancelled(reporter)
        messages = build_messages(row, dataset_format, config.get("system_prompt"))
        prompt_messages, reference = prompt_and_reference(messages)
        prompt_text = tokenizer.apply_chat_template(
            prompt_messages, tokenize=False, add_generation_prompt=True
        )

        # Kayip YALNIZCA yanit tokenlari uzerinde (egitimdeki
        # train_on_completions_only maskesiyle ayni). Eskiden istem dahil
        # tum dizi uzerindeydi ve egitimdeki eval/loss ile ayni adi
        # tasiyordu (canli: 3.92 vs 2.94) - karsilastirilamaz iki sayi.
        input_ids, labels = completion_labels(tokenizer, messages)
        loss_tokens = sum(1 for label in labels[1:] if label != IGNORE_INDEX)
        loss: float | None = None
        if loss_tokens:
            with torch.no_grad():
                loss = float(
                    model(
                        input_ids=torch.tensor([input_ids], device=model.device),
                        labels=torch.tensor([labels], device=model.device),
                    ).loss
                )

        started = time.time()
        generation_inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            generated = model.generate(
                **generation_inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        completion = tokenizer.decode(
            generated[0][generation_inputs["input_ids"].shape[1] :],
            skip_special_tokens=True,
        )
        answer, reasoning = split_reasoning(completion)
        record: dict[str, Any] = {
            "id": index,
            "text": prompt_text[-2000:],
            "y_true": reference,
            "y_pred": answer,
            "processing_seconds": round(time.time() - started, 4),
        }
        if reasoning is not None:
            record.update({"y_pred_raw": completion, "reasoning_chars": len(reasoning.strip())})
        if loss is not None:
            record.update(
                {"loss": loss, "loss_tokens": loss_tokens, "loss_scope": LOSS_SCOPE_COMPLETION}
            )
        predictions.append(record)
        if index % 10 == 0:
            reporter.progress(step=index, epoch=0.0, total_steps=len(rows))
            reporter.heartbeat()
    return predictions


def evaluate_llm_remote(
    spec: dict[str, Any], rows: list[dict[str, Any]], reporter: Reporter
) -> list[dict[str, Any]]:
    """Tahminleri bir cikarim oturumunun OpenAI uyumlu ucundan uretir.

    Ayni veri, ayni mesaj kurgusu ve ayni tahmin satiri: yerel modelle
    olculen kosularla karsilastirilabilir. Uretim deterministiktir
    (temperature 0). Yanit kaybi (loss) bu yolda OLCULMEZ: uc logit vermez;
    satir `loss` tasimaz ve backend kayip metrigi uretmez.
    """
    import requests

    endpoint = spec["endpoint"]
    url = f"{str(endpoint['base_url']).rstrip('/')}/v1/chat/completions"
    config = spec.get("config") or {}
    dataset_format = (spec.get("dataset") or {}).get("format", "instruction")
    max_new_tokens = int(config.get("generation_max_new_tokens", 128))
    reporter.log(f"Tahminler oturumdan uretiliyor: {endpoint['model']} ({endpoint['base_url']})")
    predictions: list[dict[str, Any]] = []
    with requests.Session() as http:
        for index, row in enumerate(rows):
            stop_if_cancelled(reporter)
            messages = build_messages(row, dataset_format, config.get("system_prompt"))
            prompt_messages, reference = prompt_and_reference(messages)
            started = time.time()
            response = http.post(
                url,
                json={
                    "model": endpoint["model"],
                    "messages": prompt_messages,
                    "max_tokens": max_new_tokens,
                    "temperature": 0,
                },
                timeout=600,
            )
            if response.status_code != 200:
                raise RuntimeError(
                    f"Oturum yanit vermedi (HTTP {response.status_code}): {response.text[:300]}"
                )
            body = response.json()
            completion = str((body["choices"][0].get("message") or {}).get("content") or "")
            usage = body.get("usage") or {}
            answer, reasoning = split_reasoning(completion)
            record = {
                "id": index,
                "text": "\n".join(f"{m['role']}: {m['content']}" for m in prompt_messages)[-2000:],
                "y_true": reference,
                "y_pred": answer,
                "processing_seconds": round(time.time() - started, 4),
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
            }
            if reasoning is not None:
                record.update({"y_pred_raw": completion, "reasoning_chars": len(reasoning.strip())})
            predictions.append(record)
            if index % 10 == 0:
                reporter.progress(step=index, epoch=0.0, total_steps=len(rows))
                reporter.heartbeat()
    return predictions


# --- LLM-as-judge -----------------------------------------------------------


def _parse_score(text: str, low: int, high: int) -> int | None:
    """Yargicin cevabindan tek bir tam sayi okur.

    Okunamayan cevap SIFIR SAYILMAZ: sifir "cok kotu" demektir, oysa
    burada bilinen sey "yargic bir sey soylemedi"dir. Ikisini karistirmak
    ortalamayi sessizce asagi ceker. Okunamayan cevaplar ayrica sayilir
    (`parse_failure_rate`) cunku yuksek bir oran yargicin ise yaramadigini
    gosterir.
    """
    import re

    match = re.search(r"-?\d+", text)
    if not match:
        return None
    value = int(match.group())
    if value < low or value > high:
        return None
    return value


def _judge_prompt(tokenizer: Any, text: str) -> str:
    """Yargica giden istem; dusunme modu kapali.

    Qwen3 gibi melez modellerin sablonu varsayilan olarak dusunmeyi acar:
    yargic once `<think>` yazar ve 8 tokenlik puan butcesi sayiya varmadan
    biter, her cagri "okunamadi" sayilir. `enable_thinking=False` bu
    sablonlarda bos dusunme blogunu istemin icine yazar; degiskeni
    kullanmayan sablonlar onu yok sayar.
    """
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def run_judge(
    spec: dict[str, Any], predictions: list[dict[str, Any]], reporter: Reporter
) -> dict[str, Any] | None:
    """Tahminleri rubrige gore puanlar ve YARGICI DA olcer.

    Yargic bir modeldir; urettigi sayinin bir sey olctugu varsayilmaz.
    Bu yuzden puanlarin yaninda uc gecerlilik sinyali uretilir:

      - `parse_failure_rate`: kac cevap okunamadi,
      - puan dagilimi: her seye ayni puani veren yargic ayirt etmiyordur,
      - **referans kontrolu**: altin cevabin kendisi puanlanir. Iyi bir
        yargic onu modelin cevabindan yuksek puanlamalidir; fark
        kapaliysa puana guvenilmez.
    """
    judge = spec.get("judge")
    if not judge:
        return None

    model_ref = judge["model_ref"]
    low, high = int(judge["scale"][0]), int(judge["scale"][1])
    template = judge["prompt_template"]
    criteria = judge["rubric"]
    max_new_tokens = int(judge.get("max_new_tokens", 8))
    endpoint = judge.get("endpoint")

    reporter.stage("judging")
    reporter.log(
        f"Yargic: {model_ref} | rubrik: {[c['key'] for c in criteria]} | "
        f"olcek: {low}-{high} | parmak izi: {judge.get('fingerprint')}"
        + (
            f" | oturumda: {endpoint['model']} ({judge.get('concurrency', 1)} paralel istek)"
            if endpoint
            else ""
        )
    )
    complete = (
        _session_completer(endpoint, int(judge.get("concurrency", 8)), reporter)
        if endpoint
        else _local_completer(model_ref)
    )

    def score_text(prompt: str, reference: str, answer: str, criterion: dict[str, str]) -> str:
        return template.format(
            criterion=criterion["key"],
            criterion_description=criterion["description"],
            prompt=prompt[-1500:],
            reference=reference[-1500:],
            answer=answer[-1500:],
            low=low,
            high=high,
        )

    # Puanlama: once butun istemler kurulur, sonra parca parca tamamlanir (oturumda
    # paralel). Iptal ve kalp atisi parca aralarinda denetlenir.
    calls = [
        (
            index,
            criterion,
            score_text(
                str(row.get("text", "")),
                str(row.get("y_true", "")),
                str(row.get("y_pred", "")),
                criterion,
            ),
        )
        for index, row in enumerate(predictions)
        for criterion in criteria
    ]
    outputs = _complete_all(complete, [text for _, _, text in calls], max_new_tokens, reporter)
    attempted = 0
    failed = 0
    by_row: dict[int, tuple[dict[str, int], list[str]]] = {
        index: ({}, []) for index in range(len(predictions))
    }
    for (index, criterion, _), completion in zip(calls, outputs, strict=True):
        attempted += 1
        value = _parse_score(completion, low, high)
        scores, unparsed = by_row[index]
        if value is None:
            failed += 1
            unparsed.append(criterion["key"])
        else:
            scores[criterion["key"]] = value
    for index, row in enumerate(predictions):
        scores, unparsed = by_row[index]
        row["judge_scores"] = scores
        # Okunamayan olcutler ACIKCA yazilir: backend okunamama oranini
        # cagri (ornek x olcut) bazinda buradan hesaplar. Yalnizca
        # `judge_scores` olsaydi bir olcutun okunamamasi, kalan olcutten
        # puan alan ornekte gorunmez olurdu.
        row["judge_unparsed"] = unparsed
        if scores:
            row["judge_score"] = round(sum(scores.values()) / len(scores), 4)

    # Referans kontrolu: altin cevabin kendisi puanlanir.
    probe_limit = int(judge.get("reference_probe", 0))
    probe_rows = predictions[:probe_limit]
    probe_calls = [
        (
            position,
            score_text(
                str(row.get("text", "")), str(row.get("y_true", "")), str(row.get("y_true", "")), c
            ),
        )
        for position, row in enumerate(probe_rows)
        for c in criteria
    ]
    probe_outputs = _complete_all(
        complete, [text for _, text in probe_calls], max_new_tokens, reporter
    )
    probe_values: dict[int, list[int]] = {position: [] for position in range(len(probe_rows))}
    for (position, _), completion in zip(probe_calls, probe_outputs, strict=True):
        value = _parse_score(completion, low, high)
        if value is not None:
            probe_values[position].append(value)
    reference_scores = [sum(v) / len(v) for v in probe_values.values() if v]

    # Pozisyon takasi: ayni cift IKI SIRAYLA da sorulur.
    #
    # Yargic icerige bakiyorsa iki sirada da ayni cevabi secer. Pozisyona
    # bakiyorsa ikisinde de ayni KONUMU secer ve iki yanit celisir.
    # Burada yalnizca ham kararlar kaydedilir; oranlari backend hesaplar
    # (bkz. services/judge.summarize_position_probe). Konteyner bir oran
    # yazsaydi o oranin nasil uretildigi kontrol edilemezdi.
    pairwise_template = judge.get("pairwise_template")
    # Takasin AYRI butcesi: modeller once basligi tekrarlayip sonra secimi
    # yaziyor. Puanlama butcesi (8 token) bunu kesiyordu ve secim hic gorunmuyordu.
    pairwise_max_new_tokens = int(judge.get("pairwise_max_new_tokens", 24))

    def compare_text(prompt: str, answer_a: str, answer_b: str, criterion: dict[str, str]) -> str:
        return pairwise_template.format(
            criterion=criterion["key"],
            criterion_description=criterion["description"],
            prompt=prompt[-1500:],
            answer_a=answer_a[-1500:],
            answer_b=answer_b[-1500:],
        )

    position_limit = int(judge.get("position_probe", 0))
    position_pairs: list[dict[str, Any]] = []
    skipped_identical = 0
    if pairwise_template and position_limit > 0 and criteria:
        reporter.log(f"Pozisyon takasi: en fazla {position_limit} cift, her cift iki sirayla.")
        # Takas TEK olcutle kosar: yanlilik yargicin ozelligidir, olcutun
        # degil. Her olcut icin tekrarlamak maliyeti olcut sayisi kadar
        # buyutur ve ayni sinyali verir.
        criterion = criteria[0]
        chosen: list[tuple[dict[str, Any], str, str, str]] = []
        for row in predictions:
            if len(chosen) >= position_limit:
                break
            model_answer = str(row.get("y_pred", "")).strip()
            gold_answer = str(row.get("y_true", "")).strip()
            if not model_answer or not gold_answer:
                continue
            if model_answer == gold_answer:
                # Iki cevap ayniysa karsilastirilacak ICERIK yoktur ve
                # her tercih zorunlu olarak pozisyondan gelir. Bu, gercek
                # veri uzerindeki yanliligi olcmez; disarida birakilir ve
                # sayisi yazilir.
                skipped_identical += 1
                continue
            chosen.append((row, str(row.get("text", "")), model_answer, gold_answer))
        texts: list[str] = []
        for _, prompt_text, model_answer, gold_answer in chosen:
            # Cevap 1 = model, cevap 2 = altin; sonra sira ters.
            texts.append(compare_text(prompt_text, model_answer, gold_answer, criterion))
            texts.append(compare_text(prompt_text, gold_answer, model_answer, criterion))
        raws = _complete_all(complete, texts, pairwise_max_new_tokens, reporter)
        for number, (row, _, _, _) in enumerate(chosen):
            first_raw, second_raw = raws[2 * number], raws[2 * number + 1]
            first, second = _parse_score(first_raw, 1, 2), _parse_score(second_raw, 1, 2)
            pair: dict[str, Any] = {
                "id": row.get("id"),
                "first_order": first,
                "second_order": second,
            }
            # Ham cevap YALNIZCA okunamadiginda saklanir: okunan tercihte
            # bir bilgi katmaz, dosyayi sisirir. Ham cevap olmadan okunamayan
            # bir tercihin NEDENI saptanamaz (sustu mu, baska bir sey mi yazdi).
            if first is None:
                pair["first_raw"] = first_raw[:200]
            if second is None:
                pair["second_raw"] = second_raw[:200]
            position_pairs.append(pair)
        reporter.log(
            f"Pozisyon takasi bitti: {len(position_pairs)} cift, "
            f"{skipped_identical} cift ayni cevap oldugu icin atlandi."
        )

    scored = [r["judge_score"] for r in predictions if "judge_score" in r]
    result: dict[str, Any] = {
        "model_ref": model_ref,
        "fingerprint": judge.get("fingerprint"),
        "scale": [low, high],
        "criteria": [c["key"] for c in criteria],
        "scored_count": len(scored),
        "parse_failure_rate": round(failed / attempted, 4) if attempted else None,
        "reference_probe_count": len(reference_scores),
        "reference_mean": (
            round(sum(reference_scores) / len(reference_scores), 4) if reference_scores else None
        ),
        "position_probe": {
            "criterion": criteria[0]["key"] if (position_pairs and criteria) else None,
            "skipped_identical": skipped_identical,
            "pairs": position_pairs,
        },
    }
    if judge.get("runtime"):
        result["runtime"] = judge["runtime"]
    reporter.log(
        f"Yargic bitti: {len(scored)} ornek puanlandi, "
        f"okunamayan oran {result['parse_failure_rate']}"
    )
    return result


# Bir parcadaki cagri sayisi: iptal ve kalp atisi parca aralarinda denetlenir.
JUDGE_CHUNK = 32


def _complete_all(
    complete: Any, texts: list[str], max_new_tokens: int, reporter: Reporter
) -> list[str]:
    """Istemleri sirasini koruyarak tamamlar; parca aralarinda iptal ve kalp atisi."""
    outputs: list[str] = []
    for start in range(0, len(texts), JUDGE_CHUNK):
        stop_if_cancelled(reporter)
        outputs.extend(complete(texts[start : start + JUDGE_CHUNK], max_new_tokens))
        reporter.heartbeat()
    return outputs


def _local_completer(model_ref: str) -> Any:
    """Yargic konteynerde: transformers ile bf16, tek tek, orneklemesiz."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    token = os.environ.get("HF_TOKEN") or None
    tokenizer = AutoTokenizer.from_pretrained(model_ref, token=token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_ref,
        dtype=torch.bfloat16,
        device_map={"": 0} if torch.cuda.is_available() else None,
        token=token,
    )
    model.eval()

    def complete(texts: list[str], max_new_tokens: int) -> list[str]:
        outputs = []
        for text in texts:
            rendered = _judge_prompt(tokenizer, text)
            inputs = tokenizer(rendered, return_tensors="pt", truncation=True, max_length=3072)
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
            with torch.no_grad():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    # Sicaklik yok, ornekleme yok: ayni cevap ayni puani alir.
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            outputs.append(
                tokenizer.decode(
                    generated[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
                )
            )
        return outputs

    return complete


# Oturuma giden puanlama isteginin yeniden deneme sayisi (gecici ag/motor hatasi).
JUDGE_SESSION_RETRIES = 3


def _session_completer(endpoint: dict[str, Any], concurrency: int, reporter: Reporter) -> Any:
    """Yargic bir cikarim oturumunda: OpenAI uyumlu uca paralel, sicaklik 0.

    Dusunme modu kapali istenir (`chat_template_kwargs.enable_thinking`), yerel
    yoldaki `_judge_prompt` ile ayni: 8 tokenlik puan butcesi dusunceye gitmesin.
    Bu alani tanimayan motor 400 donerse istek alansiz tekrarlanir. Oturum
    yanit vermezse yargic sessizce "okunamadi" saymaz, degerlendirme durur.
    """
    from concurrent.futures import ThreadPoolExecutor

    import requests

    url = f"{str(endpoint['base_url']).rstrip('/')}/v1/chat/completions"
    state = {"template_kwargs": True}
    http = requests.Session()

    def one(text: str, max_new_tokens: int) -> str:
        body: dict[str, Any] = {
            "model": endpoint["model"],
            "messages": [{"role": "user", "content": text}],
            "max_tokens": max_new_tokens,
            "temperature": 0,
            "seed": 0,
        }
        last_error = ""
        for attempt in range(JUDGE_SESSION_RETRIES):
            if state["template_kwargs"]:
                body["chat_template_kwargs"] = {"enable_thinking": False}
            else:
                body.pop("chat_template_kwargs", None)
            try:
                response = http.post(url, json=body, timeout=600)
            except requests.RequestException as exc:
                last_error = str(exc)[:200]
                time.sleep(2 * (attempt + 1))
                continue
            if response.status_code == 400 and "chat_template_kwargs" in response.text:
                state["template_kwargs"] = False
                continue
            if response.status_code >= 500:
                last_error = f"HTTP {response.status_code}: {response.text[:200]}"
                time.sleep(2 * (attempt + 1))
                continue
            if response.status_code != 200:
                raise RuntimeError(
                    f"Yargic oturumu istegi reddetti (HTTP {response.status_code}): "
                    f"{response.text[:300]}"
                )
            message = (response.json().get("choices") or [{}])[0].get("message") or {}
            return str(message.get("content") or "")
        raise RuntimeError(f"Yargic oturumu yanit vermedi: {last_error}")

    pool = ThreadPoolExecutor(max_workers=max(1, concurrency))

    def complete(texts: list[str], max_new_tokens: int) -> list[str]:
        return list(pool.map(lambda text: one(text, max_new_tokens), texts))

    return complete


def encoder_max_length(configured: int, tokenizer: Any, reporter: Reporter) -> int:
    """Kodlayicinin konum tablosuyla sinirli uzunluk.

    Sema siniri 4.096'nin uzerine cikti (GitHub #3); 512 konumlu bir kodlayici
    daha uzun dizide indeks hatasiyla duser. Tokenizer'in bildirdigi tavan
    (`model_max_length`, yoksa cok buyuk bir sayi) kullanilir ve acikca loglanir.
    """
    limit = getattr(tokenizer, "model_max_length", None)
    if isinstance(limit, int) and 0 < limit < configured:
        reporter.log(
            f"max_seq_length {configured}; model en fazla {limit} konum tasiyor, "
            f"{limit} kullanildi."
        )
        return limit
    return configured


def evaluate_classification(
    spec: dict[str, Any], rows: list[dict[str, Any]], reporter: Reporter
) -> list[dict[str, Any]]:
    import numpy as np
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    weights = resolve_weights(spec, reporter, subdir="model")
    model_ref = str(weights) if weights is not None else spec["base_model"]
    reporter.log(f"Olculen agirlik: {weights_label(weights, spec.get('base_model'))}")

    tokenizer = AutoTokenizer.from_pretrained(model_ref)
    # fp16 saklanan agirlik (deberta-v3) CPU'da yarim hassasiyette kosmasin.
    model = AutoModelForSequenceClassification.from_pretrained(model_ref, **full_precision_kwarg())
    # Etiket eslemesi checkpoint'ten gelir. Taban modelde yalnizca
    # LABEL_0/LABEL_1 vardir; bu durumda her tahmin yanlis cikar ve
    # skor sahte bir 0.0 olur - bunu SOYLEMEK gerekir.
    if weights is not None and set(model.config.id2label.values()) <= {"LABEL_0", "LABEL_1"}:
        reporter.log(
            "UYARI: checkpoint'te etiket eslemesi (id2label) yok; "
            "tahminler LABEL_0/LABEL_1 olarak cikacak ve skorlar anlamsiz olacak.",
            level="WARNING",
        )
    model.eval()
    id2label = model.config.id2label

    config = spec.get("config") or {}
    subgroup_field = config.get("subgroup_field")
    batch_size = int(config.get("per_device_batch_size", 8))
    max_length = encoder_max_length(int(config.get("max_seq_length", 256)), tokenizer, reporter)
    predictions: list[dict[str, Any]] = []

    for start in range(0, len(rows), batch_size):
        stop_if_cancelled(reporter)
        chunk = rows[start : start + batch_size]
        # Gecikme burada da olculur: siniflandirma en yaygin gorev ve
        # "kalite artti ama gecikme de artti mi" sorusu ancak olculunce
        # yanitlanabilir. Toplu (batch) cikarimda sure batch'e aittir;
        # ornek basina esit paylastirilir.
        batch_started = time.time()
        encoded = tokenizer(
            [str(row["text"]) for row in chunk],
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits = model(**encoded).logits
        probabilities = torch.softmax(logits, dim=-1).cpu().numpy()
        per_example = (time.time() - batch_started) / max(1, len(chunk))
        for offset, row in enumerate(chunk):
            index = int(np.argmax(probabilities[offset]))
            record = {
                "id": start + offset,
                "text": str(row["text"])[:1000],
                "y_true": str(row["label"]),
                "y_pred": str(id2label[index]),
                # `y_score` modelin SON sinifinin olasiligidir; HANGI sinif
                # oldugu `y_score_label` ile yazilir. Backend pozitif sinifi
                # kendisi secer ve skorunu `probability_labels` ile bulur:
                # eskiden alfabetik son etiket pozitif sayiliyor, skor ise
                # modelin son sinifindan geliyordu - ikisi farkli siniflar
                # olabiliyordu.
                "y_score": float(probabilities[offset][-1]),
                "y_score_label": str(id2label[len(probabilities[offset]) - 1]),
                "probabilities": [round(float(p), 6) for p in probabilities[offset]],
                "probability_labels": [str(id2label[i]) for i in range(len(probabilities[offset]))],
                # Tahmin edilen sinifin olasiligi (hata analizinde "en emin
                # yanlislar" siralamasi icin).
                "confidence": round(float(probabilities[offset][index]), 6),
                "processing_seconds": round(per_example, 6),
            }
            if subgroup_field and subgroup_field in row:
                record[subgroup_field] = row[subgroup_field]
            predictions.append(record)
        reporter.progress(step=start, epoch=0.0, total_steps=len(rows))
    return predictions


# Whisper'in decoder'i belirli sayida KONUM tasir (`max_target_positions`,
# small icin 448) ve uretim bos bir dizeden baslamaz: dil, gorev ve zaman
# damgasi gibi baslangic token'lari zaten yerlestirilmistir.
#
# Sabit `max_new_tokens=448` vermek bu yuzden HER ZAMAN patliyordu:
#   4 (baslangic token'i) + 448 = 452 > 448 -> ValueError
# Yani whisper ile ASR degerlendirmesi hic calismamisti.
WHISPER_DECODER_PROMPT_TOKENS = 8


def whisper_max_new_tokens(model: Any) -> int:
    """Modelin kendi sinirindan turetilen guvenli uretim uzunlugu."""
    limit = getattr(model.config, "max_target_positions", None) or getattr(
        model.config, "max_length", 448
    )
    return max(1, int(limit) - WHISPER_DECODER_PROMPT_TOKENS)


def whisper_generation_kwargs(row: dict[str, Any]) -> dict[str, str]:
    """Satirin diliyle yaziya dokme: egitimdeki <|dil|><|transcribe|> oneki.

    Dil verilmezse Whisper dili kendisi tahmin eder ve egitimde zorlanan
    onekten farkli bir yola girebilir; manifestin `language` alani zorunludur.
    """
    language = str(row.get("language") or "").strip()
    return {"language": language, "task": "transcribe"} if language else {}


def evaluate_asr(
    spec: dict[str, Any], rows: list[dict[str, Any]], reporter: Reporter
) -> list[dict[str, Any]]:
    from common.audio import TARGET_SAMPLE_RATE, audio_path_for, load_and_resample
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    adapter_dir = resolve_weights(spec, reporter, subdir="model")
    # Whisper'da checkpoint bir LoRA adapter'idir: taban model yuklenip
    # adapter uzerine uygulanir. Ama checkpoint ISTENIP inmediyse
    # `resolve_weights` zaten durdurur.
    model_ref = spec.get("base_model") or (str(adapter_dir) if adapter_dir else None)
    if not model_ref:
        raise RuntimeError("Ne taban model ne checkpoint verildi.")
    reporter.log(f"Olculen agirlik: {weights_label(adapter_dir, spec.get('base_model'))}")

    processor = AutoProcessor.from_pretrained(model_ref)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_ref, **full_precision_kwarg())
    if adapter_dir is not None and any(adapter_dir.rglob("adapter_config.json")):
        from peft import PeftModel

        model = PeftModel.from_pretrained(
            model, str(next(adapter_dir.rglob("adapter_config.json")).parent)
        )
    model.eval()
    # Eskiden model CPU'da kaliyordu: konteyner GPU'yu aliyor ama Whisper
    # CPU'da uretiyordu (canli, 2026-10-09: GPU %1, CPU %670, 60 sozce
    # dakikalar). CUDA varsa model oraya tasinir; Mac'te davranis ayni (CPU).
    if torch.cuda.is_available():
        model.to("cuda")
    max_new_tokens = whisper_max_new_tokens(model)
    reporter.log(f"Uretim siniri: max_new_tokens={max_new_tokens}, aygit: {model.device}")

    predictions: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        stop_if_cancelled(reporter)
        waveform = load_and_resample(audio_path_for(str(row["audio_path"])))
        features = processor.feature_extractor(
            waveform, sampling_rate=TARGET_SAMPLE_RATE, return_tensors="pt"
        ).input_features
        started = time.time()
        with torch.no_grad():
            generated = model.generate(
                features.to(model.device),
                max_new_tokens=max_new_tokens,
                **whisper_generation_kwargs(row),
            )
        text = processor.tokenizer.batch_decode(generated, skip_special_tokens=True)[0]
        predictions.append(
            {
                "id": index,
                "y_true": str(row["text"]),
                "y_pred": text,
                "duration": float(row.get("duration", len(waveform) / TARGET_SAMPLE_RATE)),
                "processing_seconds": round(time.time() - started, 4),
                "audio_path": row["audio_path"],
            }
        )
        if index % 10 == 0:
            reporter.progress(step=index, epoch=0.0, total_steps=len(rows))
    return predictions


def select_split(splits: dict[str, list[dict[str, Any]]], split_name: str) -> list[dict[str, Any]]:
    """Istenen bolumun satirlari; yoksa ya da bossa DURUR.

    Eskiden `splits.get(ad) or splits.get("validation") or splits["train"]`
    idi: olmayan (`holdout`) ya da bos bir `test` bolumu SESSIZCE
    validation ile, o da yoksa EGITIM verisiyle degistiriliyordu. Egitim
    verisinde olculen bir model "test sonucu" diye raporlanabiliyordu ve
    kanit satiri "tam" gorunuyordu. Baska bir bolumu olcmektense hic
    olcmemek dogrudur.
    """
    rows = splits.get(split_name)
    if rows:
        return rows
    available = ", ".join(f"{name} ({len(values)})" for name, values in splits.items() if values)
    raise ValueError(
        f"'{split_name}' bolumu veri setinde yok ya da bos. Mevcut bolumler: "
        f"{available or 'yok'}. Degerlendirme baska bir bolume dusmez; setin "
        "metric_config.split alanini mevcut bir bolume ayarlayin."
    )


def main() -> int:
    spec = load_config()
    # Olay gonderimi KAPALI: olaylar `/internal/runs/{run_id}/events` ucuna
    # gider ve orasi yalnizca `TrainingRun` tanir. Bir degerlendirme kosusu
    # TrainingRun DEGILDIR, bu yuzden her olay 404 aliyor ve loglara
    # "olay reddedildi" satirlari basiyordu - gonderilecek bir yer yokken
    # gondermeye calismak. Durum bilgisini worker zaten veritabanina yazar;
    # cikti ise stdout uzerinden toplanir. MLflow ve artifact yukleme
    # etkilenmez.
    reporter = Reporter(
        ReporterConfig(
            api_url="",
            artifact_prefix=f"evaluations/{spec['eval_run_id']}",
        )
    )
    reporter.stage("loading_model")

    try:
        config = spec.get("config") or {}
        set_seed(int(config.get("seed", 42)))
        write_versions({"mode": "evaluation"})

        splits = load_dataset_rows(spec)
        split_name = (spec.get("dataset") or {}).get("eval_split", "test")
        rows = select_split(splits, split_name)
        max_samples = config.get("max_samples")
        if max_samples:
            rows = rows[: int(max_samples)]
        reporter.log(f"Degerlendirme: {len(rows)} ornek ({split_name} bolumu).")

        reporter.stage("evaluating")
        task_type = spec.get("task_type", "llm-sft")
        # ACIK dagitim. Eskiden tanimayan her tip `evaluate_llm`'e
        # dusuyordu; sohbet alani olmayan bir veri setinde bu
        # `apply_chat_template([])` -> IndexError ile duruyordu. Backend
        # `assert_evaluable` ile set olusturmayi zaten reddeder; bu ikinci
        # savunma hatti, eski kayitlar ve dogrudan cagrilar icindir.
        if task_type == "text-classification":
            predictions = evaluate_classification(spec, rows, reporter)
        elif task_type == "asr":
            predictions = evaluate_asr(spec, rows, reporter)
        elif task_type in EVALUABLE_LLM_TASKS and spec.get("endpoint"):
            predictions = evaluate_llm_remote(spec, rows, reporter)
        elif task_type in EVALUABLE_LLM_TASKS:
            predictions = evaluate_llm(spec, rows, reporter)
        else:
            raise ValueError(
                f"'{task_type}' gorev tipi icin degerlendirme kosturucusu yok. "
                f"Kosulabilenler: text-classification, asr, "
                f"{', '.join(sorted(EVALUABLE_LLM_TASKS))}."
            )

        # Yargic tahminleri YERINDE zenginlestirir: her satira
        # `judge_scores` ve `judge_score` ekler. Puanlama backend'de,
        # tahmin dosyasi okunurken yapilir.
        judge_summary = run_judge(spec, predictions, reporter)

        output = OUTPUT_DIR / "predictions.jsonl"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            "\n".join(json.dumps(p, ensure_ascii=False) for p in predictions) + "\n",
            encoding="utf-8",
        )
        upload_file(
            output,
            spec["predictions_key"],
            bucket=spec.get("artifact_bucket", "artifacts"),
        )
        if judge_summary is not None:
            summary_path = OUTPUT_DIR / "judge.json"
            summary_path.write_text(
                json.dumps(judge_summary, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            # Anahtar platformdan gelir. Burada `replace` ile turetmek,
            # backend'in okudugu yolu ikinci bir yerde TEKRAR tanimlamak
            # olurdu ve biri degisince digeri sessizce ayrisirdi.
            upload_file(
                summary_path,
                spec.get(
                    "judge_metadata_key",
                    spec["predictions_key"].replace("predictions.jsonl", "judge.json"),
                ),
                bucket=spec.get("artifact_bucket", "artifacts"),
            )
        reporter.log(f"{len(predictions)} tahmin yazildi.")
        reporter.stage("done")
        return EXIT_SUCCESS

    except EvaluationCancelled as exc:
        reporter.log(str(exc), level="WARNING")
        return EXIT_CANCELLED
    except Exception as exc:
        import traceback

        reporter.error("runtime", {"message": f"{type(exc).__name__}: {exc}"[:1000]})
        reporter.log(traceback.format_exc(), level="ERROR")
        return EXIT_ERROR
    finally:
        reporter.close()


if __name__ == "__main__":
    sys.exit(main())
