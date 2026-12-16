"""Saf transformers kolu: sunucusuz, `model.generate` ile tek tek istek.

Bir muhendisin sunum altyapisi kurmadan yapacagi en basit yol. Ayni istemler
(platformun kapasite olcumuyle ayni uretici), ayni uzunluklar: ~512 token girdi,
128 token cikti (EOS'ta durmadan). Olculen: ilk token suresi ve cozumleme hizi;
es zamanlilik yoktur (1).
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

# backend/app/workers/inference_benchmark.prompt_text'in birebir kopyasi (imajda
# backend kodu yok); platformun kapasite olcumu ve loadgen.py ayni istemi uretir.
_WORDS = (
    "oturum erisim yetki denetim kayit sunucu istemci politika parola anahtar sertifika "
    "ag guvenlik duvari kural istisna olay alarm kullanici rol grup kaynak hedef baglanti "
    "komut cikti dosya dizin surec servis port protokol oturum_acma oturum_kapatma "
    "yonetici operator denetci izleme rapor ozet risk seviye oncelik kanit zaman damgasi"
).split()


def prompt_text(index: int, input_tokens: int, *, shared_prefix: bool, salt: str) -> str:
    words = max(4, input_tokens // 3)
    body = " ".join(_WORDS[(position * 7 + 3) % len(_WORDS)] for position in range(words))
    head = "" if shared_prefix else f"[{salt}-{index}] "
    return f"{head}Asagidaki kayitlari ozetle:\n{body}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--requests", type=int, default=16)
    parser.add_argument("--output-tokens", type=int, default=128)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda"
    )
    if args.adapter:
        model = PeftModel.from_pretrained(model, str(args.adapter))
    model.eval()

    def run(prompt: str) -> dict:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(text, return_tensors="pt").to("cuda")
        torch.cuda.synchronize()
        start = time.monotonic()
        with torch.no_grad():
            first = model.generate(**inputs, max_new_tokens=1, do_sample=False)
        torch.cuda.synchronize()
        ttft = time.monotonic() - start
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=args.output_tokens,
                min_new_tokens=args.output_tokens,
                do_sample=False,
            )
        torch.cuda.synchronize()
        total = time.monotonic() - start - ttft
        produced = out.shape[1] - inputs["input_ids"].shape[1]
        del first
        return {
            "prompt_tokens": int(inputs["input_ids"].shape[1]),
            "ttft_ms": round(ttft * 1000, 1),
            "latency_ms": round(total * 1000, 1),
            "completion_tokens": int(produced),
            "decode_tok_s": round(produced / total, 2),
        }

    run(prompt_text(0, 64, shared_prefix=False, salt="isinma"))
    rows = [run(prompt_text(i, 512, shared_prefix=False, salt="hf")) for i in range(args.requests)]
    summary = {
        "engine": "transformers.generate",
        "adapter": bool(args.adapter),
        "requests": len(rows),
        "ttft_ms_p50": statistics.median(r["ttft_ms"] for r in rows),
        "decode_tok_s_mean": round(statistics.mean(r["decode_tok_s"] for r in rows), 2),
        "prompt_tokens_mean": round(statistics.mean(r["prompt_tokens"] for r in rows), 1),
        "peak_gpu_allocated_mb": round(torch.cuda.max_memory_allocated() / 2**20),
        "rows": rows,
    }
    args.out.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
