"""Cikarim oturumunun motoru: modeli OpenAI uyumlu bir sunucuda acar.

Platform `config.json`'a yazar (backend/app/workers/inference_runner.py):
  engine              "vllm" | "tensorrt-llm" (NVIDIA) | "transformers" (Mac, MPS / CPU)
                      | "llama.cpp" (GGUF; NVIDIA'da imaj, Mac'te host'taki llama-server)
  served_model_name   istemcilerin `model` alani
  base_model_ref      taban model deposu ya da yolu
  checkpoint_prefix   kayit defterindeki versiyonun agirliklari (S3), yoksa bos;
                      birlestirilmis disa aktarimdan sunulurken onun dizini
  weights_bucket      agirligin kovasi (checkpoint: artifacts, disa aktarim: exports)
  host / port         dinlenecek adres (konteyner agi ya da 127.0.0.1)
  vllm_args           platformun beyaz listeden urettigi vLLM bayraklari
  trtllm_args         TensorRT-LLM: `trtllm-serve` bayraklari (beyaz liste)
  trtllm_options      TensorRT-LLM: LLM API ayarlari (KV onbellegi, dtype); YAML
  llamacpp_args       llama.cpp: `llama-server` bayraklari (beyaz liste)
  llama_server_bin    llama.cpp, host'ta: ikilinin yolu (bos: PATH)
  kv_cache_bytes      vLLM, birlesik bellek: KV onbelleginin boyutu (bayt); verilirse
                      vLLM bellek olcumu yapmaz (bkz. unified_kv_args)

Bayraklar burada YENIDEN denetlenir: listede olmayan bir bayrak motoru
baslatmaz. Komut kabuk olmadan, arguman listesiyle calistirilir.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, "/app")

from common.reporter import WORKSPACE, download_prefix, load_config

# backend/app/services/inference.VLLM_FLAGS ile ayni liste
# (tests/test_inference.py ikisini esitler).
VLLM_FLAGS = frozenset(
    {
        "--max-model-len",
        "--gpu-memory-utilization",
        "--max-num-seqs",
        "--max-num-batched-tokens",
        "--dtype",
        "--kv-cache-dtype",
        "--enable-prefix-caching",
        "--no-enable-prefix-caching",
        "--enable-chunked-prefill",
        "--async-scheduling",
        "--enforce-eager",
        "--language-model-only",
        "--trust-remote-code",
        "--attention-backend",
        "--moe-backend",
        "--speculative-config",
        "--load-format",
        "--reasoning-parser",
        "--tool-call-parser",
        "--enable-auto-tool-choice",
        "--kv-cache-memory-bytes",
    }
)
# backend/app/services/inference.TRTLLM_FLAGS ve TRTLLM_OPTION_KEYS ile ayni
# (tests/test_inference_engines.py esitler).
TRTLLM_FLAGS = frozenset(
    {
        "--max_seq_len",
        "--max_batch_size",
        "--max_num_tokens",
        "--trust_remote_code",
        "--reasoning_parser",
        "--enable_chunked_prefill",
    }
)
TRTLLM_OPTION_KEYS = frozenset({"kv_cache_config", "dtype"})
# backend/app/services/inference.LLAMACPP_FLAGS ile ayni (tests/test_llamacpp_engine.py esitler).
LLAMACPP_FLAGS = frozenset(
    {
        "--ctx-size",
        "--parallel",
        "--n-gpu-layers",
        "--jinja",
        "--cache-type-k",
        "--cache-type-v",
        "--reasoning-format",
        "--batch-size",
        "--ubatch-size",
    }
)
# vLLM'in kabul ettigi LoRA rank degerleri.
LORA_RANKS = (8, 16, 32, 64, 128, 256, 320, 512)


def log(message: str) -> None:
    print(f"[serve] {message}", flush=True)


def resolve_weights(spec: dict[str, Any]) -> tuple[str, Path | None, Path | None]:
    """(taban model referansi, adapter dizini, tam model dizini).

    Istenen agirlik inmezse SESSIZCE taban model sunulmaz: oturum baska bir
    modeli olcmus olurdu.
    """
    base = spec.get("base_model_ref")
    prefix = spec.get("checkpoint_prefix")
    if not prefix:
        if not base:
            raise RuntimeError("Model referansi yok (base_model_ref).")
        return str(base), None, None
    target = WORKSPACE / "model"
    count = download_prefix(str(prefix), target, bucket=spec.get("weights_bucket") or None)
    if not count or not any(target.rglob("*")):
        raise RuntimeError(f"Checkpoint indirilemedi: {prefix}. Taban modele dusulmedi.")
    log(f"Checkpoint indirildi: {count} dosya ({prefix}).")
    adapters = sorted(target.rglob("adapter_config.json"))
    if adapters:
        if not base:
            raise RuntimeError("LoRA adapter'i icin taban model referansi yok.")
        return str(base), adapters[0].parent, None
    configs = sorted(target.rglob("config.json"))
    if configs:
        return str(configs[0].parent), None, configs[0].parent
    raise RuntimeError(
        "Checkpoint'te ne adapter ne tam model var: "
        f"{sorted(p.name for p in target.rglob('*'))[:10]}"
    )


def lora_rank(adapter_dir: Path) -> int:
    """Adapter'in rank'i, vLLM'in kabul ettigi en yakin ust degere yuvarlanir."""
    config = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    rank = int(config.get("r") or 16)
    return next((value for value in LORA_RANKS if value >= rank), LORA_RANKS[-1])


def vllm_argv(spec: dict[str, Any], model: str, adapter_dir: Path | None) -> list[str]:
    extra = [str(arg) for arg in spec.get("vllm_args") or []]
    unknown = [arg for arg in extra if arg.startswith("--") and arg not in VLLM_FLAGS]
    if unknown:
        raise RuntimeError(f"Izin verilmeyen vLLM bayragi: {unknown}")
    served = str(spec["served_model_name"])
    argv = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model,
        "--host",
        str(spec["host"]),
        "--port",
        str(spec["port"]),
        "--tensor-parallel-size",
        "1",
    ]
    if adapter_dir is not None:
        # Istemcinin `model` adi adapter'i secer; taban model ayri adla yayinlanir.
        argv += [
            "--served-model-name",
            f"{served}-base",
            "--enable-lora",
            "--lora-modules",
            f"{served}={adapter_dir}",
            "--max-lora-rank",
            str(lora_rank(adapter_dir)),
        ]
    else:
        argv += ["--served-model-name", served]
    return argv + extra


def llamacpp_argv(spec: dict[str, Any], model: str) -> list[str]:
    """`llama-server` komutu: GGUF dosyasi, adres, istemcinin `model` adi + beyaz liste.

    Ikili konteynerde imajin icindedir (`LLAMA_SERVER_BIN`); Mac'te (local-process)
    host'taki kurulumdur (`brew install llama.cpp`) ya da platformun bildirdigi yol.
    """
    extra = [str(arg) for arg in spec.get("llamacpp_args") or []]
    unknown = [arg for arg in extra if arg.startswith("--") and arg not in LLAMACPP_FLAGS]
    if unknown:
        raise RuntimeError(f"Izin verilmeyen llama.cpp bayragi: {unknown}")
    binary = (
        str(spec.get("llama_server_bin") or "")
        or os.environ.get("LLAMA_SERVER_BIN", "")
        or shutil.which("llama-server")
        or ""
    )
    if not binary or not Path(binary).is_file():
        raise RuntimeError(
            "llama-server bulunamadi. NVIDIA'da imaji derleyin (make build-inference-llamacpp); "
            "Mac'te brew install llama.cpp ya da .env'de LLAMA_SERVER_BIN."
        )
    if not Path(model).is_file():
        raise RuntimeError(f"GGUF dosyasi bulunamadi: {model}")
    return [
        binary,
        "--model",
        model,
        "--host",
        str(spec["host"]),
        "--port",
        str(spec["port"]),
        "--alias",
        str(spec["served_model_name"]),
        *extra,
    ]


def tokenizer_compat(model_dir: Path) -> bool:
    """transformers 5'in yazdigi tokenizer ayarini 4.x'in okuyacagi bicime cevirir.

    TensorRT-LLM 1.2.1 transformers 4.57 ile gelir. transformers 5
    `extra_special_tokens`'i liste olarak yazar; 4.57 sozluk bekler ve
    tokenizer'i hic acamaz (`'list' object has no attribute 'keys'`). Liste
    4.x'in esdegeri `additional_special_tokens`'a tasinir; token kimlikleri
    degismez (canli denetim: Qwen2.5, iki surumde ayni kimlikler).
    """
    path = model_dir / "tokenizer_config.json"
    if not path.exists():
        return False
    config = json.loads(path.read_text(encoding="utf-8"))
    extra = config.get("extra_special_tokens")
    if not isinstance(extra, list):
        return False
    config.pop("extra_special_tokens")
    existing = config.get("additional_special_tokens") or []
    config["additional_special_tokens"] = list(dict.fromkeys([*existing, *extra]))
    path.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    return True


def trtllm_argv(spec: dict[str, Any], model: str, adapter_dir: Path | None) -> list[str]:
    """`trtllm-serve` komutu; LLM API ayarlari is dizinindeki YAML dosyasindan."""
    if adapter_dir is not None:
        raise RuntimeError(
            "TensorRT-LLM LoRA adapter'i sunmaz; birlestirilmis model ya da tam agirlik gerekir."
        )
    extra = [str(arg) for arg in spec.get("trtllm_args") or []]
    unknown = [arg for arg in extra if arg.startswith("--") and arg not in TRTLLM_FLAGS]
    if unknown:
        raise RuntimeError(f"Izin verilmeyen TensorRT-LLM bayragi: {unknown}")
    options = dict(spec.get("trtllm_options") or {})
    unknown_keys = sorted(set(options) - TRTLLM_OPTION_KEYS)
    if unknown_keys:
        raise RuntimeError(f"Izin verilmeyen TensorRT-LLM ayari: {unknown_keys}")
    options_path = WORKSPACE / "trtllm-options.yaml"
    # JSON gecerli bir YAML'dir; ayri bir YAML kutuphanesi gerekmez.
    options_path.write_text(json.dumps(options, indent=2), encoding="utf-8")
    serve_bin = shutil.which("trtllm-serve") or "trtllm-serve"
    return [
        serve_bin,
        "serve",
        model,
        "--host",
        str(spec["host"]),
        "--port",
        str(spec["port"]),
        "--backend",
        "pytorch",
        *extra,
        "--extra_llm_api_options",
        str(options_path),
    ]


# Birlesik bellekte KV ihtiyac kadar: es zamanli dizi x baglam, onek onbellegi
# icin iki kat (backend/app/services/inference_engines.UNIFIED_KV_HEADROOM).
KV_HEADROOM = 2.0
# Agirlik ve KV disinda motorun tuttugu (CUDA baglami, grafikler, derleme).
RUNTIME_RESERVE_BYTES = 2 * 2**30


def _argv_value(argv: list[str], flag: str) -> str | None:
    return argv[argv.index(flag) + 1] if flag in argv[:-1] else None


def _model_file(model: str, name: str) -> dict[str, Any] | None:
    """Modelin kucuk bir JSON dosyasi: yerel dizinden ya da Hub'dan (onbellege)."""
    path = Path(model) / name
    try:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
        if Path(model).exists():
            return None
        from huggingface_hub import hf_hub_download

        return json.loads(Path(hf_hub_download(model, name)).read_text(encoding="utf-8"))
    except Exception as exc:  # dosya yok ya da Hub'a ulasilamadi: olcum yapilir
        log(f"{name} okunamadi ({type(exc).__name__}); KV bayt olarak verilmedi.")
        return None


def local_kv_bytes(spec: dict[str, Any], argv: list[str]) -> int | None:
    """Platform KV'yi veremediyse (katalogda mimari yok) modelin dosyalarindan KV bayti.

    KV token basina `2 x tam dikkat katmani x KV kafasi x kafa boyutu x eleman`;
    hibrit (dogrusal dikkatli) modellerde yalnizca tam dikkat katmanlari sayilir.
    Ihtiyac `max_num_seqs x max_model_len x 2`; paydan agirlik ve calisma alani
    dusulunce kalanla sinirlanir. Hesap kurulamazsa None: vLLM olcer.
    """
    model = _argv_value(argv, "--model")
    seqs = _argv_value(argv, "--max-num-seqs")
    context = _argv_value(argv, "--max-model-len")
    share = _argv_value(argv, "--gpu-memory-utilization")
    if not (model and seqs and context and share):
        return None
    config = _model_file(model, "config.json")
    if not config:
        return None
    text = config.get("text_config") or config
    layers = int(text.get("num_hidden_layers") or 0)
    layer_types = text.get("layer_types") or []
    if layer_types:
        layers = sum(1 for kind in layer_types if "full" in str(kind) or kind == "attention")
    heads = int(text.get("num_attention_heads") or 0)
    kv_heads = int(text.get("num_key_value_heads") or heads)
    hidden = int(text.get("hidden_size") or 0)
    head_dim = int(text.get("head_dim") or (hidden // heads if heads else 0))
    if not (layers and kv_heads and head_dim):
        return None
    element = 1 if (_argv_value(argv, "--kv-cache-dtype") or "auto").startswith("fp8") else 2
    per_token = 2 * layers * kv_heads * head_dim * element
    need = int(per_token * int(seqs) * int(context) * KV_HEADROOM)
    index = _model_file(model, "model.safetensors.index.json") or {}
    weights = int((index.get("metadata") or {}).get("total_size") or 0)
    from common.memory_guard import read_meminfo

    total = (read_meminfo().get("MemTotal") or 0) * 2**20
    # Agirlik boyutu bilinmiyorsa (tek dosyali model) ust sinir yalnizca paydir.
    cap = int(float(share) * total) - weights - RUNTIME_RESERVE_BYTES
    if cap <= 0:
        return None
    kv = min(need, cap)
    log(
        f"KV modelin dosyalarindan: {per_token} bayt/token, ihtiyac {need / 2**30:.1f} GiB, "
        f"paydan kalan {cap / 2**30:.1f} GiB -> {kv / 2**30:.1f} GiB."
    )
    return kv


def unified_kv_args(spec: dict[str, Any], argv: list[str]) -> list[str]:
    """Birlesik bellekte (DGX Spark) vLLM'e KV boyutunu bayt olarak verir.

    vLLM bos bellegi olcerek KV'yi boyutlandirir ve olcum sirasinda bos
    bellek artarsa durur ("Error in memory profiling"). Birlesik bellekte dosya
    onbellegi ve kapanan baska konteynerler bos bellegi her an arttirabilir.
    Canli (2026-10-14, Spark): bos bellek olcum sirasinda 109,09'dan 110,89
    GiB'e cikti ve oturum acilmadi. KV boyutu platformun payindan
    hesaplanmissa olcum hic yapilmaz; acilis denetiminin orani o anki bos
    bellege indirilir (`memory_guard.unified_startup_utilization`).
    """
    if str(os.environ.get("MTP_UNIFIED_MEMORY") or "") != "1":
        return argv
    kv_bytes = spec.get("kv_cache_bytes") or local_kv_bytes(spec, argv)
    if not kv_bytes:
        return argv
    from common.memory_guard import unified_startup_utilization

    out = list(argv)
    if "--gpu-memory-utilization" in out:
        index = out.index("--gpu-memory-utilization") + 1
        requested = float(out[index])
        startup = unified_startup_utilization(requested)
        out[index] = f"{startup:g}"
        log(
            f"Birlesik bellek: KV {int(kv_bytes) / 2**30:.1f} GiB sabit; acilis denetimi "
            f"orani {requested:g} -> {startup:g} (o anki bos bellek)."
        )
    return [*out, "--kv-cache-memory-bytes", str(int(kv_bytes))]


def main() -> int:
    spec = load_config()
    engine = spec.get("engine")
    base, adapter_dir, full_dir = resolve_weights(spec)
    if engine == "vllm":
        model = str(full_dir) if full_dir is not None else base
        argv = unified_kv_args(spec, vllm_argv(spec, model, adapter_dir))
        log("vLLM baslatiliyor: " + " ".join(argv[2:]))
        os.execv(argv[0], argv)  # noqa: S606 - sabit yorumlayici, arguman listesi
    if engine == "tensorrt-llm":
        model = str(full_dir) if full_dir is not None else base
        if full_dir is not None and tokenizer_compat(full_dir):
            log("Tokenizer ayari transformers 4.x bicimine cevrildi (extra_special_tokens).")
        argv = trtllm_argv(spec, model, adapter_dir)
        log("TensorRT-LLM baslatiliyor: " + " ".join(argv[1:]))
        os.execv(argv[0], argv)  # noqa: S606 - sabit ikili, arguman listesi
    if engine == "llama.cpp":
        if adapter_dir is not None or full_dir is not None:
            raise RuntimeError("llama.cpp yalnizca katalogdaki GGUF dosyasini sunar.")
        argv = llamacpp_argv(spec, base)
        log("llama.cpp baslatiliyor: " + " ".join(argv[1:]))
        os.execv(argv[0], argv)  # noqa: S606 - sabit ikili, arguman listesi
    if engine == "transformers":
        from inference.hf_server import serve

        serve(spec, base_ref=base, adapter_dir=adapter_dir, full_dir=full_dir)
        return 0
    raise RuntimeError(f"Bilinmeyen motor: {engine!r}")


if __name__ == "__main__":
    sys.exit(main())
