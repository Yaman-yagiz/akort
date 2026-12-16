"""Export container giris noktasi.

Hedefe gore ilgili modul calistirilir. Hicbir kullanici dizesi komut olarak
yurutulmez; hedef, platformun allowlist'indeki sabit degerlerden biridir.
"""

from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, "/app")

# `export` PAKETININ bulundugu dizin sys.path'in basina alinir.
#
# Neden gerekli: bu dosya bir betik olarak calistirildiginda Python kendi
# dizinini sys.path[0] yapar. Konteynerde bu /app'tir ve paket /app/export
# altindadir, sorun yok. Host uzerinde (local-process) betik
# training/export/export.py'dir; sys.path[0] = training/export olur ve
# `import export.merge_export` bu dosyanin KENDISINI bulup
# "'export' is not a package" ile duser. Paket kokunu one alarak iki
# yerlesim de ayni sekilde calisir.
_HERE = Path(__file__).resolve().parent
_PACKAGE_ROOT = _HERE if (_HERE / "export" / "__init__.py").is_file() else _HERE.parent
sys.path.insert(0, str(_PACKAGE_ROOT))

# Konteynerde calisma alani /workspace'tir; `local-process` saglayicisi
# (Apple Silicon) export'u host uzerinde calistirir ve yolu WORKSPACE
# ortam degiskeniyle verir. reporter.py ile ayni cozumleme kullanilir.
WORKSPACE = Path(os.environ.get("WORKSPACE", "/workspace"))
EXIT_SUCCESS = 0
EXIT_ERROR = 1

HANDLERS = {
    "adapter-only": "export.merge_export",
    "merged-safetensors": "export.merge_export",
    "gguf": "export.gguf_export",
    "ollama-modelfile": "export.gguf_export",
    "vllm-ready": "export.vllm_export",
    "huggingface-hub": "export.hf_hub_export",
    "bundle-zip": "export.bundle_export",
}


def main() -> int:
    spec = json.loads((WORKSPACE / "config.json").read_text(encoding="utf-8"))
    target = spec.get("target")
    module_name = HANDLERS.get(target)
    if module_name is None:
        print(f"[export] Bilinmeyen hedef: {target}", file=sys.stderr, flush=True)
        return EXIT_ERROR
    # Birlesik bellek (DGX Spark) guvenligi: surec basina CUDA tavani.
    # Degisken yoksa etkisizdir ve torch ice aktarilmaz (common/memory_guard.py).
    from common.memory_guard import apply_cuda_memory_limit, prefer_pread_loading

    apply_cuda_memory_limit()
    prefer_pread_loading()
    try:
        module = __import__(module_name, fromlist=["run"])
        module.run(spec)
    except Exception as exc:
        print(f"[export] HATA: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        traceback.print_exc()
        return EXIT_ERROR
    print("[export] tamamlandi", flush=True)
    return EXIT_SUCCESS


if __name__ == "__main__":
    sys.exit(main())
