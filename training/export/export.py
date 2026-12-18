"""Export container entry point.

Runs the module for the given target. No user string is executed as a
command; the target is one of the fixed values in the platform's allowlist.
"""

from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, "/app")

# The directory that holds the `export` PACKAGE is put at the front of sys.path.
#
# Why: when this file runs as a script, Python makes its own directory
# sys.path[0]. In the container that is /app and the package is under
# /app/export, no problem. On the host (local-process) the script is
# training/export/export.py; sys.path[0] becomes training/export and
# `import export.merge_export` finds THIS file itself and fails with
# "'export' is not a package". Putting the package root first makes both
# layouts work the same way.
_HERE = Path(__file__).resolve().parent
_PACKAGE_ROOT = _HERE if (_HERE / "export" / "__init__.py").is_file() else _HERE.parent
sys.path.insert(0, str(_PACKAGE_ROOT))

# In the container the workspace is /workspace; the `local-process` provider
# (Apple Silicon) runs the export on the host and passes the path in the
# WORKSPACE environment variable. Same resolution as reporter.py.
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
    # Unified memory (DGX Spark) safety: per-process CUDA cap.
    # No-op without the variable, and torch is not imported (common/memory_guard.py).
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
