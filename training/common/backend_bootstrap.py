"""Selects the training backend at process start; importing it is enough.

Unsloth must be imported BEFORE transformers / peft / trl. LLM training
scripts load this module with `import common.backend_bootstrap` before those
libraries (followed by `# isort: split`). If the backend is `hf`, nothing is
loaded. Details: `common/training_backend.py`.
"""

from __future__ import annotations

from common import training_backend

BACKEND = training_backend.bootstrap()
