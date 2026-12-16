"""Egitim arka ucunu surec basinda secer; import edilmesi yeterlidir.

Unsloth, transformers / peft / trl'den ONCE import edilmelidir. LLM egitim
betikleri bu modulu, o kutuphanelerden once `import common.backend_bootstrap`
ile yukler (ardindan `# isort: split`). Arka uc `hf` ise hicbir sey
yuklenmez. Ayrinti: `common/training_backend.py`.
"""

from __future__ import annotations

from common import training_backend

BACKEND = training_backend.bootstrap()
