"""Resume-from-checkpoint contract - one place for ALL templates.

In a template that declares `supports_resume=True`, "Resume" means restoring
the training STATE (weights, optimizer, scheduler, step counter, RNG). Seen
live (BUG-training-16): the `llm-orpo-lora`, `embedding-finetune`,
`audio-classification` and `asr-whisper-lora` scripts NEVER read the
`resume_from_checkpoint` field; an ORPO run "resuming" from the step-2
checkpoint had loss steps [1, 2, 3, 4] - resume silently turned into
training again from scratch.

The others read it, but if the download came back empty they STILL silently
started from scratch. This module enforces both rules:

  1. If resume is requested, the checkpoint is downloaded and given to the Trainer.
  2. If it cannot be downloaded, or is not a Trainer checkpoint, training
     STOPS and says why: training from scratch under the name "resume" is
     not what the user chose.

The contract is guarded by a static test: every template script with
`supports_resume=True` calls `prepare_resume` and passes the result to
`trainer.train(resume_from_checkpoint=...)`
(`backend/tests/test_template_script_contract.py`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from common.reporter import OUTPUT_DIR, Reporter, download_prefix

TRAINER_STATE = "trainer_state.json"


class ResumeUnavailable(RuntimeError):
    """Resume was requested but the checkpoint cannot be used."""


def _state_file(root: Path) -> Path | None:
    direct = root / TRAINER_STATE
    if direct.is_file():
        return direct
    return next(iter(sorted(root.rglob(TRAINER_STATE))), None)


def prepare_resume(spec: dict[str, Any], reporter: Reporter) -> str | None:
    """Download the resume checkpoint; return the local path to pass to the Trainer.

    None if resume was not requested. If requested and unusable,
    `ResumeUnavailable` - never a silent None.
    """
    prefix = spec.get("resume_from_checkpoint")
    if not prefix:
        return None
    local = OUTPUT_DIR / "resume"
    downloaded = download_prefix(str(prefix), local)
    if not downloaded:
        raise ResumeUnavailable(
            f"Could not download the resume checkpoint, or it is empty: {prefix}. Training "
            "stopped - starting from scratch is not a 'resume' but a new training."
        )
    state_file = _state_file(local)
    if state_file is None:
        raise ResumeUnavailable(
            f"{prefix} is not a training checkpoint (no {TRAINER_STATE}); "
            "the optimizer and step counter cannot be restored."
        )
    try:
        state = json.loads(state_file.read_text(encoding="utf-8"))
        step = int(state.get("global_step") or 0)
    except (ValueError, TypeError) as exc:
        raise ResumeUnavailable(f"Could not read {TRAINER_STATE}: {exc}") from exc
    reporter.log(
        f"Resuming from checkpoint: step {step} ({downloaded} files). "
        "Restoring the optimizer, scheduler and step counter."
    )
    return str(state_file.parent)
