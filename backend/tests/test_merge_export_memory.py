"""A merged export finishes without keeping the model in memory.

`vllm-ready` loads a second copy with vLLM in the same process after the merge.
Live (2026-10-13, RTX 4060 8 GB, Qwen2.5-1.5B): while the merged model held
3.3 GB, vLLM could not allocate lm_head and the export failed with CUDA OOM.
`export_merged` must release the model and empty the CUDA cache after saving
the weights.

The check runs in the export image, on the CPU, with a small random Llama and its
LoRA adapter (no download); the repo's `training/export` is mounted in place of
the image's copy.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from .conftest import requires_docker

REPO = Path(__file__).resolve().parents[2]
IMAGE = "akort/export-merge:1"

CHECK = r"""
import json, sys, weakref
from pathlib import Path
sys.path.insert(0, "/app")
import torch
import transformers
from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

root = Path("/tmp/m")
base_dir, adapter_dir, out = root / "base", root / "adapter", root / "out"
config = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                     num_attention_heads=4, num_key_value_heads=2)
torch.manual_seed(0)
LlamaForCausalLM(config).save_pretrained(base_dir)
vocab = {f"t{i}": i for i in range(63)} | {"[UNK]": 63}
PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="[UNK]")),
                        unk_token="[UNK]").save_pretrained(base_dir)
peft = get_peft_model(LlamaForCausalLM.from_pretrained(base_dir),
                      LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"],
                                 task_type="CAUSAL_LM"))
peft.save_pretrained(adapter_dir)
del peft

from export import merge_export

loaded = []
original = transformers.AutoModelForCausalLM.from_pretrained
def tracked(*args, **kwargs):
    model = original(*args, **kwargs)
    loaded.append(weakref.ref(model))
    return model
transformers.AutoModelForCausalLM.from_pretrained = tracked

emptied = []
real_empty = torch.cuda.empty_cache
torch.cuda.empty_cache = lambda: (emptied.append(True), real_empty())[1]

seen = {}
def upload(local_dir, spec, name, artifact_type):
    seen["alive_at_upload"] = [ref() is not None for ref in loaded]
    seen["files"] = sorted(p.name for p in Path(local_dir).iterdir())
    return {"name": name, "type": artifact_type}

merge_export.OUTPUT_DIR = out
merge_export.fetch_checkpoint = lambda spec, destination: adapter_dir
merge_export.upload_artifact_dir = upload
merge_export.write_license_files = lambda target, spec: None
artifacts = merge_export.export_merged(
    {"base_model": {"local_path": str(base_dir)}, "config": {"dtype": "bfloat16"}}
)
print(json.dumps({**seen, "loaded": len(loaded), "emptied": len(emptied),
                  "artifacts": artifacts}))
"""


def _image_present() -> bool:
    result = subprocess.run(
        ["docker", "image", "inspect", IMAGE],  # noqa: S607
        capture_output=True,
        check=False,
    )
    return result.returncode == 0


@requires_docker
@pytest.mark.integration
@pytest.mark.skipif(not _image_present(), reason=f"{IMAGE} not present locally")
def test_the_merged_model_is_released_before_the_export_returns(tmp_path: Path) -> None:
    script = tmp_path / "check.py"
    script.write_text(CHECK)
    result = subprocess.run(
        [  # noqa: S607
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "--memory",
            "2g",
            "--memory-swap",
            "2g",
            "-v",
            f"{REPO / 'training' / 'export'}:/app/export:ro",
            "-v",
            f"{script}:/check.py:ro",
            "--entrypoint",
            "python3",
            IMAGE,
            "/check.py",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    found = json.loads(result.stdout.strip().splitlines()[-1])
    assert found["loaded"] == 1
    assert found["alive_at_upload"] == [False], "the merged model is still in memory"
    assert found["emptied"] >= 1
    assert "config.json" in found["files"]
    assert any(name.endswith(".safetensors") for name in found["files"])
    assert found["artifacts"] == [{"name": "merged", "type": "merged-model"}]
