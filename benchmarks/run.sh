#!/usr/bin/env bash
# Benchmark of Akort against the plain libraries: all steps in order.
#
#   BENCH=/srv/bench benchmarks/run.sh <step>
#
# Steps: data, platform, pure, score, serve-vllm, serve-platform, serve-trtllm,
# serve-hf. Each step writes its output under $BENCH; `report.py` reads them all.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=$PWD
BENCH="${BENCH:?BENCH dizinini verin (veri ve ciktilar)}"
PY="${PY:-$REPO/backend/.venv/bin/python}"
MODEL="${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"
# The plain arms' own HF cache: the platform's is not written to; deleted when done.
HF_CACHE_VOLUME="${HF_CACHE_VOLUME:-akort-bench-hf}"
SFT_IMAGE="${SFT_IMAGE:-akort/training-llm-sft-lora:1}"
UNSLOTH_IMAGE="${UNSLOTH_IMAGE:-akort/training-llm-sft-lora-unsloth:1}"
VLLM_IMAGE="${VLLM_IMAGE:-akort/inference-vllm:1}"
MEMORY="${MEMORY:-6g}"
mkdir -p "$BENCH"

# The plain script's flags from the platform job's resolved configuration.
recipe_flags() {
  "$PY" - "$BENCH/state.json" "$1" <<'EOF'
import json, sys
state = json.load(open(sys.argv[1]))
config = state["jobs"][sys.argv[2]]["job"]["config_json"]
flags = {
    "--epochs": config["num_epochs"], "--lr": config["learning_rate"],
    "--batch": config["per_device_batch_size"],
    "--grad-accum": config["gradient_accumulation_steps"],
    "--max-length": config["max_seq_length"], "--lora-r": config["lora_r"],
    "--lora-alpha": config["lora_alpha"], "--warmup": config["warmup_ratio"],
    "--optim": config["optim"], "--eval-steps": config["eval_every_n_steps"],
    "--seed": config["seed"],
}
if config.get("lora_dropout") is not None:
    flags["--lora-dropout"] = config["lora_dropout"]
print(" ".join(f"{k} {v}" for k, v in flags.items()))
EOF
}

run_gpu() {
  local image=$1; shift
  # The images run as uid 1000 (trainer); a new volume is owned by root.
  docker volume create "$HF_CACHE_VOLUME" >/dev/null
  docker run --rm -v "$HF_CACHE_VOLUME:/c" alpine:3 chown 1000:1000 /c
  docker run --rm --gpus all --memory "$MEMORY" --memory-swap "$MEMORY" --shm-size 2g \
    -e HF_HOME=/cache/hf \
    -v "$HF_CACHE_VOLUME:/cache/hf" -v "$BENCH:/bench" -v "$REPO/benchmarks:/code:ro" \
    --entrypoint python3 "$image" "$@"
}

case "${1:-}" in
  data)
    "$PY" benchmarks/prepare_data.py --out "$BENCH/data" --backend backend
    "$PY" benchmarks/platform_arm.py --backend backend --data "$BENCH/data" \
      --state "$BENCH/state.json" setup
    ;;
  platform)
    for arm in hf unsloth; do
      "$PY" benchmarks/platform_arm.py --backend backend --data "$BENCH/data" \
        --state "$BENCH/state.json" train --name "$arm" \
        --config "{\"num_epochs\": 1, \"training_backend\": \"$arm\"}"
      "$PY" benchmarks/platform_arm.py --backend backend --data "$BENCH/data" \
        --state "$BENCH/state.json" download --name "$arm" --dest "$BENCH/adapters/platform-$arm"
    done
    ;;
  pure)
    mkdir -p "$BENCH/runs"
    # shellcheck disable=SC2046
    run_gpu "$SFT_IMAGE" /code/pure_trl_sft.py --model "$MODEL" --data /bench/data \
      --out /bench/runs/pure-trl $(recipe_flags hf)
    # shellcheck disable=SC2046
    run_gpu "$UNSLOTH_IMAGE" /code/pure_unsloth_sft.py --model "$MODEL" --data /bench/data \
      --out /bench/runs/pure-unsloth $(recipe_flags unsloth)
    ;;
  score)
    run_gpu "$VLLM_IMAGE" /code/score.py --model "$MODEL" --test /bench/data/test.jsonl \
      --adapter platform-hf=/bench/adapters/platform-hf \
      --adapter platform-unsloth=/bench/adapters/platform-unsloth \
      --adapter pure-trl=/bench/runs/pure-trl/adapter \
      --adapter pure-unsloth=/bench/runs/pure-unsloth/adapter \
      --out /bench/scores.json
    ;;
  merge)
    # Merged model: plain vLLM and TensorRT-LLM serve the same weights.
    docker run --rm --gpus all --memory "$MEMORY" --memory-swap "$MEMORY" -e HF_HOME=/cache/hf       -v "$HF_CACHE_VOLUME:/cache/hf" -v "$BENCH:/bench" --entrypoint python3 "$SFT_IMAGE" -c "
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
base = AutoModelForCausalLM.from_pretrained('$MODEL', dtype=torch.bfloat16)
PeftModel.from_pretrained(base, '/bench/adapters/platform-hf').merge_and_unload().save_pretrained('/bench/models/merged')
AutoTokenizer.from_pretrained('$MODEL').save_pretrained('/bench/models/merged')"
    ;;
  serve-platform)
    mkdir -p "$BENCH/serving"
    "$PY" benchmarks/platform_arm.py --backend backend --data "$BENCH/data"       --state "$BENCH/state.json" serve --name hf --out "$BENCH/serving/platform-session.json"
    ;;
  serve-vllm)
    mkdir -p "$BENCH/serving"
    for kind in lora merged; do
      if [ "$kind" = lora ]; then
        args=(serve "$MODEL" --enable-lora --lora-modules bench=/adapter --max-lora-rank 16)
        name=bench
      else
        args=(serve /model --served-model-name merged)
        name=merged
      fi
      docker run -d --name bench-vllm --gpus all --memory "$MEMORY" --memory-swap "$MEMORY"         --shm-size 2g -p 127.0.0.1:8001:8000 -e HF_HOME=/cache/hf -v "$HF_CACHE_VOLUME:/cache/hf"         -v "$BENCH/adapters/platform-hf:/adapter:ro" -v "$BENCH/models/merged:/model:ro"         --entrypoint vllm "$VLLM_IMAGE" "${args[@]}" --host 0.0.0.0 --port 8000         --max-model-len 4096 --gpu-memory-utilization 0.6 --max-num-seqs 8         --enable-prefix-caching --enable-chunked-prefill >/dev/null
      until curl -sf http://127.0.0.1:8001/health >/dev/null; do sleep 2; done
      "$PY" benchmarks/loadgen.py --backend backend --url http://127.0.0.1:8001 --model "$name"         --out "$BENCH/serving/vllm-$kind.json"
      docker rm -f bench-vllm >/dev/null
    done
    ;;
  serve-hf)
    mkdir -p "$BENCH/serving"
    run_gpu "$SFT_IMAGE" /code/hf_generate.py --model /bench/models/merged       --out /bench/serving/hf-generate.json
    ;;
  serve-trtllm)
    # TensorRT-LLM 1.2.1 pip install (the prebuilt image is ~21 GB compressed). FlashInfer
    # kernels are compiled at run time: nvcc and the CUDA development headers are needed.
    # TRT-LLM's transformers 4.57 cannot read a tokenizer saved by transformers 5;
    # the tokenizer is taken from the original repo.
    mkdir -p "$BENCH/serving"
    docker run -d --name bench-trtllm --gpus all --memory 7g --memory-swap 7g --shm-size 2g       -p 127.0.0.1:8003:8000 -v "$BENCH:/bench" -v "$REPO/benchmarks:/code:ro"       nvidia/cuda:13.0.3-runtime-ubuntu24.04 sleep infinity >/dev/null
    docker exec bench-trtllm sh /code/trtllm_env.sh
    docker exec -d bench-trtllm sh -c 'export PATH=/venv/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda; exec trtllm-serve /bench/models/merged --tokenizer '"$MODEL"' --host 0.0.0.0 --port 8000 --backend pytorch --max_batch_size 8 --max_num_tokens 4096 --max_seq_len 4096 --kv_cache_free_gpu_memory_fraction 0.4 > /bench/trtllm-serve.log 2>&1'
    until curl -sf http://127.0.0.1:8003/health >/dev/null; do sleep 5; done
    "$PY" benchmarks/loadgen.py --backend backend --url http://127.0.0.1:8003 --model merged       --out "$BENCH/serving/trtllm-merged.json"
    docker rm -f bench-trtllm >/dev/null
    ;;
  report)
    "$PY" benchmarks/report.py --bench "$BENCH" --out "$BENCH/summary.json"
    ;;
  *)
    echo "kullanim: BENCH=<dizin> $0 data|platform|pure|score|merge|serve-platform|serve-vllm|serve-hf|serve-trtllm|report" >&2
    exit 2
    ;;
esac
