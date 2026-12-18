"""transformers engine: an OpenAI-compatible subset (Apple Silicon MPS, CUDA or CPU).

For trying, measuring and evaluating the model on a machine where vLLM does
not run (Mac). Requests are handled ONE AT A TIME (a single generation
lock): there is no concurrency gain, and capacity measurement shows this
as it is.

Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions,
POST /v1/completions (streaming and non-streaming; `usage`, `stream_options`,
`ignore_eos`, `stop`, `temperature`, `top_p`, `max_tokens`).
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    StoppingCriteria,
    StoppingCriteriaList,
    TextIteratorStreamer,
)

# The HTTP layer has no torch and is tested separately (backend/tests/test_inference_http.py).
from inference.openai_http import RequestError, log, make_handler


def _device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _dtype(name: str, device: str) -> torch.dtype:
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    # auto: bf16 on an accelerator, fp32 on CPU.
    return torch.float32 if device == "cpu" else torch.bfloat16


class _StopOnText(StoppingCriteria):
    """Stops when one of the requested strings appears at the end of the generated text."""

    def __init__(self, tokenizer: Any, prompt_length: int, stops: list[str]) -> None:
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length
        self.stops = stops

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor, **kwargs: Any) -> bool:
        tail = self.tokenizer.decode(
            input_ids[0][self.prompt_length :][-32:], skip_special_tokens=True
        )
        return any(stop in tail for stop in self.stops)


@dataclass(slots=True)
class Prepared:
    """Validated request: generation options and stop strings."""

    input_ids: torch.Tensor
    prompt_tokens: int
    options: dict[str, Any]
    stops: list[str]


class Engine:
    def __init__(
        self,
        spec: dict[str, Any],
        *,
        base_ref: str,
        adapter_dir: Path | None,
        full_dir: Path | None,
    ) -> None:
        self.name = str(spec["served_model_name"])
        self.max_model_len = int(spec.get("max_model_len") or 4096)
        self.device = _device()
        dtype = _dtype(str(spec.get("dtype") or "auto"), self.device)
        token = os.environ.get("HF_TOKEN") or None
        trust = bool(spec.get("trust_remote_code"))
        model_ref = str(full_dir) if full_dir is not None else base_ref
        tokenizer_ref = model_ref
        if adapter_dir is not None and (adapter_dir / "tokenizer_config.json").exists():
            tokenizer_ref = str(adapter_dir)
        started = time.monotonic()
        log(f"Loading the model: {model_ref} ({self.device}, {dtype})")
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_ref, token=token, trust_remote_code=trust
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            model_ref, dtype=dtype, token=token, trust_remote_code=trust
        )
        if adapter_dir is not None:
            from peft import PeftModel

            # Merged weights: no per-request adapter cost.
            model = PeftModel.from_pretrained(model, str(adapter_dir)).merge_and_unload()
            log(f"Merged the LoRA adapter: {adapter_dir}")
        self.model = model.to(self.device)
        self.model.eval()
        self.lock = threading.Lock()
        log(f"Model ready ({time.monotonic() - started:.1f} s).")

    # --- Request -------------------------------------------------------------

    def encode_chat(self, messages: Any) -> torch.Tensor:
        if not isinstance(messages, list) or not messages:
            raise RequestError("messages must be a non-empty list.")
        cleaned = []
        for message in messages:
            if not isinstance(message, dict) or "role" not in message:
                raise RequestError("Every message must have a 'role' field.")
            content = message.get("content")
            if isinstance(content, list):
                # Multi-part content: text parts only (images are not supported).
                content = "".join(
                    str(part.get("text", "")) for part in content if isinstance(part, dict)
                )
            cleaned.append({"role": str(message["role"]), "content": str(content or "")})
        text = self.tokenizer.apply_chat_template(
            cleaned, tokenize=False, add_generation_prompt=True
        )
        return self.encode_text(str(text))

    def encode_text(self, text: str) -> torch.Tensor:
        ids = self.tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
        return ids

    def _options(self, body: dict[str, Any], prompt_tokens: int) -> dict[str, Any]:
        max_tokens = body.get("max_tokens", body.get("max_completion_tokens", 256))
        if not isinstance(max_tokens, int) or max_tokens < 1:
            raise RequestError("max_tokens must be a positive integer.")
        if prompt_tokens + max_tokens > self.max_model_len:
            raise RequestError(
                f"Prompt ({prompt_tokens}) + max_tokens ({max_tokens}) exceeds the maximum "
                f"length ({self.max_model_len})."
            )
        temperature = float(body.get("temperature", 1.0) or 0.0)
        options: dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "do_sample": temperature > 0,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if temperature > 0:
            options["temperature"] = temperature
            options["top_p"] = float(body.get("top_p", 1.0))
        if body.get("ignore_eos"):
            options["min_new_tokens"] = max_tokens
        return options

    @staticmethod
    def _stops(body: dict[str, Any]) -> list[str]:
        stop = body.get("stop")
        if stop is None:
            return []
        values = [stop] if isinstance(stop, str) else list(stop)
        return [str(value) for value in values if value][:4]

    def prepare(self, body: dict[str, Any], input_ids: torch.Tensor) -> Prepared:
        """Validate the request (context, max_tokens); RequestError if invalid."""
        prompt_tokens = int(input_ids.shape[1])
        return Prepared(
            input_ids=input_ids,
            prompt_tokens=prompt_tokens,
            options=self._options(body, prompt_tokens),
            stops=self._stops(body),
        )

    def generate(self, prepared: Prepared, on_text: Any = None) -> tuple[str, int, int, str]:
        """(text, prompt tokens, generated tokens, finish reason)."""
        input_ids = prepared.input_ids
        prompt_tokens = prepared.prompt_tokens
        options = dict(prepared.options)
        stops = prepared.stops
        if stops:
            options["stopping_criteria"] = StoppingCriteriaList(
                [_StopOnText(self.tokenizer, prompt_tokens, stops)]
            )
        input_ids = input_ids.to(self.device)
        attention = torch.ones_like(input_ids)
        with self.lock:
            if on_text is None:
                with torch.no_grad():
                    output = self.model.generate(
                        input_ids=input_ids, attention_mask=attention, **options
                    )
                generated = output[0][prompt_tokens:]
                text = self.tokenizer.decode(generated, skip_special_tokens=True)
                completion_tokens = int(generated.shape[0])
            else:
                streamer = TextIteratorStreamer(
                    self.tokenizer, skip_prompt=True, skip_special_tokens=True
                )
                holder: dict[str, Any] = {}

                def run() -> None:
                    with torch.no_grad():
                        holder["output"] = self.model.generate(
                            input_ids=input_ids,
                            attention_mask=attention,
                            streamer=streamer,
                            **options,
                        )

                worker = threading.Thread(target=run, daemon=True)
                worker.start()
                pieces: list[str] = []
                for piece in streamer:
                    if piece:
                        pieces.append(piece)
                        on_text(piece)
                worker.join()
                text = "".join(pieces)
                completion_tokens = int(holder["output"][0].shape[0]) - prompt_tokens
        for stop in stops:
            if stop in text:
                text = text[: text.index(stop)]
        finish = "length" if completion_tokens >= options["max_new_tokens"] else "stop"
        return text, prompt_tokens, completion_tokens, finish


def serve(
    spec: dict[str, Any],
    *,
    base_ref: str,
    adapter_dir: Path | None,
    full_dir: Path | None,
) -> None:
    engine = Engine(spec, base_ref=base_ref, adapter_dir=adapter_dir, full_dir=full_dir)
    host, port = str(spec["host"]), int(spec["port"])
    server = ThreadingHTTPServer((host, port), make_handler(engine))
    server.daemon_threads = True
    # The health endpoint listens only after the model has loaded: "ready" is really ready.
    log(f"Listening: http://{host}:{port} (model: {engine.name}, device: {engine.device})")
    server.serve_forever()
