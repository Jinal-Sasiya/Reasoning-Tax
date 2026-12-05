"""Lightweight OpenAI-compatible inference server for Colab / Kaggle Tesla T4 GPUs.

Loads a single Hugging Face causal LM onto a pinned single GPU using Transformers +
bitsandbytes 4-bit NF4 with FP16 computation and measures pure GPU execution time
via CUDA events separately from server wall-clock duration.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import os
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Sequence

from starlette.requests import Request
from starlette.responses import JSONResponse


@dataclass(frozen=True)
class GenerationResult:
    """Output and exact telemetry from a single server generation call."""

    content: str
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    server_inference_duration_sec: float
    gpu_execution_time_sec: float | None


class InferenceEngine(Protocol):
    """Protocol implemented by the Colab model engine and offline test fakes."""

    model_id: str
    is_loaded: bool

    def load(self) -> None: ...

    def unload(self) -> None: ...

    def generate(
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        max_tokens: int,
        temperature: float,
        top_p: float,
        seed: int | None,
    ) -> GenerationResult: ...


def _format_chat_prompt(
    tokenizer: Any,
    messages: Sequence[Mapping[str, str]],
) -> str:
    """Format OpenAI-style chat messages using the tokenizer's chat template."""
    msg_list = [
        {"role": str(m["role"]), "content": str(m["content"])}
        for m in messages
    ]
    if hasattr(tokenizer, "apply_chat_template") and getattr(
        tokenizer, "chat_template", None
    ):
        return tokenizer.apply_chat_template(
            msg_list,
            tokenize=False,
            add_generation_prompt=True,
        )
    return "\n".join(f"{m['role']}: {m['content']}" for m in msg_list) + "\nassistant:"


class TransformersNF4Engine:
    """Single-model, single-GPU engine using Transformers + bitsandbytes 4-bit NF4."""

    def __init__(self, model_id: str, gpu_id: int = 0) -> None:
        if isinstance(gpu_id, bool) or int(gpu_id) < 0:
            raise ValueError(f"gpu_id must be a non-negative integer, got {gpu_id!r}.")
        self.model_id = model_id
        self.gpu_id = int(gpu_id)
        self.model: Any = None
        self.tokenizer: Any = None
        self.is_loaded = False

    def load(self) -> None:
        """Load tokenizer and 4-bit NF4 model onto pinned GPU with FP16 compute."""
        if self.is_loaded:
            return

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA GPU is required for TransformersNF4Engine, but torch.cuda.is_available() is False."
            )

        if hasattr(torch.cuda, "device_count"):
            device_count = int(torch.cuda.device_count())
            if self.gpu_id >= device_count:
                raise RuntimeError(
                    f"Requested GPU {self.gpu_id}, but only {device_count} CUDA device(s) detected."
                )

        torch.cuda.set_device(self.gpu_id)

        hf_token = os.getenv("HF_TOKEN") or None
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )

        tokenizer = AutoTokenizer.from_pretrained(self.model_id, token=hf_token)
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token_id = tokenizer.eos_token_id

        # Explicit single-GPU device_map prevents accelerate from sharding across 2x T4s.
        model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            quantization_config=quant_config,
            dtype=torch.float16,
            device_map={"": self.gpu_id},
            low_cpu_mem_usage=True,
            token=hf_token,
        )
        model.eval()

        self.tokenizer = tokenizer
        self.model = model
        self.is_loaded = True

    def unload(self) -> None:
        """Release model weights and clear CUDA cache on the pinned GPU."""
        self.model = None
        self.tokenizer = None
        self.is_loaded = False
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                if hasattr(torch.cuda, "set_device"):
                    torch.cuda.set_device(self.gpu_id)
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()
        except ImportError:
            pass

    def generate(
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        max_tokens: int,
        temperature: float,
        top_p: float,
        seed: int | None,
    ) -> GenerationResult:
        """Run inference and record CUDA-event GPU time and server wall-clock duration."""
        if not self.is_loaded or self.model is None or self.tokenizer is None:
            raise RuntimeError("Model engine is not loaded.")

        import torch

        if torch.cuda.is_available() and hasattr(torch.cuda, "set_device"):
            torch.cuda.set_device(self.gpu_id)

        server_start = time.perf_counter()

        prompt_text = _format_chat_prompt(self.tokenizer, messages)
        inputs = self.tokenizer(prompt_text, return_tensors="pt")
        device = getattr(self.model, "device", None) or (
            f"cuda:{self.gpu_id}" if torch.cuda.is_available() else None
        )
        if device is not None:
            inputs = {k: v.to(device) for k, v in inputs.items()}

        prompt_tokens = int(inputs["input_ids"].shape[1])

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": int(max_tokens),
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if temperature <= 0.0:
            gen_kwargs["do_sample"] = False
        else:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = float(temperature)
            gen_kwargs["top_p"] = float(top_p)

        if seed is not None:
            torch.manual_seed(int(seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed))

        gpu_time_sec: float | None = None
        with torch.no_grad():
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                start_event.record()
                output_ids = self.model.generate(**inputs, **gen_kwargs)
                end_event.record()
                torch.cuda.synchronize()
                gpu_time_sec = round(
                    float(start_event.elapsed_time(end_event)) / 1000.0, 6
                )
            else:
                output_ids = self.model.generate(**inputs, **gen_kwargs)

        generated_ids = output_ids[0][prompt_tokens:]
        completion_tokens = int(generated_ids.shape[0])
        total_tokens = prompt_tokens + completion_tokens

        eos_id = self.tokenizer.eos_token_id
        ended_with_eos = (
            completion_tokens > 0
            and eos_id is not None
            and int(generated_ids[-1].item()) == int(eos_id)
        )
        finish_reason = (
            "length"
            if completion_tokens >= int(max_tokens) and not ended_with_eos
            else "stop"
        )

        content = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        server_duration_sec = round(time.perf_counter() - server_start, 6)

        return GenerationResult(
            content=content,
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            server_inference_duration_sec=server_duration_sec,
            gpu_execution_time_sec=gpu_time_sec,
        )


def _validate_chat_payload(body: Any) -> tuple[list[dict[str, str]], int, float, float, int | None]:
    """Validate incoming OpenAI-compatible chat completion JSON payload."""
    if not isinstance(body, Mapping):
        raise ValueError("Request body must be a JSON object.")

    raw_messages = body.get("messages")
    if not isinstance(raw_messages, list) or len(raw_messages) == 0:
        raise ValueError("'messages' must be a non-empty list.")

    messages: list[dict[str, str]] = []
    for item in raw_messages:
        if not isinstance(item, Mapping):
            raise ValueError("Each message entry must be an object.")
        role = item.get("role")
        content = item.get("content")
        if not isinstance(role, str) or not role.strip():
            raise ValueError("Message 'role' must be a non-empty string.")
        if not isinstance(content, str):
            raise ValueError("Message 'content' must be a string.")
        messages.append({"role": role.strip(), "content": content})

    raw_max_tokens = body.get("max_tokens", 256)
    if isinstance(raw_max_tokens, bool) or not isinstance(raw_max_tokens, int) or raw_max_tokens <= 0:
        raise ValueError("'max_tokens' must be a positive integer.")

    raw_temp = body.get("temperature", 0.0)
    if isinstance(raw_temp, bool) or not isinstance(raw_temp, (int, float)) or float(raw_temp) < 0.0:
        raise ValueError("'temperature' must be a non-negative number.")

    raw_top_p = body.get("top_p", 1.0)
    if (
        isinstance(raw_top_p, bool)
        or not isinstance(raw_top_p, (int, float))
        or not (0.0 < float(raw_top_p) <= 1.0)
    ):
        raise ValueError("'top_p' must be in (0.0, 1.0].")

    raw_seed = body.get("seed")
    if raw_seed is not None and (isinstance(raw_seed, bool) or not isinstance(raw_seed, int)):
        raise ValueError("'seed' must be an integer or null.")

    return messages, raw_max_tokens, float(raw_temp), float(raw_top_p), raw_seed


def handle_health_request(engine: InferenceEngine) -> tuple[int, dict[str, Any]]:
    """Evaluate engine readiness and return (http_status, response_dict)."""
    gpu_id = getattr(engine, "gpu_id", 0)
    if not engine.is_loaded:
        return 503, {
            "status": "loading",
            "model": engine.model_id,
            "loaded": False,
            "gpu_id": gpu_id,
        }
    return 200, {
        "status": "ok",
        "model": engine.model_id,
        "loaded": True,
        "gpu_id": gpu_id,
        "quantization": "bitsandbytes_4bit_nf4",
        "compute_dtype": "float16",
    }


def handle_chat_completion_payload(
    engine: InferenceEngine,
    body: Any,
) -> tuple[int, dict[str, Any]]:
    """Validate and execute one OpenAI-compatible chat completion request."""
    if not engine.is_loaded:
        return 503, {"error": {"message": "Model is not loaded yet."}}

    try:
        messages, max_tokens, temperature, top_p, seed = _validate_chat_payload(body)
    except ValueError as exc:
        return 422, {"error": {"message": str(exc)}}

    try:
        result = engine.generate(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
        )
    except Exception as exc:
        return 500, {
            "error": {"message": f"Generation failed: {exc.__class__.__name__}: {exc}"}
        }

    return 200, {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": engine.model_id,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": result.content,
                },
                "finish_reason": result.finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "total_tokens": result.total_tokens,
        },
        "metrics": {
            "server_inference_duration_sec": result.server_inference_duration_sec,
            "gpu_execution_time_sec": result.gpu_execution_time_sec,
        },
    }


def create_app(
    engine: InferenceEngine,
    *,
    manage_lifecycle: bool = True,
) -> Any:
    """Construct the ASGI app (FastAPI when installed, Starlette fallback otherwise)."""
    lock = asyncio.Lock()

    async def health_endpoint(request: Request) -> JSONResponse:
        status, payload = handle_health_request(engine)
        return JSONResponse(payload, status_code=status)

    async def chat_completions_endpoint(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except (ValueError, json.JSONDecodeError):
            return JSONResponse(
                {"error": {"message": "Malformed JSON request body."}},
                status_code=400,
            )

        async with lock:
            status, payload = await asyncio.to_thread(
                handle_chat_completion_payload, engine, body
            )
        return JSONResponse(payload, status_code=status)

    @asynccontextmanager
    async def lifespan(_app: Any):
        if manage_lifecycle and not engine.is_loaded:
            engine.load()
        try:
            yield
        finally:
            if manage_lifecycle:
                engine.unload()

    try:
        from fastapi import FastAPI

        app = FastAPI(title="Reasoning-Tax Colab T4 Inference Server", lifespan=lifespan)
        app.add_api_route("/health", health_endpoint, methods=["GET"])
        app.add_api_route(
            "/v1/chat/completions", chat_completions_endpoint, methods=["POST"]
        )
        return app
    except ImportError:
        from starlette.applications import Starlette
        from starlette.routing import Route

        return Starlette(
            routes=[
                Route("/health", health_endpoint, methods=["GET"]),
                Route(
                    "/v1/chat/completions",
                    chat_completions_endpoint,
                    methods=["POST"],
                ),
            ],
            lifespan=lifespan,
        )


def main() -> None:
    """CLI entry point to start the T4 inference server for one model."""
    parser = argparse.ArgumentParser(
        description="Start localhost OpenAI-compatible 4-bit NF4 server for one model."
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Hugging Face model repository ID (e.g., Qwen/Qwen2.5-1.5B-Instruct).",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--gpu-id",
        type=int,
        default=0,
        help="CUDA GPU index to pin for single-GPU inference (default: 0).",
    )
    args = parser.parse_args()

    import uvicorn

    engine = TransformersNF4Engine(model_id=args.model, gpu_id=args.gpu_id)
    app = create_app(engine, manage_lifecycle=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
