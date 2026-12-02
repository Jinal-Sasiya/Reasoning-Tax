"""Provider-independent LLM inference client for The Reasoning Tax."""

from __future__ import annotations

import os
import random
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

import httpx
import yaml
from dotenv import load_dotenv

try:
    from src.response_parser import parse_response
except ImportError:  # pragma: no cover
    from response_parser import parse_response

DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_CONFIG_PATH = DEFAULT_PROJECT_ROOT / "configs" / "models.yaml"


class InferenceError(Exception):
    """Base exception for inference client failures."""


class ConfigurationError(InferenceError):
    """Raised when model, provider, or environment configuration is invalid."""


class AuthenticationError(InferenceError):
    """Raised on HTTP 401/403 authentication or gating failures."""


class NonRetryableAPIError(InferenceError):
    """Raised on non-retryable 4xx HTTP responses."""


class RetryableAPIError(InferenceError):
    """Raised when a retryable HTTP error persists after all retry attempts."""


class ResponseValidationError(InferenceError):
    """Raised when an API response is malformed JSON or has empty/invalid content."""


class InferenceTimeoutError(InferenceError):
    """Raised when HTTP requests time out across all retry attempts."""


@dataclass(frozen=True)
class InferenceRequest:
    """Provider-agnostic request payload for a single LLM inference call."""

    prompt: str
    model_id: str
    strategy: str = "direct"
    provider: str | None = None
    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    seed: int | None = None
    system_prompt: str | None = None
    question_id: str | None = None
    extra_params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class InferenceResponse:
    """Provider-agnostic normalized response and telemetry record."""

    model_id: str
    resolved_model_version: str | None
    provider: str
    strategy: str
    raw_text: str
    final_answer: str | None
    reasoning_text: str | None
    answer_extracted: bool
    finish_reason: str | None
    is_truncated: bool
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    usage_available: bool
    client_response_latency_sec: float
    server_inference_duration_sec: float | None
    gpu_execution_time_sec: float | None
    estimated_monetary_cost_usd: float | None
    question_id: str | None = None
    attempts: int = 1
    raw_metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the response and telemetry to a plain dictionary."""
        return asdict(self)


class BaseLLMClient(ABC):
    """Abstract interface implemented by all LLM inference backends."""

    @abstractmethod
    def generate(self, request: InferenceRequest) -> InferenceResponse:
        """Execute a single inference request and return structured telemetry."""

    @abstractmethod
    def close(self) -> None:
        """Release any underlying network or client resources."""

    def __enter__(self) -> BaseLLMClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _is_valid_int(value: Any) -> bool:
    """Return True if value is an integer and not a boolean."""
    return isinstance(value, int) and not isinstance(value, bool)


def _to_non_negative_float(value: Any) -> float | None:
    """Convert numeric value to non-negative float, returning None if invalid."""
    if isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if parsed < 0:
        return None
    return parsed


def _normalize_strategy_for_limits(strategy: str) -> str:
    """Map strategy aliases ('cot' -> 'reasoning') for token budget lookup."""
    normalized = strategy.strip().lower()
    if normalized == "cot":
        return "reasoning"
    if normalized in ("direct", "reasoning"):
        return normalized
    raise ConfigurationError(
        f"Unsupported strategy '{strategy}'. Expected 'direct', 'reasoning', or 'cot'."
    )


def load_models_config(
    models_config_path: Path | str | None = None,
) -> dict[str, Any]:
    """Load and return the YAML model and provider configuration."""
    path = (
        Path(models_config_path)
        if models_config_path is not None
        else DEFAULT_MODELS_CONFIG_PATH
    )
    if not path.exists():
        raise ConfigurationError(f"Models configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict) or "models" not in data or "providers" not in data:
        raise ConfigurationError(f"Invalid models configuration format in: {path}")
    return data


def _find_model_entry(config: Mapping[str, Any], model_id: str) -> dict[str, Any]:
    """Locate a model config entry by its 'id' or 'hf_repo'."""
    target = model_id.strip()
    for entry in config.get("models", []):
        if entry.get("id") == target or entry.get("hf_repo") == target:
            return dict(entry)
    available = [m.get("id") for m in config.get("models", [])]
    raise ConfigurationError(
        f"Unknown model_id '{model_id}'. Available models: {available}."
    )


class OpenAICompatibleClient(BaseLLMClient):
    """Unified client for OpenAI-compatible chat/completions endpoints.

    Supports hosted GPU servers (vLLM/SGLang), OpenRouter, and local Ollama.
    """

    def __init__(
        self,
        *,
        model_id: str,
        provider_name: str,
        provider_model_id: str,
        base_url: str,
        api_key: str | None = None,
        inference_defaults: Mapping[str, Any] | None = None,
        retry_policy: Mapping[str, Any] | None = None,
        cost_model: Mapping[str, Any] | None = None,
        provider_config: Mapping[str, Any] | None = None,
        http_client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        if not base_url or not isinstance(base_url, str):
            raise ConfigurationError("base_url must be a non-empty string.")
        if not provider_model_id or not isinstance(provider_model_id, str):
            raise ConfigurationError("provider_model_id must be a non-empty string.")

        self.model_id = model_id
        self.provider_name = provider_name
        self.provider_model_id = provider_model_id
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self.inference_defaults = dict(inference_defaults or {})
        self.retry_policy = dict(retry_policy or {})
        self.cost_model = dict(cost_model or {})
        self.provider_config = dict(provider_config or {})

        self.timeout_sec = float(self.inference_defaults.get("timeout_sec", 60.0))
        self._owns_http_client = http_client is None
        self._http_client = (
            http_client
            if http_client is not None
            else httpx.Client(timeout=self.timeout_sec)
        )
        self._sleep_fn = sleep_fn if sleep_fn is not None else time.sleep

    def __repr__(self) -> str:
        # Never include API keys or auth headers in repr/logs.
        return (
            f"OpenAICompatibleClient(model_id={self.model_id!r}, "
            f"provider={self.provider_name!r}, base_url={self.base_url!r})"
        )

    def close(self) -> None:
        """Close the HTTP client if owned by this instance."""
        if self._owns_http_client:
            self._http_client.close()

    def _build_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def _build_payload(self, request: InferenceRequest) -> dict[str, Any]:
        if not isinstance(request.prompt, str) or not request.prompt.strip():
            raise ValueError("InferenceRequest.prompt must be a non-empty string.")

        strategy_key = _normalize_strategy_for_limits(request.strategy)
        max_tokens_map = self.inference_defaults.get("max_tokens", {})
        default_max_tokens = max_tokens_map.get(strategy_key, 256)

        messages: list[dict[str, str]] = []
        if request.system_prompt and request.system_prompt.strip():
            messages.append(
                {"role": "system", "content": request.system_prompt.strip()}
            )
        messages.append({"role": "user", "content": request.prompt})

        payload: dict[str, Any] = {
            "model": self.provider_model_id,
            "messages": messages,
            "temperature": (
                request.temperature
                if request.temperature is not None
                else float(self.inference_defaults.get("temperature", 0.0))
            ),
            "top_p": (
                request.top_p
                if request.top_p is not None
                else float(self.inference_defaults.get("top_p", 1.0))
            ),
            "max_tokens": (
                request.max_tokens
                if request.max_tokens is not None
                else int(default_max_tokens)
            ),
        }

        seed = (
            request.seed
            if request.seed is not None
            else self.inference_defaults.get("seed")
        )
        if seed is not None:
            payload["seed"] = int(seed)

        if request.extra_params:
            payload.update(request.extra_params)

        return payload

    def _compute_backoff(
        self, attempt: int, response: httpx.Response | None = None
    ) -> float:
        if response is not None:
            retry_after = response.headers.get("Retry-After")
            if retry_after is not None:
                parsed = _to_non_negative_float(retry_after.strip())
                if parsed is not None:
                    max_cap = float(self.retry_policy.get("max_backoff_sec", 30.0))
                    return min(parsed, max_cap)

        initial = float(self.retry_policy.get("initial_backoff_sec", 1.0))
        multiplier = float(self.retry_policy.get("backoff_multiplier", 2.0))
        max_cap = float(self.retry_policy.get("max_backoff_sec", 30.0))
        jitter = float(self.retry_policy.get("jitter_sec", 0.5))

        base_delay = min(max_cap, initial * (multiplier ** attempt))
        jitter_delay = random.uniform(0.0, jitter) if jitter > 0 else 0.0
        return min(max_cap, base_delay + jitter_delay)

    @staticmethod
    def _extract_usage_tokens(
        payload: Mapping[str, Any],
    ) -> tuple[int | None, int | None, int | None, bool, str]:
        usage = payload.get("usage")
        if not isinstance(usage, Mapping):
            return None, None, None, False, "missing"

        raw_in = usage.get("prompt_tokens")
        raw_out = usage.get("completion_tokens")
        raw_total = usage.get("total_tokens")

        input_tokens = raw_in if _is_valid_int(raw_in) and raw_in >= 0 else None
        output_tokens = raw_out if _is_valid_int(raw_out) and raw_out >= 0 else None
        total_tokens = (
            raw_total if _is_valid_int(raw_total) and raw_total >= 0 else None
        )

        if total_tokens is None and input_tokens is not None and output_tokens is not None:
            total_tokens = input_tokens + output_tokens

        usage_available = input_tokens is not None or output_tokens is not None
        source = "api_reported" if usage_available else "missing"
        return input_tokens, output_tokens, total_tokens, usage_available, source

    @staticmethod
    def _extract_timing_metrics(
        payload: Mapping[str, Any], headers: httpx.Headers
    ) -> tuple[float | None, float | None]:
        """Extract explicit server duration and GPU execution time when exposed.

        Returns (server_inference_duration_sec, gpu_execution_time_sec).
        Never equates client latency to GPU execution time.
        """
        server_duration: float | None = None
        gpu_time: float | None = None

        metrics = payload.get("metrics")
        timings = payload.get("timings")

        # Server-side inference duration candidates
        for sec_val in (
            payload.get("server_inference_duration_sec"),
            metrics.get("server_inference_duration_sec")
            if isinstance(metrics, Mapping)
            else None,
            metrics.get("inference_duration_sec")
            if isinstance(metrics, Mapping)
            else None,
            headers.get("x-server-duration-sec"),
            headers.get("x-inference-time-sec"),
        ):
            parsed = _to_non_negative_float(sec_val)
            if parsed is not None:
                server_duration = parsed
                break

        if server_duration is None:
            ms_header = _to_non_negative_float(headers.get("x-processing-time-ms"))
            if ms_header is not None:
                server_duration = ms_header / 1000.0
            elif isinstance(timings, Mapping):
                prompt_ms = _to_non_negative_float(timings.get("prompt_ms"))
                pred_ms = _to_non_negative_float(timings.get("predicted_ms"))
                if prompt_ms is not None and pred_ms is not None:
                    server_duration = (prompt_ms + pred_ms) / 1000.0
            elif payload.get("total_duration") is not None:
                # Ollama-style nanosecond duration
                ns_total = _to_non_negative_float(payload.get("total_duration"))
                if ns_total is not None:
                    server_duration = ns_total / 1_000_000_000.0

        # Actual GPU execution time candidates (only when explicitly reported)
        for gpu_sec_val in (
            payload.get("gpu_execution_time_sec"),
            metrics.get("gpu_execution_time_sec")
            if isinstance(metrics, Mapping)
            else None,
            timings.get("gpu_execution_time_sec")
            if isinstance(timings, Mapping)
            else None,
            headers.get("x-gpu-execution-time-sec"),
            headers.get("x-gpu-time-sec"),
        ):
            parsed = _to_non_negative_float(gpu_sec_val)
            if parsed is not None:
                gpu_time = parsed
                break

        if gpu_time is None:
            gpu_ms = None
            if isinstance(timings, Mapping):
                gpu_ms = _to_non_negative_float(timings.get("gpu_ms"))
            if gpu_ms is None:
                gpu_ms = _to_non_negative_float(headers.get("x-gpu-time-ms"))
            if gpu_ms is not None:
                gpu_time = gpu_ms / 1000.0

        return server_duration, gpu_time

    def _estimate_cost(
        self,
        *,
        payload: Mapping[str, Any],
        input_tokens: int | None,
        output_tokens: int | None,
        server_inference_duration_sec: float | None,
        gpu_execution_time_sec: float | None,
    ) -> tuple[float | None, str]:
        """Compute estimated monetary cost in USD without using client latency as GPU time."""
        usage = payload.get("usage")
        if isinstance(usage, Mapping) and usage.get("cost") is not None:
            reported_cost = _to_non_negative_float(usage.get("cost"))
            if reported_cost is not None:
                return reported_cost, "provider_reported_usage_cost"

        billing_type = self.cost_model.get("billing_type")
        if billing_type == "local_smoke_test":
            return 0.0, "local_smoke_test"

        if billing_type == "per_token":
            in_rate = _to_non_negative_float(self.cost_model.get("input_per_1m_usd"))
            out_rate = _to_non_negative_float(self.cost_model.get("output_per_1m_usd"))
            if (
                in_rate is not None
                and out_rate is not None
                and input_tokens is not None
                and output_tokens is not None
            ):
                cost = (input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0
                return round(cost, 10), "per_token_config"
            return None, "missing_token_usage"

        if billing_type == "hosted_gpu_time":
            rate_env = self.cost_model.get("gpu_hourly_rate_usd_env")
            rate_val = os.getenv(rate_env) if isinstance(rate_env, str) else None
            hourly_rate = _to_non_negative_float(rate_val)
            # Prefer explicit GPU execution time; fall back to server inference duration if reported,
            # but NEVER substitute client_response_latency_sec.
            compute_sec = (
                gpu_execution_time_sec
                if gpu_execution_time_sec is not None
                else server_inference_duration_sec
            )
            if hourly_rate is not None and compute_sec is not None:
                cost = compute_sec * (hourly_rate / 3600.0)
                basis = (
                    "hosted_gpu_execution_time"
                    if gpu_execution_time_sec is not None
                    else "hosted_server_duration"
                )
                return round(cost, 10), basis
            return None, "missing_gpu_rate_or_server_timing"

        return None, "unconfigured_billing"

    @staticmethod
    def _validate_and_extract_choice(
        payload: Any,
    ) -> tuple[str, str | None, str | None]:
        """Validate OpenAI-compatible JSON payload and extract (raw_text, finish_reason, model)."""
        if not isinstance(payload, Mapping):
            raise ResponseValidationError("Response JSON root must be an object.")

        choices = payload.get("choices")
        if not isinstance(choices, list) or len(choices) == 0:
            raise ResponseValidationError(
                "Response JSON missing non-empty 'choices' list."
            )

        first_choice = choices[0]
        if not isinstance(first_choice, Mapping):
            raise ResponseValidationError("First choice entry must be a JSON object.")

        message = first_choice.get("message")
        content: Any = None
        if isinstance(message, Mapping):
            content = message.get("content")
        elif "text" in first_choice:
            content = first_choice.get("text")

        if not isinstance(content, str) or not content.strip():
            raise ResponseValidationError(
                "Model returned an empty or missing response message content."
            )

        finish_reason = first_choice.get("finish_reason")
        if finish_reason is not None and not isinstance(finish_reason, str):
            finish_reason = str(finish_reason)

        resolved_model = payload.get("model")
        if resolved_model is not None and not isinstance(resolved_model, str):
            resolved_model = str(resolved_model)

        return content, finish_reason, resolved_model

    def generate(self, request: InferenceRequest) -> InferenceResponse:
        """Send a chat completion request with retries, validation, and telemetry."""
        payload = self._build_payload(request)
        headers = self._build_headers()
        endpoint = f"{self.base_url}/chat/completions"

        max_retries = int(self.retry_policy.get("max_retries", 4))
        retryable_codes = set(
            int(c)
            for c in self.retry_policy.get(
                "retryable_status_codes", [408, 429, 500, 502, 503, 504]
            )
        )

        wall_start = time.perf_counter()
        last_error: Exception | None = None

        for attempt in range(max_retries + 1):
            attempt_start = time.perf_counter()
            response: httpx.Response | None = None
            try:
                response = self._http_client.post(
                    endpoint,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout_sec,
                )
            except httpx.TimeoutException as exc:
                last_error = exc
                if attempt < max_retries:
                    self._sleep_fn(self._compute_backoff(attempt))
                    continue
                raise InferenceTimeoutError(
                    f"Inference request timed out after {attempt + 1} attempt(s) "
                    f"for model '{self.model_id}' on provider '{self.provider_name}'."
                ) from exc
            except httpx.TransportError as exc:
                last_error = exc
                if attempt < max_retries:
                    self._sleep_fn(self._compute_backoff(attempt))
                    continue
                raise RetryableAPIError(
                    f"Network transport error after {attempt + 1} attempt(s) "
                    f"for model '{self.model_id}' on provider '{self.provider_name}': "
                    f"{exc.__class__.__name__}"
                ) from exc

            client_latency_sec = round(time.perf_counter() - attempt_start, 6)
            status = response.status_code

            if status in (401, 403):
                raise AuthenticationError(
                    f"Authentication or access error (HTTP {status}) for provider "
                    f"'{self.provider_name}' and model '{self.model_id}'."
                )

            if status in retryable_codes:
                if attempt < max_retries:
                    self._sleep_fn(self._compute_backoff(attempt, response=response))
                    continue
                raise RetryableAPIError(
                    f"HTTP {status} from provider '{self.provider_name}' persisted "
                    f"after {attempt + 1} attempt(s)."
                )

            if status >= 400:
                raise NonRetryableAPIError(
                    f"Non-retryable HTTP {status} from provider '{self.provider_name}' "
                    f"for model '{self.model_id}'."
                )

            try:
                resp_json = response.json()
            except ValueError as exc:
                raise ResponseValidationError(
                    f"Invalid JSON response from provider '{self.provider_name}'."
                ) from exc

            raw_text, finish_reason, resolved_model = self._validate_and_extract_choice(
                resp_json
            )
            (
                input_tokens,
                output_tokens,
                total_tokens,
                usage_available,
                usage_source,
            ) = self._extract_usage_tokens(resp_json)

            server_duration_sec, gpu_time_sec = self._extract_timing_metrics(
                resp_json, response.headers
            )
            estimated_cost_usd, cost_basis = self._estimate_cost(
                payload=resp_json,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                server_inference_duration_sec=server_duration_sec,
                gpu_execution_time_sec=gpu_time_sec,
            )
            parsed = parse_response(raw_text)

            raw_metadata: dict[str, Any] = {
                "http_status": status,
                "usage_source": usage_source,
                "cost_basis": cost_basis,
                "extraction_method": parsed.extraction_method,
            }
            if attempt > 0:
                raw_metadata["total_wall_time_with_retries_sec"] = round(
                    time.perf_counter() - wall_start, 6
                )

            return InferenceResponse(
                model_id=self.model_id,
                resolved_model_version=resolved_model,
                provider=self.provider_name,
                strategy=request.strategy,
                raw_text=raw_text,
                final_answer=parsed.final_answer,
                reasoning_text=parsed.reasoning_text,
                answer_extracted=parsed.extracted,
                finish_reason=finish_reason,
                is_truncated=(finish_reason == "length"),
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens,
                usage_available=usage_available,
                client_response_latency_sec=client_latency_sec,
                server_inference_duration_sec=server_duration_sec,
                gpu_execution_time_sec=gpu_time_sec,
                estimated_monetary_cost_usd=estimated_cost_usd,
                question_id=request.question_id,
                attempts=attempt + 1,
                raw_metadata=raw_metadata,
            )

        raise RetryableAPIError(
            f"Inference failed unexpectedly after retries: {last_error}"
        )


def _resolve_provider_endpoint_and_key(
    provider_name: str,
    provider_cfg: Mapping[str, Any],
) -> tuple[str, str | None]:
    """Resolve provider base_url and API key from config and environment."""
    base_url = provider_cfg.get("base_url")
    if not base_url:
        base_url_env = provider_cfg.get("base_url_env")
        if not base_url_env:
            raise ConfigurationError(
                f"Provider '{provider_name}' defines neither 'base_url' nor 'base_url_env'."
            )
        base_url = os.getenv(base_url_env)
        if not base_url or not base_url.strip():
            raise ConfigurationError(
                f"Missing required environment variable '{base_url_env}' "
                f"for provider '{provider_name}'."
            )

    api_key: str | None = None
    api_key_env = provider_cfg.get("api_key_env")
    if api_key_env:
        api_key = os.getenv(api_key_env)
        if not api_key or not api_key.strip():
            raise ConfigurationError(
                f"Missing required API key environment variable '{api_key_env}' "
                f"for provider '{provider_name}'."
            )

    return base_url.strip(), api_key.strip() if api_key else None


def create_client(
    model_id: str,
    provider: str | None = None,
    models_config_path: Path | str | None = None,
    dotenv_path: Path | str | None = None,
    load_env: bool = True,
    http_client: httpx.Client | None = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> OpenAICompatibleClient:
    """Factory that constructs a configured provider-independent LLM client."""
    if load_env:
        load_dotenv(dotenv_path=dotenv_path, override=False)

    config = load_models_config(models_config_path)
    model_cfg = _find_model_entry(config, model_id)

    provider_name = provider or model_cfg.get("primary_provider")
    if not provider_name:
        raise ConfigurationError(
            f"No provider specified and no primary_provider configured for '{model_id}'."
        )

    providers = config.get("providers", {})
    if provider_name not in providers:
        raise ConfigurationError(
            f"Provider '{provider_name}' is not defined in models.yaml."
        )

    provider_cfg = providers[provider_name]
    provider_model_ids = model_cfg.get("provider_model_ids", {})
    if provider_name not in provider_model_ids:
        raise ConfigurationError(
            f"Model '{model_cfg['id']}' does not support provider '{provider_name}'."
        )

    base_url, api_key = _resolve_provider_endpoint_and_key(
        provider_name, provider_cfg
    )
    cost_model = model_cfg.get("cost_model", {}).get(provider_name, {})

    return OpenAICompatibleClient(
        model_id=model_cfg["id"],
        provider_name=provider_name,
        provider_model_id=provider_model_ids[provider_name],
        base_url=base_url,
        api_key=api_key,
        inference_defaults=config.get("inference_defaults", {}),
        retry_policy=config.get("retry_policy", {}),
        cost_model=cost_model,
        provider_config=provider_cfg,
        http_client=http_client,
        sleep_fn=sleep_fn,
    )
