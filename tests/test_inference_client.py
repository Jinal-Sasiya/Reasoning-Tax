"""Mocked unit tests for src.inference_client and src.response_parser."""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference_client import (
    AuthenticationError,
    ConfigurationError,
    InferenceRequest,
    InferenceTimeoutError,
    NonRetryableAPIError,
    ResponseValidationError,
    RetryableAPIError,
    create_client,
)
from src.response_parser import extract_final_answer, parse_response


def _mock_http_client(handler) -> httpx.Client:
    """Create an httpx.Client backed solely by an in-memory MockTransport."""
    return httpx.Client(transport=httpx.MockTransport(handler))


class TestResponseParser(unittest.TestCase):
    """Verify Final Answer extraction without mutating raw model responses."""

    def test_direct_and_reasoning_final_answer_extraction(self) -> None:
        direct_raw = "Final Answer: 2280"
        parsed_direct = parse_response(direct_raw)
        self.assertEqual(parsed_direct.raw_response, direct_raw)
        self.assertEqual(parsed_direct.final_answer, "2280")
        self.assertIsNone(parsed_direct.reasoning_text)
        self.assertTrue(parsed_direct.extracted)

        reasoning_raw = (
            "Reasoning: Kim raises 750, Maryam raises 700, total is 2280.\n"
            "Final Answer: 2280"
        )
        parsed_reasoning = parse_response(reasoning_raw)
        self.assertEqual(parsed_reasoning.raw_response, reasoning_raw)
        self.assertEqual(parsed_reasoning.final_answer, "2280")
        self.assertEqual(
            parsed_reasoning.reasoning_text,
            "Kim raises 750, Maryam raises 700, total is 2280.",
        )
        self.assertTrue(parsed_reasoning.extracted)

    def test_markdown_and_multiline_and_missing_final_answer(self) -> None:
        self.assertEqual(extract_final_answer("**Final Answer:** B"), "B")
        self.assertEqual(extract_final_answer("Final Answer: `42`"), "42")
        self.assertEqual(extract_final_answer("Final Answer:\n  C  "), "C")
        self.assertIsNone(extract_final_answer("The answer is probably 42."))

        raw_with_extra = "Some intro\nFinal Answer: **A**\n"
        parsed = parse_response(raw_with_extra)
        self.assertEqual(parsed.final_answer, "A")
        self.assertEqual(parsed.raw_response, raw_with_extra)

    def test_qwen_pilot_answer_tag_and_concise_fallbacks(self) -> None:
        observed_cases = [
            ("<answer>1650", "1650", "answer_tag"),
            ("12", "12", "concise_fallback"),
            ("<answer>2 hours</answer>", "2 hours", "answer_tag"),
            ("Final Answer: <answer>1650</answer>", "1650", "final_answer_tag"),
            ("A.", "A.", "concise_fallback"),
            ("D.", "D.", "concise_fallback"),
            ("B. slurred speech", "B. slurred speech", "concise_fallback"),
            ("A. silent", "A. silent", "concise_fallback"),
            ("Answer: 29", "29", "answer_label"),
            ("Answer: $90", "$90", "answer_label"),
            ("### Final Answer: A", "A", "final_answer_tag"),
            ("<8.75>", "8.75", "numeric_angle_brackets"),
        ]
        for raw, expected_ans, expected_method in observed_cases:
            parsed = parse_response(raw)
            self.assertEqual(parsed.raw_response, raw)
            self.assertTrue(parsed.extracted, msg=f"Failed to extract {raw!r}")
            self.assertEqual(parsed.final_answer, expected_ans)
            self.assertEqual(parsed.extraction_method, expected_method)

        # Negative guardrails: prose sentences and incomplete reasoning remain None
        for non_answer in (
            "The answer is probably 42.",
            "Reasoning: incomplete reasoning trace",
            "A person bought 5 apples and 3 pears.",
            "Step 1: Compute 9 + 3\nStep 2: Result is 12",
        ):
            parsed = parse_response(non_answer)
            self.assertFalse(parsed.extracted, msg=f"False extraction on {non_answer!r}")
            self.assertIsNone(parsed.final_answer)


class TestInferenceClient(unittest.TestCase):
    """Verify inference client behavior using mocked HTTP transports only."""

    def test_successful_inference_and_token_usage_openrouter(self) -> None:
        captured_payloads: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured_payloads.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(
                200,
                json={
                    "id": "gen-123",
                    "model": "meta-llama/llama-3.2-3b-instruct",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "Reasoning: Realism rejects intervention.\nFinal Answer: A",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 120,
                        "completion_tokens": 25,
                        "total_tokens": 145,
                    },
                },
            )

        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "dummy-secret-key"}, clear=False):
            client = create_client(
                model_id="llama-3.2-3b-instruct",
                provider="openrouter",
                load_env=False,
                http_client=_mock_http_client(handler),
                sleep_fn=lambda _: None,
            )
            self.assertNotIn("dummy-secret-key", repr(client))

            resp = client.generate(
                InferenceRequest(
                    prompt="Question:\nTest?\nFinal Answer: <answer>",
                    model_id="llama-3.2-3b-instruct",
                    strategy="reasoning",
                    question_id="mmlu_test_1",
                )
            )
            client.close()

        self.assertEqual(len(captured_payloads), 1)
        self.assertEqual(captured_payloads[0]["model"], "meta-llama/llama-3.2-3b-instruct")
        self.assertEqual(captured_payloads[0]["max_tokens"], 512)
        self.assertEqual(resp.model_id, "llama-3.2-3b-instruct")
        self.assertEqual(resp.resolved_model_version, "meta-llama/llama-3.2-3b-instruct")
        self.assertEqual(resp.provider, "openrouter")
        self.assertEqual(resp.final_answer, "A")
        self.assertEqual(resp.input_tokens, 120)
        self.assertEqual(resp.output_tokens, 25)
        self.assertEqual(resp.total_tokens, 145)
        self.assertTrue(resp.usage_available)
        self.assertFalse(resp.is_truncated)
        self.assertGreaterEqual(resp.client_response_latency_sec, 0.0)
        # Missing GPU timing MUST be recorded as None (null), never client latency
        self.assertIsNone(resp.server_inference_duration_sec)
        self.assertIsNone(resp.gpu_execution_time_sec)
        expected_cost = round((120 * 0.05 + 25 * 0.33) / 1_000_000.0, 10)
        self.assertEqual(resp.estimated_monetary_cost_usd, expected_cost)

    def test_hosted_gpu_explicit_timing_and_cost_and_truncation(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"x-server-duration-sec": "0.85"},
                json={
                    "model": "Qwen/Qwen2.5-1.5B-Instruct",
                    "choices": [
                        {
                            "message": {"content": "Reasoning: partial steps..."},
                            "finish_reason": "length",
                        }
                    ],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 64, "total_tokens": 114},
                    "metrics": {"gpu_execution_time_sec": 0.72},
                },
            )

        env = {
            "HOSTED_GPU_BASE_URL": "https://gpu.example.invalid/v1",
            "HOSTED_GPU_API_KEY": "dummy-gpu-key",
            "HOSTED_GPU_HOURLY_RATE_USD": "0.50",
        }
        with patch.dict(os.environ, env, clear=False):
            client = create_client(
                model_id="qwen2.5-1.5b-instruct",
                provider="hosted_gpu",
                load_env=False,
                http_client=_mock_http_client(handler),
                sleep_fn=lambda _: None,
            )
            resp = client.generate(
                InferenceRequest(
                    prompt="Compute 2 + 2.",
                    model_id="qwen2.5-1.5b-instruct",
                    strategy="direct",
                )
            )
            client.close()

        self.assertTrue(resp.is_truncated)
        self.assertEqual(resp.finish_reason, "length")
        self.assertIsNone(resp.final_answer)
        self.assertFalse(resp.answer_extracted)
        self.assertEqual(resp.server_inference_duration_sec, 0.85)
        self.assertEqual(resp.gpu_execution_time_sec, 0.72)
        self.assertEqual(resp.estimated_monetary_cost_usd, round(0.72 * (0.50 / 3600.0), 10))

    def test_missing_usage_metadata_never_fabricated(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "model": "qwen2.5:1.5b-instruct",
                    "choices": [
                        {"message": {"content": "Final Answer: 18"}, "finish_reason": "stop"}
                    ],
                },
            )

        client = create_client(
            model_id="qwen2.5-1.5b-instruct",
            provider="local_ollama",
            load_env=False,
            http_client=_mock_http_client(handler),
            sleep_fn=lambda _: None,
        )
        resp = client.generate(
            InferenceRequest(
                prompt="How many?",
                model_id="qwen2.5-1.5b-instruct",
                strategy="direct",
            )
        )
        client.close()

        self.assertEqual(resp.final_answer, "18")
        self.assertIsNone(resp.input_tokens)
        self.assertIsNone(resp.output_tokens)
        self.assertIsNone(resp.total_tokens)
        self.assertFalse(resp.usage_available)
        self.assertIsNone(resp.gpu_execution_time_sec)
        self.assertEqual(resp.estimated_monetary_cost_usd, 0.0)

    def test_timeout_retries_and_raises_inference_timeout_error(self) -> None:
        call_count = 0
        sleeps: list[float] = []

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal call_count
            call_count += 1
            raise httpx.ReadTimeout("Simulated timeout", request=request)

        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "dummy-secret"}, clear=False):
            client = create_client(
                model_id="llama-3.2-3b-instruct",
                provider="openrouter",
                load_env=False,
                http_client=_mock_http_client(handler),
                sleep_fn=sleeps.append,
            )
            with self.assertRaises(InferenceTimeoutError):
                client.generate(
                    InferenceRequest(prompt="Hi", model_id="llama-3.2-3b-instruct")
                )
            client.close()

        # max_retries = 4 -> 5 total attempts, 4 sleeps
        self.assertEqual(call_count, 5)
        self.assertEqual(len(sleeps), 4)

    def test_retryable_http_errors_recover_and_exhaust(self) -> None:
        attempts = 0
        sleeps: list[float] = []

        def recovering_handler(request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                return httpx.Response(429, headers={"Retry-After": "0.1"}, json={"error": "rate limit"})
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "Final Answer: D"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
                },
            )

        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "dummy-secret"}, clear=False):
            client = create_client(
                model_id="llama-3.2-3b-instruct",
                provider="openrouter",
                load_env=False,
                http_client=_mock_http_client(recovering_handler),
                sleep_fn=sleeps.append,
            )
            resp = client.generate(
                InferenceRequest(prompt="Question?", model_id="llama-3.2-3b-instruct")
            )
            client.close()

        self.assertEqual(resp.attempts, 3)
        self.assertEqual(resp.final_answer, "D")
        self.assertEqual(sleeps, [0.1, 0.1])

        def always_503(request: httpx.Request) -> httpx.Response:
            return httpx.Response(503, json={"error": "unavailable"})

        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "dummy-secret"}, clear=False):
            client = create_client(
                model_id="llama-3.2-3b-instruct",
                provider="openrouter",
                load_env=False,
                http_client=_mock_http_client(always_503),
                sleep_fn=lambda _: None,
            )
            with self.assertRaises(RetryableAPIError):
                client.generate(
                    InferenceRequest(prompt="Question?", model_id="llama-3.2-3b-instruct")
                )
            client.close()

    def test_non_retryable_http_and_auth_errors_fail_fast(self) -> None:
        calls = 0

        def auth_fail(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(401, json={"error": "bad key"})

        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "SUPER_SECRET_NEVER_PRINT"}, clear=False):
            client = create_client(
                model_id="llama-3.2-3b-instruct",
                provider="openrouter",
                load_env=False,
                http_client=_mock_http_client(auth_fail),
                sleep_fn=lambda _: None,
            )
            with self.assertRaises(AuthenticationError) as ctx:
                client.generate(
                    InferenceRequest(prompt="Question?", model_id="llama-3.2-3b-instruct")
                )
            client.close()

        self.assertEqual(calls, 1)
        self.assertNotIn("SUPER_SECRET_NEVER_PRINT", str(ctx.exception))

        calls_400 = 0

        def bad_request(request: httpx.Request) -> httpx.Response:
            nonlocal calls_400
            calls_400 += 1
            return httpx.Response(400, json={"error": "bad request"})

        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "dummy-secret"}, clear=False):
            client = create_client(
                model_id="llama-3.2-3b-instruct",
                provider="openrouter",
                load_env=False,
                http_client=_mock_http_client(bad_request),
                sleep_fn=lambda _: None,
            )
            with self.assertRaises(NonRetryableAPIError):
                client.generate(
                    InferenceRequest(prompt="Question?", model_id="llama-3.2-3b-instruct")
                )
            client.close()

        self.assertEqual(calls_400, 1)

    def test_invalid_json_and_empty_responses_raise_validation_error(self) -> None:
        def invalid_json(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text="<html>not json</html>")

        def empty_content(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "   "}, "finish_reason": "stop"}]},
            )

        def empty_choices(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"choices": []})

        for fn in (invalid_json, empty_content, empty_choices):
            client = create_client(
                model_id="qwen2.5-1.5b-instruct",
                provider="local_ollama",
                load_env=False,
                http_client=_mock_http_client(fn),
                sleep_fn=lambda _: None,
            )
            with self.assertRaises(ResponseValidationError):
                client.generate(
                    InferenceRequest(prompt="Test", model_id="qwen2.5-1.5b-instruct")
                )
            client.close()

    def test_missing_env_raises_configuration_error(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ConfigurationError):
                create_client(
                    model_id="qwen2.5-1.5b-instruct",
                    provider="hosted_gpu",
                    load_env=False,
                )


if __name__ == "__main__":
    unittest.main()
