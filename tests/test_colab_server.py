"""Offline unit and integration tests for Colab T4 server and sequential orchestrator."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Mapping, Sequence
from unittest.mock import patch

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.run_colab import (
    KAGGLE_DEFAULT_HF_CACHE_DIR,
    KAGGLE_DEFAULT_RESULTS_DIR,
    PILOT_LIMIT_PER_CATEGORY,
    _default_launch_server,
    is_kaggle_environment,
    preflight_check,
    recover_truncated_jsonl_tail,
    resolve_colab_output_paths,
    resolve_hf_cache_dir,
    resolve_results_dir,
    run_colab_pipeline,
)
from scripts.colab_server import (
    GenerationResult,
    TransformersNF4Engine,
    create_app,
    handle_chat_completion_payload,
    handle_health_request,
)
from src.experiment_runner import run_experiment
from src.inference_client import (
    InferenceRequest,
    create_client,
    load_models_config,
)


def _server_sync_client(engine) -> httpx.Client:
    """Route HTTP requests directly through colab_server handlers without sockets."""
    # Verify ASGI app constructs cleanly as well.
    app = create_app(engine, manage_lifecycle=False)
    assert app is not None

    def _sync_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health" and request.method == "GET":
            status, payload = handle_health_request(engine)
            return httpx.Response(status, json=payload)
        if request.url.path == "/v1/chat/completions" and request.method == "POST":
            try:
                body = json.loads(request.content.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                return httpx.Response(
                    400, json={"error": {"message": "Malformed JSON request body."}}
                )
            status, payload = handle_chat_completion_payload(engine, body)
            return httpx.Response(status, json=payload)
        return httpx.Response(404, json={"error": {"message": "Not found"}})

    return httpx.Client(
        transport=httpx.MockTransport(_sync_handler),
        base_url="http://127.0.0.1:8000",
    )


class _FakeColabEngine:
    """In-memory deterministic engine simulating CUDA-event timing offline."""

    def __init__(self, model_id: str, *, loaded: bool = True, truncate: bool = False) -> None:
        self.model_id = model_id
        self.is_loaded = loaded
        self.truncate = truncate
        self.calls: list[dict] = []

    def load(self) -> None:
        self.is_loaded = True

    def unload(self) -> None:
        self.is_loaded = False

    def generate(
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        max_tokens: int,
        temperature: float,
        top_p: float,
        seed: int | None,
    ) -> GenerationResult:
        self.calls.append(
            {
                "messages": list(messages),
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "seed": seed,
            }
        )
        user_prompt = messages[-1]["content"]
        is_mc = "single selected option letter" in user_prompt
        ans = "A" if is_mc else "18"
        if self.truncate:
            content = "Reasoning: incomplete reasoning trace"
            finish_reason = "length"
            comp_tok = max_tokens
        elif "Reasoning:" in user_prompt:
            content = f"Reasoning: Step-by-step check.\nFinal Answer: {ans}"
            finish_reason = "stop"
            comp_tok = 22
        else:
            content = f"Final Answer: {ans}"
            finish_reason = "stop"
            comp_tok = 5

        return GenerationResult(
            content=content,
            finish_reason=finish_reason,
            prompt_tokens=64,
            completion_tokens=comp_tok,
            total_tokens=64 + comp_tok,
            server_inference_duration_sec=0.412,
            gpu_execution_time_sec=0.365,
        )


class TestColabConfigAndServer(unittest.TestCase):
    """Verify localhost config, FastAPI/Starlette server, and CUDA timing extraction."""

    def test_colab_t4_provider_config_and_no_auth_client(self) -> None:
        cfg = load_models_config(PROJECT_ROOT / "configs" / "models.yaml")
        self.assertEqual(cfg["inference_defaults"]["timeout_sec"], 120)
        colab_prov = cfg["providers"]["colab_t4"]
        self.assertIsNone(colab_prov["api_key_env"])
        self.assertEqual(colab_prov["base_url"], "http://127.0.0.1:8000/v1")

        for m in cfg["models"]:
            self.assertIn("colab_t4", m["provider_model_ids"])
            self.assertEqual(
                m["cost_model"]["colab_t4"]["billing_type"], "free_tier_unbilled"
            )

        with patch.dict(os.environ, {}, clear=True):
            client = create_client(
                model_id="qwen2.5-1.5b-instruct",
                provider="colab_t4",
                load_env=False,
            )
            self.assertNotIn("Authorization", client._build_headers())
            client.close()

    def test_server_endpoints_and_inference_client_integration(self) -> None:
        unloaded_engine = _FakeColabEngine("Qwen/Qwen2.5-1.5B-Instruct", loaded=False)
        with _server_sync_client(unloaded_engine) as raw_client:
            self.assertEqual(raw_client.get("/health").status_code, 503)

        engine = _FakeColabEngine("Qwen/Qwen2.5-1.5B-Instruct", loaded=True)
        with _server_sync_client(engine) as asgi_client:
            health = asgi_client.get("/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json()["quantization"], "bitsandbytes_4bit_nf4")

            bad_json = asgi_client.post("/v1/chat/completions", content=b"{bad")
            self.assertEqual(bad_json.status_code, 400)

            bad_payload = asgi_client.post("/v1/chat/completions", json={"messages": []})
            self.assertEqual(bad_payload.status_code, 422)

            client = create_client(
                model_id="qwen2.5-1.5b-instruct",
                provider="colab_t4",
                load_env=False,
                http_client=asgi_client,
                sleep_fn=lambda _: None,
            )
            resp = client.generate(
                InferenceRequest(
                    prompt="Question:\nCompute 9 + 9.\nFinal Answer: <answer>",
                    model_id="qwen2.5-1.5b-instruct",
                    strategy="direct",
                    question_id="q_test_1",
                )
            )
            self.assertEqual(resp.final_answer, "18")
            self.assertEqual(resp.input_tokens, 64)
            self.assertEqual(resp.output_tokens, 5)
            self.assertEqual(resp.total_tokens, 69)
            self.assertEqual(resp.server_inference_duration_sec, 0.412)
            self.assertEqual(resp.gpu_execution_time_sec, 0.365)
            # Free Colab compute must NOT be misrepresented as a commercial $0 cost
            self.assertIsNone(resp.estimated_monetary_cost_usd)
            self.assertFalse(resp.is_truncated)

        # Truncation check
        trunc_engine = _FakeColabEngine(
            "Qwen/Qwen2.5-3B-Instruct", loaded=True, truncate=True
        )
        with _server_sync_client(trunc_engine) as asgi_client:
            client = create_client(
                model_id="qwen2.5-3b-instruct",
                provider="colab_t4",
                load_env=False,
                http_client=asgi_client,
                sleep_fn=lambda _: None,
            )
            resp = client.generate(
                InferenceRequest(
                    prompt="Reasoning:\nTest",
                    model_id="qwen2.5-3b-instruct",
                    strategy="reasoning",
                )
            )
            self.assertTrue(resp.is_truncated)
            self.assertEqual(resp.finish_reason, "length")
            self.assertIsNone(resp.final_answer)

    def test_transformers_nf4_engine_with_mocked_torch_and_cuda_events(self) -> None:
        captured_bnb_kwargs: dict = {}
        captured_model_kwargs: dict = {}
        set_device_calls: list[int] = []

        class _FakeTensor:
            def __init__(self, data) -> None:
                self.data = data

            @property
            def shape(self):
                if isinstance(self.data[0], list):
                    return (len(self.data), len(self.data[0]))
                return (len(self.data),)

            def to(self, _device):
                return self

            def __getitem__(self, item):
                sub = self.data[item]
                return _FakeTensor(sub)

            def item(self):
                return self.data

        class _FakeEvent:
            def __init__(self, enable_timing: bool = False) -> None:
                self.enable_timing = enable_timing

            def record(self) -> None:
                return None

            def elapsed_time(self, _other) -> float:
                return 250.0  # 0.25 seconds

        fake_cuda = types.SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 2,
            set_device=lambda idx: set_device_calls.append(idx),
            synchronize=lambda: None,
            Event=_FakeEvent,
            manual_seed_all=lambda _s: None,
            empty_cache=lambda: None,
            ipc_collect=lambda: None,
        )

        class _NoGrad:
            def __enter__(self):
                return None

            def __exit__(self, *args):
                return False

        fake_torch = types.ModuleType("torch")
        fake_torch.float16 = "torch.float16"
        fake_torch.cuda = fake_cuda
        fake_torch.manual_seed = lambda _s: None
        fake_torch.no_grad = lambda: _NoGrad()

        class _FakeTokenizer:
            pad_token_id = None
            eos_token_id = 99
            chat_template = "stub"

            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
                return "USER:" + messages[-1]["content"]

            def __call__(self, _text, return_tensors="pt"):
                return {"input_ids": _FakeTensor([[1, 2, 3, 4]])}

            def decode(self, ids, skip_special_tokens=True):
                return "Final Answer: 42"

        class _FakeModel:
            device = "cuda:0"

            def eval(self):
                return self

            def generate(self, **kwargs):
                # 4 prompt tokens + 3 generated tokens ending with eos_token_id=99
                return _FakeTensor([[1, 2, 3, 4, 10, 11, 99]])

        class _FakeBitsAndBytesConfig:
            def __init__(self, **kwargs) -> None:
                captured_bnb_kwargs.update(kwargs)

        class _FakeAutoTokenizer:
            @staticmethod
            def from_pretrained(model_id, token=None):
                return _FakeTokenizer()

        class _FakeAutoModel:
            @staticmethod
            def from_pretrained(model_id, **kwargs):
                captured_model_kwargs.update(kwargs)
                return _FakeModel()

        fake_transformers = types.ModuleType("transformers")
        fake_transformers.AutoModelForCausalLM = _FakeAutoModel
        fake_transformers.AutoTokenizer = _FakeAutoTokenizer
        fake_transformers.BitsAndBytesConfig = _FakeBitsAndBytesConfig

        with patch.dict(
            sys.modules,
            {"torch": fake_torch, "transformers": fake_transformers},
        ):
            engine = TransformersNF4Engine("Qwen/Qwen2.5-1.5B-Instruct")
            self.assertEqual(engine.gpu_id, 0)
            engine.load()
            self.assertTrue(engine.is_loaded)
            self.assertEqual(set_device_calls, [0])
            self.assertTrue(captured_bnb_kwargs["load_in_4bit"])
            self.assertEqual(captured_bnb_kwargs["bnb_4bit_quant_type"], "nf4")
            self.assertEqual(captured_bnb_kwargs["bnb_4bit_compute_dtype"], "torch.float16")
            self.assertEqual(captured_model_kwargs["dtype"], "torch.float16")
            self.assertNotIn("torch_dtype", captured_model_kwargs)
            self.assertEqual(captured_model_kwargs["device_map"], {"": 0})

            status, health_payload = handle_health_request(engine)
            self.assertEqual(status, 200)
            self.assertEqual(health_payload["gpu_id"], 0)

            res = engine.generate(
                messages=[{"role": "user", "content": "2+2?"}],
                max_tokens=64,
                temperature=0.0,
                top_p=1.0,
                seed=42,
            )
            self.assertEqual(set_device_calls, [0, 0])
            self.assertEqual(res.content, "Final Answer: 42")
            self.assertEqual(res.prompt_tokens, 4)
            self.assertEqual(res.completion_tokens, 3)
            self.assertEqual(res.total_tokens, 7)
            self.assertEqual(res.finish_reason, "stop")
            self.assertEqual(res.gpu_execution_time_sec, 0.25)
            self.assertGreaterEqual(res.server_inference_duration_sec, 0.0)

            engine.unload()
            self.assertFalse(engine.is_loaded)

            # Verify explicit non-zero GPU selection places only onto that device
            captured_model_kwargs.clear()
            set_device_calls.clear()
            engine_gpu1 = TransformersNF4Engine("Qwen/Qwen2.5-1.5B-Instruct", gpu_id=1)
            engine_gpu1.load()
            self.assertEqual(set_device_calls, [1])
            self.assertEqual(captured_model_kwargs["device_map"], {"": 1})
            engine_gpu1.unload()

            # Out-of-range GPU selection fails loudly
            engine_oob = TransformersNF4Engine("Qwen/Qwen2.5-1.5B-Instruct", gpu_id=2)
            with self.assertRaises(RuntimeError):
                engine_oob.load()

        with self.assertRaises(ValueError):
            TransformersNF4Engine("Qwen/Qwen2.5-1.5B-Instruct", gpu_id=-1)


class TestColabOrchestrator(unittest.TestCase):
    """Verify sequential execution, pilot isolation, and recovery logic."""

    def test_pilot_path_isolation_and_exact_54_inferences(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            res_path, meta_path, eval_dir = resolve_colab_output_paths(
                results_dir=tmp, pilot=True
            )
            self.assertEqual(res_path.name, "pilot_raw_results.jsonl")
            self.assertEqual(meta_path.name, "pilot_experiment_metadata.json")
            self.assertEqual(eval_dir.name, "pilot_eval")

            lifecycle_events: list[tuple[str, str]] = []

            class _FakeProc:
                def __init__(self, repo: str) -> None:
                    self.repo = repo
                    self.terminated = False

                def poll(self):
                    return 0 if self.terminated else None

                def terminate(self) -> None:
                    self.terminated = True
                    lifecycle_events.append(("stop", self.repo))

                def wait(self, timeout=None) -> int:
                    return 0

                def kill(self) -> None:
                    self.terminated = True

            def fake_launcher(_root, hf_repo, _host, _port, _log_path):
                lifecycle_events.append(("start", hf_repo))
                return _FakeProc(hf_repo), None

            def fake_waiter(**_kwargs) -> None:
                return None

            def fake_experiment_fn(**kwargs):
                mid = kwargs["model_ids"][0]
                engine = _FakeColabEngine(mid, loaded=True)
                with _server_sync_client(engine) as asgi_client:
                    return run_experiment(
                        project_root=PROJECT_ROOT,
                        model_ids=[mid],
                        provider="colab_t4",
                        limit_per_category=kwargs["limit_per_category"],
                        results_path=kwargs["results_path"],
                        metadata_path=kwargs["metadata_path"],
                        resume=kwargs["resume"],
                        dry_run=False,
                        client_factory=lambda m, p: create_client(
                            model_id=m,
                            provider=p,
                            models_config_path=PROJECT_ROOT / "configs" / "models.yaml",
                            load_env=False,
                            http_client=asgi_client,
                            sleep_fn=lambda _: None,
                        ),
                    )

            report = run_colab_pipeline(
                project_root=PROJECT_ROOT,
                results_dir=tmp,
                pilot=True,
                run_eval=True,
                require_cuda=False,
                require_hf_token_for_gated=False,
                server_launcher=fake_launcher,
                health_waiter=fake_waiter,
                experiment_fn=fake_experiment_fn,
            )

            self.assertTrue(report.pilot)
            self.assertEqual(
                report.models_completed,
                ["qwen2.5-1.5b-instruct", "qwen2.5-3b-instruct", "llama-3.2-3b-instruct"],
            )
            self.assertEqual(sum(s.executed for s in report.summaries), 54)
            self.assertEqual(PILOT_LIMIT_PER_CATEGORY, 3)

            # Verify strictly sequential start->stop per model
            self.assertEqual(
                lifecycle_events,
                [
                    ("start", "Qwen/Qwen2.5-1.5B-Instruct"),
                    ("stop", "Qwen/Qwen2.5-1.5B-Instruct"),
                    ("start", "Qwen/Qwen2.5-3B-Instruct"),
                    ("stop", "Qwen/Qwen2.5-3B-Instruct"),
                    ("start", "meta-llama/Llama-3.2-3B-Instruct"),
                    ("stop", "meta-llama/Llama-3.2-3B-Instruct"),
                ],
            )

            # Final research files must NOT exist
            self.assertFalse((tmp / "raw_results.jsonl").exists())
            self.assertFalse((tmp / "experiment_metadata.json").exists())
            self.assertTrue((tmp / "pilot_raw_results.jsonl").exists())
            self.assertTrue((tmp / "pilot_eval" / "evaluation_summary.csv").exists())

            pilot_rows = [
                json.loads(line)
                for line in (tmp / "pilot_raw_results.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if line.strip()
            ]
            self.assertEqual(len(pilot_rows), 54)
            for row in pilot_rows:
                self.assertIsNotNone(row["gpu_execution_time_sec"])
                self.assertIsNotNone(row["server_inference_duration_sec"])
                self.assertIsNone(row["estimated_monetary_cost_usd"])

    def test_server_crash_fail_fast_and_jsonl_tail_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            jsonl_path = tmp / "raw_results.jsonl"
            jsonl_path.write_text(
                '{"question_id":"q1"}\n{"question_id":"q2"}\n{"question_id":"trunc',
                encoding="utf-8",
            )
            recovered = recover_truncated_jsonl_tail(jsonl_path)
            self.assertTrue(recovered)
            self.assertTrue((tmp / "raw_results.jsonl.corrupt_tail.bak").exists())
            lines = jsonl_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)

            # Mid-file corruption must raise ValueError
            mid_bad = tmp / "mid_bad.jsonl"
            mid_bad.write_text('{"a":1}\n{bad\n{"b":2}\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                recover_truncated_jsonl_tail(mid_bad)

            # Preflight gated check
            models_cfg = load_models_config(PROJECT_ROOT / "configs" / "models.yaml")
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(RuntimeError):
                    preflight_check(
                        results_dir=tmp,
                        models_cfg=models_cfg,
                        selected_models=["llama-3.2-3b-instruct"],
                        require_cuda=False,
                        require_hf_token_for_gated=True,
                    )

            # Simulate server exit code 1 on model 2 with continue_on_error=True
            class _DeadProc:
                def poll(self):
                    return 1

                def terminate(self):
                    return None

                def wait(self, timeout=None):
                    return 1

            def failing_launcher(_root, hf_repo, _host, _port, log_path):
                log_path.parent.mkdir(parents=True, exist_ok=True)
                log_path.write_text("Simulated OOM / gated error", encoding="utf-8")
                return _DeadProc(), None

            from experiments.run_colab import _default_wait_for_health
            from src.experiment_runner import ExperimentSummary

            def selective_launcher(_root, hf_repo, _host, _port, log_path):
                if "3B" in hf_repo:
                    return failing_launcher(_root, hf_repo, _host, _port, log_path)
                class _OkProc:
                    def poll(self):
                        return None
                    def terminate(self):
                        return None
                    def wait(self, timeout=None):
                        return 0
                return _OkProc(), None

            def selective_waiter(**kwargs):
                if kwargs["proc"].poll() is not None:
                    _default_wait_for_health(**kwargs)

            def stub_runner(**kwargs):
                return ExperimentSummary(
                    experiment_id="stub",
                    dry_run=False,
                    results_path=kwargs["results_path"],
                    metadata_path=kwargs["metadata_path"],
                    total_planned=2,
                    skipped_existing=0,
                    executed=2,
                    failed=0,
                    records_written=2,
                )

            report = run_colab_pipeline(
                project_root=PROJECT_ROOT,
                results_dir=tmp / "fail_test",
                model_ids=["qwen2.5-1.5b-instruct", "qwen2.5-3b-instruct"],
                continue_on_error=True,
                require_cuda=False,
                require_hf_token_for_gated=False,
                server_launcher=selective_launcher,
                health_waiter=selective_waiter,
                experiment_fn=stub_runner,
            )
            self.assertEqual(report.models_completed, ["qwen2.5-1.5b-instruct"])
            self.assertIn("qwen2.5-3b-instruct", report.models_failed)
            self.assertIn("Simulated OOM", report.models_failed["qwen2.5-3b-instruct"])

    def test_kaggle_paths_gpu_pinning_and_subprocess_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            fake_kaggle = tmp / "kaggle"
            self.assertFalse(is_kaggle_environment(fake_kaggle))
            (fake_kaggle / "working").mkdir(parents=True)
            self.assertTrue(is_kaggle_environment(fake_kaggle))

            self.assertEqual(
                resolve_results_dir(None, project_root=tmp, is_kaggle=True),
                KAGGLE_DEFAULT_RESULTS_DIR,
            )
            self.assertEqual(
                resolve_results_dir(None, project_root=tmp, is_kaggle=False),
                tmp / "results",
            )
            with patch.dict(os.environ, {}, clear=True):
                self.assertEqual(
                    resolve_hf_cache_dir(None, is_kaggle=True),
                    KAGGLE_DEFAULT_HF_CACHE_DIR,
                )

            captured_popen: dict = {}

            class _StubPopen:
                def __init__(self, cmd, **kwargs):
                    captured_popen["cmd"] = cmd
                    captured_popen["kwargs"] = kwargs

                def poll(self):
                    return None

            with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1"}, clear=False):
                with patch("experiments.run_colab.subprocess.Popen", side_effect=_StubPopen):
                    _proc, handle = _default_launch_server(
                        PROJECT_ROOT,
                        "Qwen/Qwen2.5-1.5B-Instruct",
                        "127.0.0.1",
                        8000,
                        tmp / "logs" / "server.log",
                        gpu_id=0,
                        hf_cache_dir=KAGGLE_DEFAULT_HF_CACHE_DIR,
                    )
                    if handle is not None:
                        handle.close()

            cmd = captured_popen["cmd"]
            env = captured_popen["kwargs"]["env"]
            self.assertIn("--gpu-id", cmd)
            self.assertEqual(cmd[cmd.index("--gpu-id") + 1], "0")
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0")
            self.assertEqual(env["HF_HOME"], str(KAGGLE_DEFAULT_HF_CACHE_DIR))
            self.assertEqual(
                env["HF_HUB_CACHE"], str(KAGGLE_DEFAULT_HF_CACHE_DIR / "hub")
            )

            # Verify preflight_check validates gpu_id and calls set_device(gpu_id)
            preflight_set_device: list[int] = []
            fake_cuda = types.SimpleNamespace(
                is_available=lambda: True,
                device_count=lambda: 2,
                set_device=lambda idx: preflight_set_device.append(idx),
                mem_get_info=lambda _idx=0: (14 * (1024**3), 15 * (1024**3)),
                get_device_name=lambda _idx=0: "Tesla T4",
            )
            fake_torch = types.ModuleType("torch")
            fake_torch.cuda = fake_cuda

            models_cfg = load_models_config(PROJECT_ROOT / "configs" / "models.yaml")
            hf_probe_dir = tmp / "hf_cache_probe"
            with patch.dict(sys.modules, {"torch": fake_torch}):
                preflight_check(
                    results_dir=tmp / "res_probe",
                    models_cfg=models_cfg,
                    selected_models=["qwen2.5-1.5b-instruct"],
                    gpu_id=0,
                    hf_cache_dir=hf_probe_dir,
                    require_cuda=True,
                    require_hf_token_for_gated=False,
                )
                self.assertEqual(preflight_set_device, [0])
                self.assertTrue(hf_probe_dir.exists())

                with self.assertRaises(RuntimeError):
                    preflight_check(
                        results_dir=tmp / "res_probe",
                        models_cfg=models_cfg,
                        selected_models=["qwen2.5-1.5b-instruct"],
                        gpu_id=2,
                        require_cuda=True,
                        require_hf_token_for_gated=False,
                    )

            # Verify run_colab_pipeline forwards gpu_id and hf_cache_dir to launchers supporting them
            forwarded: list[tuple[int, Path | None]] = []

            def modern_launcher(
                _root, _hf_repo, _host, _port, _log_path, *, gpu_id=0, hf_cache_dir=None
            ):
                forwarded.append((gpu_id, hf_cache_dir))

                class _OkProc:
                    def poll(self):
                        return None

                    def terminate(self):
                        return None

                    def wait(self, timeout=None):
                        return 0

                return _OkProc(), None

            from src.experiment_runner import ExperimentSummary

            run_colab_pipeline(
                project_root=PROJECT_ROOT,
                results_dir=tmp / "orch_res",
                hf_cache_dir=tmp / "orch_hf",
                model_ids=["qwen2.5-1.5b-instruct"],
                gpu_id=0,
                require_cuda=False,
                require_hf_token_for_gated=False,
                server_launcher=modern_launcher,
                health_waiter=lambda **_kw: None,
                experiment_fn=lambda **kw: ExperimentSummary(
                    experiment_id="stub",
                    dry_run=False,
                    results_path=kw["results_path"],
                    metadata_path=kw["metadata_path"],
                    total_planned=1,
                    skipped_existing=0,
                    executed=1,
                    failed=0,
                    records_written=1,
                ),
            )
            self.assertEqual(forwarded, [(0, tmp / "orch_hf")])


if __name__ == "__main__":
    unittest.main()
