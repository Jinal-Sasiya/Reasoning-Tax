"""Sequential Colab / Kaggle Tesla T4 experiment orchestrator for The Reasoning Tax.

Launches one model at a time on a pinned single GPU (GPU 0 by default) in an isolated
FastAPI server subprocess, polls /health fail-fast, runs src/experiment_runner.py
against localhost, persists results to Kaggle working storage (/kaggle/working/results)
or a custom directory, and recovers cleanly from interruptions.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import httpx

DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(DEFAULT_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(DEFAULT_PROJECT_ROOT))

from src.evaluator import evaluate_results
from src.experiment_runner import ExperimentSummary, run_experiment, select_models
from src.inference_client import load_models_config

PILOT_LIMIT_PER_CATEGORY = 3
KAGGLE_ROOT = Path("/kaggle")
KAGGLE_DEFAULT_RESULTS_DIR = Path("/kaggle/working/results")
KAGGLE_DEFAULT_HF_CACHE_DIR = Path("/kaggle/tmp/hf_cache")


def is_kaggle_environment(kaggle_root: Path = KAGGLE_ROOT) -> bool:
    """Return True when running inside a Kaggle Notebook environment."""
    return kaggle_root.exists() and (kaggle_root / "working").exists()


def resolve_results_dir(
    results_dir: Path | str | None = None,
    *,
    project_root: Path = DEFAULT_PROJECT_ROOT,
    is_kaggle: bool | None = None,
) -> Path:
    """Resolve persistent results directory (using /kaggle/working/results on Kaggle)."""
    if results_dir is not None:
        return Path(results_dir)
    kaggle = is_kaggle_environment() if is_kaggle is None else is_kaggle
    if kaggle:
        return KAGGLE_DEFAULT_RESULTS_DIR
    return project_root / "results"


def resolve_hf_cache_dir(
    hf_cache_dir: Path | str | None = None,
    *,
    is_kaggle: bool | None = None,
) -> Path:
    """Resolve temporary HF cache directory (using /kaggle/tmp/hf_cache on Kaggle)."""
    if hf_cache_dir is not None:
        return Path(hf_cache_dir)
    env_hf_home = (os.getenv("HF_HOME") or "").strip()
    if env_hf_home:
        return Path(env_hf_home)
    kaggle = is_kaggle_environment() if is_kaggle is None else is_kaggle
    if kaggle:
        return KAGGLE_DEFAULT_HF_CACHE_DIR
    return Path.home() / ".cache" / "huggingface"


@dataclass(frozen=True)
class ColabRunReport:
    """Structured summary of a sequential Colab pipeline execution."""

    pilot: bool
    results_path: Path
    metadata_path: Path
    models_attempted: list[str]
    models_completed: list[str]
    models_failed: dict[str, str]
    summaries: list[ExperimentSummary]
    recovered_corrupt_tail: bool


def resolve_colab_output_paths(
    *,
    results_dir: Path,
    pilot: bool,
) -> tuple[Path, Path, Path]:
    """Return isolated (results_path, metadata_path, eval_output_dir) paths."""
    if pilot:
        return (
            results_dir / "pilot_raw_results.jsonl",
            results_dir / "pilot_experiment_metadata.json",
            results_dir / "pilot_eval",
        )
    return (
        results_dir / "raw_results.jsonl",
        results_dir / "experiment_metadata.json",
        results_dir,
    )


def recover_truncated_jsonl_tail(results_path: Path) -> bool:
    """Check JSONL integrity and safely remove an incomplete trailing line if crashed mid-write.

    Returns True if a truncated trailing line was quarantined and removed.
    Raises ValueError if corruption appears anywhere before the final non-empty line.
    """
    if not results_path.exists() or results_path.stat().st_size == 0:
        return False

    raw_lines = results_path.read_text(encoding="utf-8").splitlines()
    non_empty = [(idx, line) for idx, line in enumerate(raw_lines) if line.strip()]
    if not non_empty:
        return False

    for pos, (orig_idx, line) in enumerate(non_empty):
        try:
            json.loads(line)
        except json.JSONDecodeError as exc:
            is_last = pos == len(non_empty) - 1
            if not is_last:
                raise ValueError(
                    f"Corrupted JSONL line at {results_path}:{orig_idx + 1} "
                    "(mid-file corruption cannot be auto-repaired)."
                ) from exc

            backup_path = results_path.with_suffix(results_path.suffix + ".corrupt_tail.bak")
            shutil.copy2(results_path, backup_path)
            valid_lines = [raw_lines[i] for i, _ in non_empty[:-1]]
            results_path.write_text(
                ("\n".join(valid_lines) + "\n") if valid_lines else "",
                encoding="utf-8",
            )
            print(
                f"WARNING: Quarantined truncated trailing JSONL line at {results_path}:{orig_idx + 1}. "
                f"Backup saved to {backup_path}."
            )
            return True

    return False


def preflight_check(
    *,
    results_dir: Path,
    models_cfg: Mapping[str, Any],
    selected_models: Sequence[str],
    gpu_id: int = 0,
    hf_cache_dir: Path | None = None,
    require_cuda: bool = True,
    require_hf_token_for_gated: bool = True,
) -> None:
    """Verify writable storage, pinned GPU availability, and gated-model credentials."""
    if isinstance(gpu_id, bool) or int(gpu_id) < 0:
        raise ValueError(f"gpu_id must be a non-negative integer, got {gpu_id!r}.")
    gpu_id = int(gpu_id)

    results_dir.mkdir(parents=True, exist_ok=True)
    probe_file = results_dir / ".write_probe"
    probe_file.write_text("ok", encoding="utf-8")
    probe_file.unlink(missing_ok=True)

    if hf_cache_dir is not None:
        hf_cache_dir.mkdir(parents=True, exist_ok=True)
        hf_probe = hf_cache_dir / ".write_probe"
        hf_probe.write_text("ok", encoding="utf-8")
        hf_probe.unlink(missing_ok=True)

    model_entries = {m["id"]: m for m in models_cfg.get("models", [])}
    if require_hf_token_for_gated:
        gated_models = [
            mid for mid in selected_models if model_entries.get(mid, {}).get("gated")
        ]
        if gated_models and not (os.getenv("HF_TOKEN") or "").strip():
            raise RuntimeError(
                f"Model(s) {gated_models} are gated on Hugging Face. "
                "Accept the license on Hugging Face and set HF_TOKEN (e.g., via Kaggle Secrets or env var) before starting."
            )

    if require_cuda:
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "PyTorch is not installed. Enable a GPU runtime on Kaggle or run: pip install -r requirements-colab.txt"
            ) from exc
        if not torch.cuda.is_available():
            raise RuntimeError(
                "No CUDA GPU detected. Enable a Tesla T4 GPU accelerator in Kaggle (Settings -> Accelerator -> GPU T4 x2) or Google Colab."
            )
        device_count = (
            int(torch.cuda.device_count())
            if hasattr(torch.cuda, "device_count")
            else 1
        )
        if gpu_id >= device_count:
            raise RuntimeError(
                f"Requested GPU {gpu_id}, but only {device_count} CUDA device(s) detected."
            )
        if hasattr(torch.cuda, "set_device"):
            torch.cuda.set_device(gpu_id)
        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info(gpu_id)
        except TypeError:
            free_bytes, total_bytes = torch.cuda.mem_get_info()
        print(
            f"GPU check OK (pinned GPU {gpu_id} of {device_count}): "
            f"{torch.cuda.get_device_name(gpu_id)} | "
            f"Free VRAM: {free_bytes / (1024**3):.2f} GB / {total_bytes / (1024**3):.2f} GB"
        )


def _cleanup_hf_model_cache(
    hf_repo: str,
    hf_cache_dir: Path | None = None,
) -> None:
    """Remove cached Hugging Face weights for a single repo to free disk space."""
    hf_home = resolve_hf_cache_dir(hf_cache_dir)
    hub_dir = hf_home / "hub"
    repo_folder = hub_dir / f"models--{hf_repo.replace('/', '--')}"
    if repo_folder.exists():
        shutil.rmtree(repo_folder, ignore_errors=True)
        print(f"Cleaned HF cache for {hf_repo}: {repo_folder}")


def _tail_log(log_path: Path, max_lines: int = 30) -> str:
    """Read the last N lines of a server log file for crash diagnostics."""
    if not log_path.exists():
        return "(no server log available)"
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-max_lines:])


def _default_launch_server(
    project_root: Path,
    hf_repo: str,
    host: str,
    port: int,
    log_path: Path,
    *,
    gpu_id: int = 0,
    hf_cache_dir: Path | None = None,
) -> tuple[subprocess.Popen[str], Any]:
    """Start scripts/colab_server.py for a single model as an isolated single-GPU subprocess."""
    if isinstance(gpu_id, bool) or int(gpu_id) < 0:
        raise ValueError(f"gpu_id must be a non-negative integer, got {gpu_id!r}.")
    gpu_id = int(gpu_id)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_handle = log_path.open("w", encoding="utf-8")
    cmd = [
        sys.executable,
        str(project_root / "scripts" / "colab_server.py"),
        "--model",
        hf_repo,
        "--host",
        host,
        "--port",
        str(port),
        "--gpu-id",
        str(gpu_id),
    ]
    env = os.environ.copy()
    if gpu_id == 0:
        # Expose only GPU 0 inside the server process on multi-GPU hosts (e.g., Kaggle 2x T4).
        env["CUDA_VISIBLE_DEVICES"] = "0"
    if hf_cache_dir is not None:
        cache_path = Path(hf_cache_dir)
        env["HF_HOME"] = str(cache_path)
        env["HF_HUB_CACHE"] = str(cache_path / "hub")

    proc = subprocess.Popen(
        cmd,
        cwd=str(project_root),
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
    )
    return proc, log_handle


def _invoke_server_launcher(
    launcher: Callable[..., tuple[Any, Any]],
    *,
    project_root: Path,
    hf_repo: str,
    host: str,
    port: int,
    log_path: Path,
    gpu_id: int,
    hf_cache_dir: Path | None,
) -> tuple[Any, Any]:
    """Call server launcher while passing gpu_id/hf_cache_dir when supported."""
    sig = inspect.signature(launcher)
    accepts_kwargs = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    extra_kwargs: dict[str, Any] = {}
    if accepts_kwargs or "gpu_id" in sig.parameters:
        extra_kwargs["gpu_id"] = gpu_id
    if accepts_kwargs or "hf_cache_dir" in sig.parameters:
        extra_kwargs["hf_cache_dir"] = hf_cache_dir
    return launcher(project_root, hf_repo, host, port, log_path, **extra_kwargs)


def _default_wait_for_health(
    *,
    proc: Any,
    base_url: str,
    timeout_sec: float,
    log_path: Path,
    expected_model: str | None = None,
    poll_interval_sec: float = 1.0,
) -> None:
    """Poll /health and verify the server reports the expected model."""
    health_url = f"{base_url.rstrip('/')}/health"
    deadline = time.monotonic() + timeout_sec

    while time.monotonic() < deadline:
        exit_code = proc.poll()
        if exit_code is not None:
            raise RuntimeError(
                f"Colab inference server exited unexpectedly with code {exit_code}.\n"
                f"Server log tail ({log_path}):\n{_tail_log(log_path)}"
            )
        try:
            resp = httpx.get(health_url, timeout=3.0)
            if resp.status_code == 200:
                payload = resp.json()
                actual_model = payload.get("model")

                if expected_model is not None and actual_model != expected_model:
                    raise RuntimeError(
                        f"Server model mismatch: expected '{expected_model}', "
                        f"but health endpoint reported '{actual_model}'."
                    )
                return
        except httpx.HTTPError:
            pass
        time.sleep(poll_interval_sec)

    raise TimeoutError(
        f"Timed out after {timeout_sec}s waiting for {health_url}.\n"
        f"Server log tail ({log_path}):\n{_tail_log(log_path)}"
    )


def _stop_server_process(proc: Any, log_handle: Any = None) -> None:
    """Gracefully terminate or kill the server subprocess and close log file."""
    try:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
    finally:
        if log_handle is not None:
            log_handle.close()


def run_colab_pipeline(
    *,
    project_root: Path | None = None,
    results_dir: Path | str | None = None,
    hf_cache_dir: Path | str | None = None,
    model_ids: Sequence[str] | None = None,
    pilot: bool = False,
    limit_per_category: int | None = None,
    host: str = "127.0.0.1",
    port: int = 8000,
    gpu_id: int = 0,
    startup_timeout_sec: float = 600.0,
    resume: bool = True,
    cleanup_hf_cache: bool = False,
    run_eval: bool = False,
    continue_on_error: bool = False,
    require_cuda: bool = True,
    require_hf_token_for_gated: bool = True,
    server_launcher: Callable[..., tuple[Any, Any]] | None = None,
    health_waiter: Callable[..., None] | None = None,
    experiment_fn: Callable[..., ExperimentSummary] | None = None,
) -> ColabRunReport:
    """Orchestrate sequential per-model execution on Colab / Kaggle Tesla T4."""
    if isinstance(gpu_id, bool) or int(gpu_id) < 0:
        raise ValueError(f"gpu_id must be a non-negative integer, got {gpu_id!r}.")
    gpu_id = int(gpu_id)

    root = project_root if project_root is not None else DEFAULT_PROJECT_ROOT
    models_cfg_path = root / "configs" / "models.yaml"
    models_cfg = load_models_config(models_cfg_path)
    selected_models = select_models(models_cfg, model_ids)

    target_results_dir = resolve_results_dir(results_dir, project_root=root)
    resolved_hf_cache = resolve_hf_cache_dir(hf_cache_dir)
    probe_hf_cache = (
        resolved_hf_cache
        if (hf_cache_dir is not None or is_kaggle_environment())
        else None
    )

    results_path, metadata_path, eval_dir = resolve_colab_output_paths(
        results_dir=target_results_dir,
        pilot=pilot,
    )
    if pilot and (
        results_path.name == "raw_results.jsonl"
        or metadata_path.name == "experiment_metadata.json"
    ):
        raise ValueError("Pilot outputs must never overwrite final research files.")

    effective_limit = PILOT_LIMIT_PER_CATEGORY if pilot else limit_per_category

    preflight_check(
        results_dir=target_results_dir,
        models_cfg=models_cfg,
        selected_models=selected_models,
        gpu_id=gpu_id,
        hf_cache_dir=probe_hf_cache,
        require_cuda=require_cuda,
        require_hf_token_for_gated=require_hf_token_for_gated,
    )
    recovered_tail = recover_truncated_jsonl_tail(results_path)

    launcher = server_launcher or _default_launch_server
    waiter = health_waiter or _default_wait_for_health
    runner = experiment_fn or run_experiment

    model_lookup = {m["id"]: m for m in models_cfg["models"]}
    base_url = f"http://{host}:{port}"

    models_attempted: list[str] = []
    models_completed: list[str] = []
    models_failed: dict[str, str] = {}
    summaries: list[ExperimentSummary] = []

    for mid in selected_models:
        models_attempted.append(mid)
        model_entry = model_lookup[mid]
        hf_repo = model_entry["provider_model_ids"]["colab_t4"]
        log_path = target_results_dir / "logs" / f"colab_server_{mid}.log"

        print(f"\n=== Starting T4 GPU {gpu_id} server for {mid} ({hf_repo}) ===")
        proc = None
        log_handle = None
        try:
            proc, log_handle = _invoke_server_launcher(
                launcher,
                project_root=root,
                hf_repo=hf_repo,
                host=host,
                port=port,
                log_path=log_path,
                gpu_id=gpu_id,
                hf_cache_dir=resolved_hf_cache,
            )
            waiter(
                proc=proc,
                base_url=base_url,
                timeout_sec=startup_timeout_sec,
                log_path=log_path,
                expected_model=hf_repo,
            )
            summary = runner(
                project_root=root,
                models_config_path=models_cfg_path,
                model_ids=[mid],
                provider="colab_t4",
                limit_per_category=effective_limit,
                results_path=results_path,
                metadata_path=metadata_path,
                resume=resume,
                dry_run=False,
            )
            summaries.append(summary)
            models_completed.append(mid)
            print(
                f"Completed {mid}: executed={summary.executed}, "
                f"skipped={summary.skipped_existing}, written={summary.records_written}"
            )
        except Exception as exc:
            models_failed[mid] = f"{exc.__class__.__name__}: {exc}"
            print(f"ERROR running {mid}: {models_failed[mid]}")
            if not continue_on_error:
                raise
        finally:
            _stop_server_process(proc, log_handle)
            if cleanup_hf_cache and mid in models_completed:
                _cleanup_hf_model_cache(hf_repo, hf_cache_dir=resolved_hf_cache)

    if run_eval and models_completed and results_path.exists():
        evaluate_results(raw_results_path=results_path, output_dir=eval_dir)

    return ColabRunReport(
        pilot=pilot,
        results_path=results_path,
        metadata_path=metadata_path,
        models_attempted=models_attempted,
        models_completed=models_completed,
        models_failed=models_failed,
        summaries=summaries,
        recovered_corrupt_tail=recovered_tail,
    )


def main() -> None:
    """CLI entry point for sequential Colab / Kaggle experiment runs."""
    parser = argparse.ArgumentParser(
        description="Run Reasoning-Tax experiments sequentially on Colab / Kaggle Tesla T4 (GPU 0)."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Persistent output directory (defaults to /kaggle/working/results on Kaggle, or <project>/results locally).",
    )
    parser.add_argument(
        "--hf-cache-dir",
        type=Path,
        default=None,
        help="Temporary HF cache directory (defaults to /kaggle/tmp/hf_cache on Kaggle, or $HF_HOME / ~/.cache/huggingface).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Subset of model IDs to run (default: all models sequentially).",
    )
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Run isolated 3-question-per-category pilot (54 inferences total).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional per-category question limit (overridden to 3 when --pilot is set).",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--gpu-id",
        type=int,
        default=0,
        help="CUDA GPU index to pin for single-GPU inference (default: 0).",
    )
    parser.add_argument("--startup-timeout", type=float, default=600.0)
    parser.add_argument("--cleanup-hf-cache", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    report = run_colab_pipeline(
        results_dir=args.results_dir,
        hf_cache_dir=args.hf_cache_dir,
        model_ids=args.models,
        pilot=args.pilot,
        limit_per_category=args.limit,
        host=args.host,
        port=args.port,
        gpu_id=args.gpu_id,
        startup_timeout_sec=args.startup_timeout,
        resume=not args.no_resume,
        cleanup_hf_cache=args.cleanup_hf_cache,
        run_eval=args.evaluate,
        continue_on_error=args.continue_on_error,
    )
    print(
        json.dumps(
            {
                "pilot": report.pilot,
                "results_path": str(report.results_path),
                "metadata_path": str(report.metadata_path),
                "models_attempted": report.models_attempted,
                "models_completed": report.models_completed,
                "models_failed": report.models_failed,
                "recovered_corrupt_tail": report.recovered_corrupt_tail,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
