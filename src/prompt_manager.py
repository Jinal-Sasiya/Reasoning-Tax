"""Prompt template loading and formatting utilities for Reasoning-Tax."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = DEFAULT_PROJECT_ROOT / "configs" / "config.yaml"

STRATEGY_TEMPLATE_MAP: dict[str, str] = {
    "direct": "direct_prompt.txt",
    "reasoning": "reasoning_prompt.txt",
    "cot": "reasoning_prompt.txt",
}


def resolve_prompts_dir(
    prompts_dir: Path | str | None = None,
    config_path: Path | str | None = None,
) -> Path:
    """Resolve the prompts directory from an explicit path or project config."""
    if prompts_dir is not None:
        return Path(prompts_dir)

    cfg_path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if cfg_path.exists():
        with cfg_path.open("r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle) or {}
        rel_dir = config.get("paths", {}).get("prompts_dir", "prompts")
        return cfg_path.parent.parent / rel_dir

    return DEFAULT_PROJECT_ROOT / "prompts"


def normalize_strategy_name(strategy: str) -> str:
    """Validate and normalize a prompting strategy identifier."""
    if not isinstance(strategy, str) or not strategy.strip():
        raise ValueError("Prompting strategy must be a non-empty string.")
    normalized = strategy.strip().lower()
    if normalized not in STRATEGY_TEMPLATE_MAP:
        supported = ", ".join(sorted(STRATEGY_TEMPLATE_MAP.keys()))
        raise ValueError(
            f"Unsupported prompting strategy '{strategy}'. Supported: {supported}."
        )
    return normalized


def select_template_path(
    strategy: str,
    prompts_dir: Path | str | None = None,
) -> Path:
    """Return the template file path corresponding to the requested strategy."""
    normalized = normalize_strategy_name(strategy)
    base_dir = resolve_prompts_dir(prompts_dir)
    return base_dir / STRATEGY_TEMPLATE_MAP[normalized]


def load_prompt_template(
    strategy: str,
    prompts_dir: Path | str | None = None,
) -> str:
    """Load the raw prompt template text for a prompting strategy."""
    template_path = select_template_path(strategy, prompts_dir=prompts_dir)
    if not template_path.exists():
        raise FileNotFoundError(
            f"Prompt template not found for strategy '{strategy}': {template_path}"
        )
    return template_path.read_text(encoding="utf-8")


def _normalize_options(
    options: Mapping[str, str] | Sequence[str] | None,
) -> list[tuple[str, str]]:
    """Normalize options mapping or sequence into ordered (label, text) pairs."""
    if options is None:
        return []
    if isinstance(options, Mapping):
        pairs: list[tuple[str, str]] = []
        for label, text in options.items():
            if not isinstance(label, str) or not label.strip():
                raise ValueError("Option label must be a non-empty string.")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Option text for '{label}' must be non-empty.")
            pairs.append((label.strip(), text.strip()))
        return pairs
    if isinstance(options, Sequence) and not isinstance(options, (str, bytes)):
        pairs = []
        for idx, text in enumerate(options):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Option text at index {idx} must be non-empty.")
            label = chr(ord("A") + idx)
            pairs.append((label, text.strip()))
        return pairs
    raise TypeError("Options must be a mapping, a sequence of strings, or None.")


def format_options_section(
    options: Mapping[str, str] | Sequence[str] | None,
) -> str:
    """Format multiple-choice options into a prompt block, or '' if none."""
    pairs = _normalize_options(options)
    if not pairs:
        return ""
    lines = ["", "Options:"]
    lines.extend(f"{label}. {text}" for label, text in pairs)
    return "\n".join(lines) + "\n"


def build_answer_instruction(
    options: Mapping[str, str] | Sequence[str] | None,
) -> str:
    """Build consistent final-answer formatting instructions for the item type."""
    pairs = _normalize_options(options)
    if pairs:
        labels = ", ".join(label for label, _ in pairs)
        return (
            f"Provide only the single selected option letter ({labels}) as <answer>."
        )
    return "Provide only the final numerical value as <answer>."


def insert_question_and_options(
    template: str,
    question: str,
    options: Mapping[str, str] | Sequence[str] | None = None,
) -> str:
    """Insert question text, optional choices, and answer instruction into template."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a non-empty string.")

    options_section = format_options_section(options)
    answer_instruction = build_answer_instruction(options)

    # Use literal replacement to stay safe when questions contain '{' or '}' (e.g., math sets).
    formatted = (
        template.replace("{question}", question.strip())
        .replace("{options_section}", options_section)
        .replace("{answer_instruction}", answer_instruction)
    )
    return formatted.strip() + "\n"


def build_prompt(
    record: Mapping[str, Any],
    strategy: str,
    prompts_dir: Path | str | None = None,
) -> str:
    """Select strategy template and format a prompt from a normalized dataset record.

    Only 'question' and 'options' are read from the record so that reference answers,
    reasoning traces, and dataset metadata are never exposed to the model.
    """
    if not isinstance(record, Mapping):
        raise TypeError("Record must be a mapping containing 'question' and 'options'.")

    question = record.get("question")
    options = record.get("options")
    template = load_prompt_template(strategy, prompts_dir=prompts_dir)
    return insert_question_and_options(
        template=template,
        question=question,
        options=options,
    )
