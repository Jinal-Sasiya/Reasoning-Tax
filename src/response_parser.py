"""Response parsing utilities for extracting Final Answer without mutating raw output."""

from __future__ import annotations

import re
from dataclasses import dataclass

# Matches "Final Answer:" (with optional markdown bold/whitespace) followed by content
# on the same line or the next non-empty line.
_FINAL_ANSWER_PATTERN = re.compile(
    r"(?im)^[ \t]*(?:\*\*)?final[ \t]+answer(?:\*\*)?[ \t]*:[ \t]*(?:\*\*)?[ \t]*([^\r\n]*)"
)
_REASONING_PATTERN = re.compile(
    r"(?is)(?:^|\n)[ \t]*(?:\*\*)?reasoning(?:\*\*)?[ \t]*:[ \t]*(.*?)(?=\n[ \t]*(?:\*\*)?final[ \t]+answer(?:\*\*)?[ \t]*:|$)"
)


@dataclass(frozen=True)
class ParsedResponse:
    """Structured extraction view over an unmodified raw LLM response."""

    raw_response: str
    final_answer: str | None
    reasoning_text: str | None
    extracted: bool
    extraction_method: str


def _clean_extracted_value(value: str) -> str | None:
    """Strip surrounding whitespace and outer markdown wrappers from extracted text."""
    cleaned = value.strip()
    # Strip balanced markdown bold or inline code wrappers if the model emitted them.
    if len(cleaned) >= 4 and cleaned.startswith("**") and cleaned.endswith("**"):
        cleaned = cleaned[2:-2].strip()
    if len(cleaned) >= 2 and cleaned.startswith("`") and cleaned.endswith("`"):
        cleaned = cleaned[1:-1].strip()
    # Remove dangling trailing "**" left when "**Final Answer: X**" was split after ":".
    if cleaned.endswith("**") and not cleaned.startswith("**"):
        cleaned = cleaned[:-2].strip()
    return cleaned if cleaned else None


def extract_final_answer(raw_response: str) -> str | None:
    """Extract the Final Answer field from raw model text without modifying it."""
    if not isinstance(raw_response, str) or not raw_response.strip():
        return None

    matches = list(_FINAL_ANSWER_PATTERN.finditer(raw_response))
    if not matches:
        return None

    last_match = matches[-1]
    inline_value = _clean_extracted_value(last_match.group(1))
    if inline_value is not None:
        return inline_value

    # Handle "Final Answer:\n<value>" when the model places the answer on the next line.
    remainder = raw_response[last_match.end() :]
    for line in remainder.splitlines():
        candidate = _clean_extracted_value(line)
        if candidate is not None:
            return candidate
    return None


def extract_reasoning_text(raw_response: str) -> str | None:
    """Extract the optional Reasoning section preceding Final Answer, if present."""
    if not isinstance(raw_response, str) or not raw_response.strip():
        return None
    match = _REASONING_PATTERN.search(raw_response)
    if not match:
        return None
    text = match.group(1).strip()
    return text if text else None


def parse_response(raw_response: str) -> ParsedResponse:
    """Parse raw model text into extracted Final Answer and Reasoning without mutation."""
    if not isinstance(raw_response, str):
        raise TypeError("raw_response must be a string.")

    final_answer = extract_final_answer(raw_response)
    reasoning_text = extract_reasoning_text(raw_response)
    return ParsedResponse(
        raw_response=raw_response,
        final_answer=final_answer,
        reasoning_text=reasoning_text,
        extracted=final_answer is not None,
        extraction_method="final_answer_tag" if final_answer is not None else "none",
    )
