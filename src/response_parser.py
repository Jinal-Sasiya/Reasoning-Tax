"""Response parsing utilities for extracting Final Answer without mutating raw output."""

from __future__ import annotations

import re
from dataclasses import dataclass

# Matches "Final Answer:" (with optional markdown bold/whitespace) followed by content
# on the same line or the next non-empty line.
_FINAL_ANSWER_PATTERN = re.compile(
    r"(?im)^[ \t]*(?:#{1,6}[ \t]*)?(?:\*\*)?final[ \t]+answer(?:\*\*)?[ \t]*:[ \t]*(?:\*\*)?[ \t]*([^\r\n]*)"
)
_ANSWER_LABEL_PATTERN = re.compile(
    r"(?im)^[ \\t]*answer[ \\t]*:[ \\t]*(.+?)[ \\t]*$"
)

_NUMERIC_ANGLE_PATTERN = re.compile(
    r"^\s*<\s*([-+]?(?:\d[\d,]*(?:\.\d+)?|\.\d+))\s*>\s*$"
)

_ANSWER_TAG_PATTERN = re.compile(
    r"(?is)<answer>(.*?)(?:</answer>|$)"
)
_REASONING_PATTERN = re.compile(
    r"(?is)(?:^|\n)[ \t]*(?:\*\*)?reasoning(?:\*\*)?[ \t]*:[ \t]*(.*?)(?=\n[ \t]*(?:\*\*)?final[ \t]+answer(?:\*\*)?[ \t]*:|$)"
)
_REASONING_PREFIX_RE = re.compile(r"(?im)^[ \t]*(?:\*\*)?reasoning(?:\*\*)?[ \t]*:")
_CONCISE_NUMERIC_RE = re.compile(
    r"^[+-]?\s*[$€£]?\s*(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:\s*/\s*\d+)?(?:\s*%|\s+[a-zA-Z]{1,20})?\.?$"
)
_CONCISE_MC_RE = re.compile(
    r"^(?:(?:option|choice)\s+([A-Ea-e])(?:\s*[\.:\-\)]\s*.*)?|[\(\[]([A-Ea-e])[\)\]](?:\s*[\.:\-\)]\s*.*)?|([A-Ea-e])(?:\s*[\.:\-\)]\s*.*)?)$",
    re.IGNORECASE,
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
    """Strip surrounding whitespace, XML <answer> wrappers, and outer markdown markers."""
    cleaned = value.strip()
    while cleaned:
        prev = cleaned
        # Strip complete or unclosed <answer>...</answer> wrappers emitted verbatim from prompt cues.
        cleaned = re.sub(r"(?is)^<answer>\s*", "", cleaned)
        cleaned = re.sub(r"(?is)\s*</answer>$", "", cleaned)
        if len(cleaned) >= 4 and cleaned.startswith("**") and cleaned.endswith("**"):
            cleaned = cleaned[2:-2].strip()
        if len(cleaned) >= 2 and cleaned.startswith("`") and cleaned.endswith("`"):
            cleaned = cleaned[1:-1].strip()
        # Remove dangling trailing "**" left when "**Final Answer: X**" was split after ":".
        if cleaned.endswith("**") and not cleaned.startswith("**"):
            cleaned = cleaned[:-2].strip()
        cleaned = cleaned.strip()
        if cleaned == prev:
            break
    return cleaned if cleaned else None


def _extract_final_answer_with_method(raw_response: str) -> tuple[str | None, str]:
    """Return (extracted_answer, extraction_method) without mutating raw_response."""
    if not isinstance(raw_response, str) or not raw_response.strip():
        return None, "none"

    matches = list(_FINAL_ANSWER_PATTERN.finditer(raw_response))
    if matches:
        last_match = matches[-1]
        inline_value = _clean_extracted_value(last_match.group(1))
        if inline_value is not None:
            return inline_value, "final_answer_tag"

        # Handle "Final Answer:\n<value>" when the model places the answer on the next line.
        remainder = raw_response[last_match.end() :]
        for line in remainder.splitlines():
            candidate = _clean_extracted_value(line)
            if candidate is not None:
                return candidate, "final_answer_tag"

    tag_matches = list(_ANSWER_TAG_PATTERN.finditer(raw_response))
    if tag_matches:
        tagged_value = _clean_extracted_value(tag_matches[-1].group(1))
        if tagged_value is not None:
            return tagged_value, "answer_tag"

    # Handle explicit standalone "Answer: ..." labels.
    answer_matches = list(_ANSWER_LABEL_PATTERN.finditer(raw_response))
    if answer_matches:
        labeled_value = _clean_extracted_value(answer_matches[-1].group(1))
        if labeled_value is not None:
            return labeled_value, "answer_label"

    # Handle numeric answers enclosed in angle brackets, e.g. <8.75>.
    numeric_match = _NUMERIC_ANGLE_PATTERN.fullmatch(raw_response.strip())
    if numeric_match:
        return numeric_match.group(1).replace(",", ""), "numeric_angle_brackets"

    # Strictly bounded fallback for single-line bare completions (e.g., "12", "A.", "B. slurred speech").
    if not _REASONING_PREFIX_RE.search(raw_response):
        stripped = raw_response.strip()
        if "\n" not in stripped and "\r" not in stripped:
            candidate = _clean_extracted_value(stripped)
            if candidate is not None and (
                _CONCISE_NUMERIC_RE.match(candidate) or _CONCISE_MC_RE.match(candidate)
            ):
                return candidate, "concise_fallback"

    return None, "none"


def extract_final_answer(raw_response: str) -> str | None:
    """Extract the Final Answer field from raw model text without modifying it."""
    answer, _method = _extract_final_answer_with_method(raw_response)
    return answer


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

    final_answer, extraction_method = _extract_final_answer_with_method(raw_response)
    reasoning_text = extract_reasoning_text(raw_response)
    return ParsedResponse(
        raw_response=raw_response,
        final_answer=final_answer,
        reasoning_text=reasoning_text,
        extracted=final_answer is not None,
        extraction_method=extraction_method,
    )
