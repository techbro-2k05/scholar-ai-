import json
import re
from typing import Any


def strip_reasoning_tokens(raw_output: str) -> str:
    """Strip <think>...</think> blocks emitted by reasoning models."""
    return re.sub(r'<think>.*?</think>', '', raw_output, flags=re.DOTALL).strip()


def extract_json(raw_text: str) -> str:
    """Strip markdown fences and return the first JSON object or array substring."""
    if not raw_text:
        raise ValueError('Empty LLM response')

    text = strip_reasoning_tokens(raw_text)
    fence_match = re.search(r'```(?:json)?\s*(.*?)\s*```', text, re.DOTALL | re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    decoder = json.JSONDecoder()
    for index, character in enumerate(text):
        if character not in '[{':
            continue
        try:
            _, end = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        return text[index:index + end]

    return text


def parse_json(raw_text: str) -> Any:
    """Parse JSON from a raw LLM response. Returns {} / [] on unrecoverable failure."""
    if not raw_text:
        return {}

    cleaned = strip_reasoning_tokens(raw_text)

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', cleaned, re.IGNORECASE)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass

    try:
        return json.loads(extract_json(cleaned))
    except (ValueError, json.JSONDecodeError):
        pass

    first_brace = cleaned.find('{')
    first_bracket = cleaned.find('[')
    if first_brace != -1 and (first_bracket == -1 or first_brace < first_bracket):
        slice_str = cleaned[first_brace:cleaned.rfind('}') + 1]
        try:
            return json.loads(slice_str)
        except json.JSONDecodeError:
            return {}
    if first_bracket != -1:
        slice_str = cleaned[first_bracket:cleaned.rfind(']') + 1]
        try:
            return json.loads(slice_str)
        except json.JSONDecodeError:
            return []
    return {}
