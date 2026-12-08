"""Bonus S3: Strict JSON verifier for `net_quantity` output."""

import json
import re

_CANONICAL_INT_RE = re.compile(r"(?:0|-?[1-9][0-9]*)", re.ASCII)


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def verify_json_net_quantity(text: str, answer: str) -> float:
    """Verify JSON output containing only integer field `net_quantity`.

    Rejects duplicate keys, booleans (True/False), floats, stringified numbers,
    extra keys, invalid JSON, or mismatched integer values.
    """
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    if not _CANONICAL_INT_RE.fullmatch(answer):
        return 0.0

    try:
        parsed = json.loads(text, object_pairs_hook=_reject_duplicate_keys)
    except (ValueError, TypeError):
        return 0.0

    if not isinstance(parsed, dict) or set(parsed.keys()) != {"net_quantity"}:
        return 0.0

    value = parsed["net_quantity"]
    if isinstance(value, bool) or not isinstance(value, int):
        return 0.0

    return 1.0 if value == int(answer) else 0.0
