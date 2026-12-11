"""Pull a single choice letter (A-D) out of a model response."""
from __future__ import annotations

import re

# A letter not glued to other Latin letters/digits ("B입니다" counts, "BC" or "ABCD" does not).
_L = r"(?<![A-Za-z0-9])([ABCD])(?![A-Za-z0-9])"
_PATTERNS = [
    re.compile(r"^\s*\(?" + _L),  # answer starts with the letter: "B", "B.", "(B)"
    re.compile(r"(?:정답|답|answer)\s*[:：]?\s*(?:은|는)?\s*\(?" + _L, re.IGNORECASE),
    re.compile(_L),  # first standalone letter anywhere
]


def extract_letter(text: str | None) -> str | None:
    """Return 'A'-'D', or None when no choice can be found (scored as wrong)."""
    if not text:
        return None
    # Drop reasoning blocks some chat templates emit before the answer.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    for pattern in _PATTERNS:
        m = pattern.search(text)
        if m:
            return m.group(1).upper()
    return None
