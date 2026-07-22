"""Hindi text cleaning utilities."""

from __future__ import annotations

import re


def clean_hindi(text: str) -> str:
    if not isinstance(text, str):
        return ""
    # Keep Devanagari + whitespace; normalize spaces
    text = re.sub(r"[^\u0900-\u097F\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
