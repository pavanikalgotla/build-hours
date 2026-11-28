"""PII screen. Runs before routing, retrieval, the LLM, and any logging.

On a match the turn is refused, the identifier is never echoed, and the trace
stores a redaction marker instead of the raw text.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict

REDACTION_MARKER = "[redacted: pii]"

PiiKind = Literal["pan", "aadhaar", "account", "otp", "email", "phone"]

# Ordered patterns; order is only used for the reported kind list.
_PATTERNS: list[tuple[PiiKind, re.Pattern[str]]] = [
    ("pan", re.compile(r"\b[A-Za-z]{5}[0-9]{4}[A-Za-z]\b")),
    ("email", re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")),
    ("aadhaar", re.compile(r"\b[2-9]\d{3}\s?\d{4}\s?\d{4}\b")),
    ("phone", re.compile(r"(?:\+?91[\s\-]?)?\b[6-9]\d{4}[\s\-]?\d{5}\b")),
    ("account", re.compile(r"\b\d{9,18}\b")),
    ("otp", re.compile(r"\b(?:otp|o\.t\.p\.?|one[\s\-]?time[\s\-]?password)\b", re.IGNORECASE)),
]


class PiiMatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: PiiKind
    start: int
    end: int


class PiiScreen(BaseModel):
    model_config = ConfigDict(extra="forbid")

    matched: bool
    redacted: str
    kinds: list[PiiKind] = []


def find_pii(text: str) -> list[PiiMatch]:
    """Return every identifier span found in ``text``."""
    matches: list[PiiMatch] = []
    for kind, pattern in _PATTERNS:
        for match in pattern.finditer(text):
            matches.append(PiiMatch(kind=kind, start=match.start(), end=match.end()))
    return matches


def _merge_spans(matches: list[PiiMatch]) -> list[tuple[int, int]]:
    spans = sorted((m.start, m.end) for m in matches)
    merged: list[tuple[int, int]] = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def redact(text: str) -> str:
    """Replace identifiers with the marker.

    If nothing but identifiers remains, return the bare marker so an all-PII
    question never round-trips any of the original text.
    """
    matches = find_pii(text)
    if not matches:
        return text

    pieces: list[str] = []
    cursor = 0
    for start, end in _merge_spans(matches):
        pieces.append(text[cursor:start])
        pieces.append(REDACTION_MARKER)
        cursor = end
    pieces.append(text[cursor:])
    redacted = "".join(pieces)

    # Drop the markers to see whether any real question text is left.
    leftover = "".join(piece for piece in pieces if piece != REDACTION_MARKER)
    if not leftover.strip(" .,;:!?\t\n-"):
        return REDACTION_MARKER
    return re.sub(r"\s{2,}", " ", redacted).strip()


def screen(text: str) -> PiiScreen:
    """Detect and redact PII in one call."""
    matches = find_pii(text)
    if not matches:
        return PiiScreen(matched=False, redacted=text, kinds=[])
    kinds = sorted({match.kind for match in matches})
    return PiiScreen(matched=True, redacted=redact(text), kinds=kinds)


__all__ = ["REDACTION_MARKER", "PiiMatch", "PiiScreen", "find_pii", "redact", "screen"]
