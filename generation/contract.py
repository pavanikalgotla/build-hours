"""Answer contract enforcement. Deterministic; runs after generation.

Checks: <=3 sentences, one allowlisted citation, no invented URLs, no advice
language, no computed/compared returns, and the mandatory date line.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict

from config.settings import Settings
from generation.prompt import NOT_IN_CONTEXT

MAX_SENTENCES = 3

URL_RE = re.compile(r"<?https?://[^\s<>)\]]+>?")
MD_LINK_RE = re.compile(r"\[([^\]]*)\]\((?:https?://)[^)]*\)")

ADVICE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\byou should\b", re.I),
    re.compile(r"\bwe (?:recommend|suggest|advise)\b", re.I),
    re.compile(r"\brecommend(?:ed|ing|ation)?\b", re.I),
    re.compile(r"\bgood time to (?:buy|invest|sell|enter|exit)\b", re.I),
    re.compile(r"\bbest (?:fund|scheme|option|sip)\b", re.I),
    re.compile(r"\bworth (?:buying|investing)\b", re.I),
    re.compile(r"\bwould (?:buy|sell|invest|hold)\b", re.I),
    re.compile(r"\bi (?:suggest|advise|recommend)\b", re.I),
    re.compile(r"\bguaranteed\b", re.I),
    re.compile(r"\bassured returns?\b", re.I),
    re.compile(r"\bmultibagger\b", re.I),
    re.compile(r"\bbuy (?:now|this|it)\b", re.I),
    re.compile(r"\bsell (?:now|this|it)\b", re.I),
    re.compile(r"\bhold (?:this|it)\b", re.I),
]

# A performance claim needs both a return-ish word and a number/percent.
PERFORMANCE_CONTEXT_RE = re.compile(
    r"\b(?:returns?|cagr|xirr|annualised|annualized|compounded|profit|gains?)\b",
    re.I,
)
PERCENT_RE = re.compile(r"(?:\+|-)?\d+(?:\.\d+)?\s*%")

_ABBREVIATIONS = {
    "rs", "mr", "mrs", "ms", "dr", "no", "vs", "e.g", "i.e", "etc", "approx", "p.a",
}


class ContractResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str
    citation_url: str
    notes: list[str] = []
    rejected: Literal[
        "not_in_context", "advice", "performance", "empty", None
    ] = None

    @property
    def ok(self) -> bool:
        return self.rejected is None


def split_sentences(text: str) -> list[str]:
    """Split into sentences, keeping abbreviations and decimals together."""
    stripped = text.strip()
    if not stripped:
        return []
    rough = re.split(r"(?<=[.!?])\s+", stripped)
    sentences: list[str] = []
    for fragment in rough:
        fragment = fragment.strip()
        if not fragment:
            continue
        if sentences:
            previous = sentences[-1]
            last_word = previous.rstrip(".!? ").split()[-1].lower() if previous.split() else ""
            first_token = fragment.split()[0]
            starts_lower = fragment[:1].islower()
            looks_numeric = bool(re.fullmatch(r"\d[\d,.]*%?", first_token.rstrip(".,;:")))
            if starts_lower or last_word in _ABBREVIATIONS or looks_numeric:
                sentences[-1] = f"{previous} {fragment}"
                continue
        sentences.append(fragment)
    return sentences


def cap_sentences(text: str, limit: int = MAX_SENTENCES) -> str:
    sentences = split_sentences(text)
    if len(sentences) <= limit:
        return text.strip()
    return " ".join(sentences[:limit]).strip()


def strip_urls(text: str) -> str:
    """Remove markdown links (keep their text) and bare URLs."""
    without_md = MD_LINK_RE.sub(r"\1", text)
    without_urls = URL_RE.sub("", without_md)
    without_urls = re.sub(r"[ \t]{2,}", " ", without_urls)
    without_urls = re.sub(r"\s+([.,;:!?])", r"\1", without_urls)
    return without_urls.strip()


def has_advice_language(text: str) -> bool:
    return any(pattern.search(text) for pattern in ADVICE_PATTERNS)


def has_performance_numbers(text: str, route: str = "fact") -> bool:
    if not PERCENT_RE.search(text):
        return False
    if route == "performance":
        return True
    return bool(PERFORMANCE_CONTEXT_RE.search(text))


def ensure_date_line(answer: str, last_updated: str) -> str:
    """Append the mandatory date line if it is not already present."""
    line = f"Last updated from sources: {last_updated}"
    body = answer.strip()
    if line in body:
        return body
    return f"{body}\n\n{line}"


def _pick_citation(
    settings: Settings, *candidates: str | None
) -> str:
    allowed = settings.allowed_citation_urls
    for candidate in candidates:
        if candidate and candidate in allowed:
            return candidate
    return settings.seed_urls[0]


def enforce(
    raw: str,
    *,
    settings: Settings,
    route: str = "fact",
    supporting_url: str | None = None,
    fallback_url: str | None = None,
) -> ContractResult:
    """Validate a model answer and produce the final body + citation."""
    citation_url = _pick_citation(settings, supporting_url, fallback_url)
    text = strip_urls(raw or "")

    if not text or text.strip() == NOT_IN_CONTEXT:
        return ContractResult(
            answer="", citation_url=citation_url, rejected="not_in_context"
        )

    if has_advice_language(text):
        return ContractResult(answer=text, citation_url=citation_url, rejected="advice")

    if has_performance_numbers(text, route):
        return ContractResult(
            answer=text, citation_url=citation_url, rejected="performance"
        )

    capped = cap_sentences(text)
    notes = ["trimmed_sentences"] if capped != text else []
    return ContractResult(answer=capped, citation_url=citation_url, notes=notes)


__all__ = [
    "ADVICE_PATTERNS",
    "MAX_SENTENCES",
    "ContractResult",
    "cap_sentences",
    "enforce",
    "ensure_date_line",
    "has_advice_language",
    "has_performance_numbers",
    "split_sentences",
    "strip_urls",
]
