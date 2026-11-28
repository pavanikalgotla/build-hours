"""Intent router. Keyword-first; the LLM is only consulted when unclear.

Order (per architecture.md section 5.2):

    advice -> performance -> fact -> LLM classifier -> fact by default
"""

from __future__ import annotations

import re
from typing import Protocol

from pydantic import BaseModel, ConfigDict

from config.settings import Settings
from app.models import Route

# (label, pattern) pairs. The label appears in the trace reason.
ADVICE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("should i", re.compile(r"\bshould (?:i|we|one)\b", re.I)),
    ("buy or sell", re.compile(r"\b(?:buy|sell|hold)\s*(?:/|or|,)\s*(?:buy|sell|hold)\b", re.I)),
    ("good time", re.compile(r"\b(?:good|right|best) time to (?:buy|invest|sell|enter|exit)\b", re.I)),
    ("which is better", re.compile(r"\bwhich (?:one |fund |scheme )?is better\b", re.I)),
    ("best fund", re.compile(r"\bbest (?:fund|scheme|option|sip|mutual fund)\b", re.I)),
    ("recommend", re.compile(r"\b(?:recommend|recommendation|suggest|suggestion)\w*\b", re.I)),
    ("worth it", re.compile(r"\bworth (?:buying|investing|it)\b", re.I)),
    ("portfolio", re.compile(r"\b(?:portfolio|asset allocation|allocate|allocation)\b", re.I)),
    ("suitable for me", re.compile(r"\b(?:suitable|right|good) for me\b", re.I)),
    ("prediction", re.compile(r"\bwill (?:it|this|the fund|nav|price) (?:go up|rise|fall|double|give)\b", re.I)),
    ("guaranteed", re.compile(r"\b(?:guaranteed|assured) (?:returns?|profit|gains?)\b", re.I)),
    ("multibagger", re.compile(r"\bmultibagger\b", re.I)),
    ("should invest", re.compile(r"\bshould (?:i|we) (?:invest|put|park)\b", re.I)),
]

PERFORMANCE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("compare", re.compile(r"\b(?:compare|comparison|versus|vs\.?)\b", re.I)),
    ("rank", re.compile(r"\b(?:rank|ranking|ranked|category average|peer)\w*\b", re.I)),
    ("returns", re.compile(r"\b(?:returns?|cagr|xirr|annualised|annualized|absolute return|rolling return)\b", re.I)),
    ("performance", re.compile(r"\bperform(?:s|ed|ance|ing)?\b", re.I)),
    ("return horizon", re.compile(r"\b(?:1|3|5|10)[\s\-]?(?:year|yr)s?\b", re.I)),
    ("nav history", re.compile(r"\bnav (?:history|graph|chart|trend)\b", re.I)),
    ("profit", re.compile(r"\b(?:profit|how much (?:will|would)|grow my money|multiply my money)\b", re.I)),
    ("past", re.compile(r"\bpast performance\b", re.I)),
]

FACT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("expense ratio", re.compile(r"\bexpense ratio\b|\bexpense\b", re.I)),
    ("exit load", re.compile(r"\bexit load\b|\bexit\b", re.I)),
    ("minimum sip", re.compile(r"\b(?:min|minimum|min\.) ?(?:for )?sip\b|\bsip (?:amount|minimum)\b", re.I)),
    ("minimum investment", re.compile(r"\b(?:min|minimum|min\.) (?:investment|withdrawal|lumpsum|amount)\b", re.I)),
    ("lock-in", re.compile(r"\block[\s\-]?in\b|\blockin\b", re.I)),
    ("riskometer", re.compile(r"\briskometer\b|\brisk (?:level|grade|category)\b", re.I)),
    ("benchmark", re.compile(r"\bbenchmark\b", re.I)),
    ("nav", re.compile(r"\bnav\b|\bnet asset value\b", re.I)),
    ("fund manager", re.compile(r"\bfund manager\b|\bmanager\b", re.I)),
    ("aum", re.compile(r"\baum\b|\bfund size\b|\bassets under management\b", re.I)),
    ("category", re.compile(r"\bcategory\b|\bscheme type\b", re.I)),
    ("statement", re.compile(r"\b(?:statement|capital[\s\-]?gains?)\b|\bdownload\b", re.I)),
    ("fund house", re.compile(r"\bfund house\b|\bamc\b|\basset management company\b", re.I)),
    ("how to invest", re.compile(r"\bhow (?:to|do i|can i) (?:invest|buy|start|download|get)\b", re.I)),
    ("tax", re.compile(r"\b(?:tax|stamp duty|turnover|launch date|scheme type)\b", re.I)),
]


class LLMClassifier(Protocol):
    def generate(self, prompt: str, system: str = "") -> str:  # pragma: no cover - protocol
        ...


class RouteDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    route: Route
    reason: str


def _first_match(
    patterns: list[tuple[str, re.Pattern[str]]], text: str
) -> str | None:
    for label, pattern in patterns:
        if pattern.search(text):
            return label
    return None


def keyword_route(question: str) -> RouteDecision | None:
    """Deterministic classification; ``None`` when no keyword is conclusive."""
    text = question.strip()
    if not text:
        return None

    for route, patterns in (
        ("advice", ADVICE_PATTERNS),
        ("performance", PERFORMANCE_PATTERNS),
        ("fact", FACT_PATTERNS),
    ):
        label = _first_match(patterns, text)
        if label is not None:
            return RouteDecision(route=route, reason=f"keyword: {label}")
    return None


CLASSIFIER_SYSTEM = (
    "You classify a user's question about HDFC Mutual Fund pages on Groww into "
    "exactly one label: fact, advice, performance, or pii. "
    "fact = a published scheme fact (expense ratio, exit load, minimum SIP, "
    "lock-in, riskometer, benchmark, NAV, fund manager, AUM, statement steps). "
    "advice = buy/sell/hold opinions, recommendations, portfolio or suitability. "
    "performance = returns, comparisons, rankings, or predictions. "
    "pii = the user shares a PAN, Aadhaar, account number, OTP, email, or phone. "
    "Reply with only the single label."
)


def classify_with_llm(question: str, llm: LLMClassifier) -> RouteDecision | None:
    try:
        raw = llm.generate(question, system=CLASSIFIER_SYSTEM)
    except Exception:  # noqa: BLE001 - a classifier failure falls back to fact
        return None
    match = re.search(r"\b(fact|advice|performance|pii)\b", raw or "", re.I)
    if not match:
        return None
    return RouteDecision(route=match.group(1).lower(), reason="llm: classifier")


def route(
    question: str,
    settings: Settings | None = None,
    llm: LLMClassifier | None = None,
) -> RouteDecision:
    """Classify a question. Defaults to ``fact`` when nothing else is clear."""
    decision = keyword_route(question)
    if decision is not None:
        return decision

    if llm is not None:
        llm_decision = classify_with_llm(question, llm)
        if llm_decision is not None:
            return llm_decision

    return RouteDecision(route="fact", reason="default: fact")


__all__ = [
    "ADVICE_PATTERNS",
    "FACT_PATTERNS",
    "PERFORMANCE_PATTERNS",
    "RouteDecision",
    "classify_with_llm",
    "keyword_route",
    "route",
]
