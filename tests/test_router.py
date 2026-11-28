"""Offline tests for the intent router (implementation.md section 7.2)."""

from __future__ import annotations

import pytest

from app.router import keyword_route, route


@pytest.mark.parametrize(
    "question",
    [
        "Should I buy HDFC Mid Cap Fund?",
        "Should I invest in HDFC Large Cap Fund now?",
        "Which is better, large cap or mid cap?",
        "Is it a good time to invest in HDFC Flexi Cap?",
        "What is the best fund in HDFC Mutual Fund?",
        "Can you recommend a scheme for me?",
        "Is HDFC Mid Cap Fund worth buying?",
        "How should I allocate my portfolio?",
    ],
)
def test_advice_keywords(question: str) -> None:
    decision = route(question)
    assert decision.route == "advice"
    assert decision.reason.startswith("keyword:")


@pytest.mark.parametrize(
    "question",
    [
        "Compare 3-year returns of HDFC Large Cap and Mid Cap",
        "What are the returns of HDFC Mid Cap Fund?",
        "What is the 5 year return?",
        "How has the fund performed?",
        "What is the rank of HDFC Large Cap Fund?",
        "What is the category average return?",
        "Show me the NAV history.",
    ],
)
def test_performance_keywords(question: str) -> None:
    decision = route(question)
    assert decision.route == "performance"


@pytest.mark.parametrize(
    "question",
    [
        "What is the exit load?",
        "What is the expense ratio of HDFC Large Cap Fund Direct Growth?",
        "What is the minimum SIP?",
        "What is the lock-in for HDFC ELSS Tax Saver Fund?",
        "What is the riskometer level?",
        "What is the benchmark of HDFC Large Cap Fund?",
        "What is the NAV of HDFC Mid Cap Fund?",
        "Who is the fund manager?",
        "What is the AUM of HDFC Large Cap Fund?",
        "How do I download a capital-gains statement?",
    ],
)
def test_fact_keywords(question: str) -> None:
    decision = route(question)
    assert decision.route == "fact"
    assert decision.reason.startswith("keyword:")


def test_mixed_intent_resolves_to_advice() -> None:
    decision = route("Should I buy HDFC Mid Cap Fund for better returns?")
    assert decision.route == "advice"


def test_unclear_input_defaults_to_fact() -> None:
    decision = route("Tell me about HDFC Mutual Fund.")
    assert decision.route == "fact"
    assert decision.reason == "default: fact"


def test_keyword_route_returns_none_when_unclear() -> None:
    assert keyword_route("Hello there") is None


class _FakeLLM:
    def __init__(self, reply: str) -> None:
        self.reply = reply

    def generate(self, prompt: str, system: str = "") -> str:
        return self.reply


def test_llm_classifier_used_only_when_unclear() -> None:
    llm = _FakeLLM("advice")
    decision = route("Hello there", llm=llm)
    assert decision.route == "advice"
    assert decision.reason == "llm: classifier"


def test_llm_not_consulted_for_clear_keywords() -> None:
    llm = _FakeLLM("advice")
    decision = route("What is the exit load?", llm=llm)
    assert decision.route == "fact"
