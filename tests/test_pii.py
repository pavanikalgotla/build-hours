"""Offline tests for the PII screen (implementation.md section 7.1)."""

from __future__ import annotations

import pytest

from app.pii import REDACTION_MARKER, find_pii, redact, screen

NORMAL_QUESTIONS = [
    "What is the expense ratio of HDFC Large Cap Fund Direct Growth?",
    "What is the exit load?",
    "What is the minimum SIP for HDFC Mid Cap Fund Direct Growth?",
    "What is the lock-in period for HDFC ELSS Tax Saver Fund Direct Plan Growth?",
    "What is the NAV of HDFC Mid Cap Fund?",
    "How do I download a capital-gains statement?",
    "What is the riskometer level?",
]


@pytest.mark.parametrize(
    "text, kind",
    [
        ("My PAN is ABCDE1234F.", "pan"),
        ("My Aadhaar is 2345 6789 0123.", "aadhaar"),
        ("My account number is 1234567890123.", "account"),
        ("My OTP is 123456.", "otp"),
        ("Email me at user@example.com.", "email"),
        ("Call me on 9876543210.", "phone"),
        ("Call me on +91 98765 43210.", "phone"),
    ],
)
def test_detects_identifiers(text: str, kind: str) -> None:
    result = screen(text)
    assert result.matched is True
    assert kind in result.kinds


@pytest.mark.parametrize("question", NORMAL_QUESTIONS)
def test_leaves_normal_fact_questions_alone(question: str) -> None:
    result = screen(question)
    assert result.matched is False
    assert result.redacted == question
    assert find_pii(question) == []


def test_all_identifier_input_becomes_the_marker() -> None:
    assert redact("ABCDE1234F") == REDACTION_MARKER
    assert screen("ABCDE1234F").redacted == REDACTION_MARKER
    assert screen("  ABCDE1234F  ").redacted == REDACTION_MARKER


def test_mixed_input_is_redacted_in_place() -> None:
    redacted = redact("My PAN is ABCDE1234F, what is the exit load?")
    assert "ABCDE1234F" not in redacted
    assert REDACTION_MARKER in redacted
    assert "exit load" in redacted


def test_screen_reports_every_kind() -> None:
    result = screen("PAN ABCDE1234F and email user@example.com")
    assert set(result.kinds) >= {"pan", "email"}
