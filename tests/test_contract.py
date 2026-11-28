"""Offline tests for the answer contract (implementation.md section 7.4)."""

from __future__ import annotations

from pathlib import Path

from config.settings import AllowlistEntry, Paths, Settings
from generation.contract import (
    cap_sentences,
    enforce,
    ensure_date_line,
    has_advice_language,
    has_performance_numbers,
    split_sentences,
    strip_urls,
)
from generation.prompt import NOT_IN_CONTEXT

LARGE_CAP = "https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth"
MID_CAP = "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth"
AMC = "https://groww.in/mutual-funds/amc/hdfc-mutual-funds"
SEBI = "https://www.sebi.gov.in/"


def _settings(tmp_path: Path | None = None) -> Settings:
    base = Path(tmp_path or ".")
    return Settings(
        seed_urls=[AMC, LARGE_CAP, MID_CAP],
        allowlist_urls=[
            AllowlistEntry(url=SEBI, type="education", title="SEBI investor education"),
            AllowlistEntry(
                url="https://www.hdfcfund.com/",
                type="factsheet",
                scheme="HDFC Large Cap Fund Direct Growth",
            ),
        ],
        paths=Paths(raw=base, chunks=base, embeddings=base, traces=base),
        chroma_persist_dir=base,
        debug_allow_partial_ingest=True,
    )


def test_four_sentences_become_three() -> None:
    settings = _settings()
    result = enforce(
        "One. Two. Three. Four.",
        settings=settings,
        supporting_url=LARGE_CAP,
    )
    assert result.answer == "One. Two. Three."
    assert "trimmed_sentences" in result.notes


def test_abbreviations_and_decimals_do_not_split() -> None:
    assert split_sentences("The minimum is Rs. 100. The exit load is 1%.") == [
        "The minimum is Rs. 100.",
        "The exit load is 1%.",
    ]
    assert split_sentences("The expense ratio is 1.00%.") == [
        "The expense ratio is 1.00%."
    ]


def test_invented_url_is_removed_and_citation_falls_back() -> None:
    settings = _settings()
    result = enforce(
        "The exit load is 1%. See https://evil.example.com/x for more.",
        settings=settings,
        supporting_url=LARGE_CAP,
    )
    assert "evil.example.com" not in result.answer
    assert "http" not in result.answer
    assert result.citation_url == LARGE_CAP


def test_markdown_link_is_stripped_but_text_kept() -> None:
    assert strip_urls("See [Groww](https://groww.in/x) for details.") == (
        "See Groww for details."
    )


def test_advice_language_is_rejected() -> None:
    settings = _settings()
    result = enforce("You should buy this fund.", settings=settings)
    assert result.rejected == "advice"
    assert result.ok is False


def test_performance_number_is_rejected() -> None:
    settings = _settings()
    result = enforce("The 3-year return is 12.5%.", settings=settings, route="fact")
    assert result.rejected == "performance"


def test_expense_ratio_is_not_flagged_as_performance() -> None:
    settings = _settings()
    result = enforce(
        "The expense ratio is 1.00%.",
        settings=settings,
        supporting_url=LARGE_CAP,
    )
    assert result.ok is True
    assert result.answer == "The expense ratio is 1.00%."


def test_not_in_context_is_rejected() -> None:
    settings = _settings()
    result = enforce(NOT_IN_CONTEXT, settings=settings, supporting_url=LARGE_CAP)
    assert result.rejected == "not_in_context"
    assert result.answer == ""


def test_unknown_supporting_url_falls_back_to_an_allowed_url() -> None:
    settings = _settings()
    result = enforce(
        "The exit load is 1%.",
        settings=settings,
        supporting_url="https://unknown.example.com/",
        fallback_url=LARGE_CAP,
    )
    assert result.citation_url == LARGE_CAP


def test_citation_always_lands_in_the_allowlist() -> None:
    settings = _settings()
    result = enforce(
        "The exit load is 1%.",
        settings=settings,
        supporting_url="https://unknown.example.com/",
    )
    assert result.citation_url in settings.allowed_citation_urls


def test_date_line_is_present() -> None:
    rendered = ensure_date_line("The exit load is 1%.", "2026-11-14")
    assert rendered.endswith("Last updated from sources: 2026-11-14")


def test_date_line_is_not_duplicated() -> None:
    once = ensure_date_line("The exit load is 1%.", "2026-11-14")
    twice = ensure_date_line(once, "2026-11-14")
    assert twice == once


def test_helpers_flag_the_right_things() -> None:
    assert has_advice_language("I recommend this fund.")
    assert not has_advice_language("The exit load is 1%.")
    assert has_performance_numbers("The 3-year return is 12.5%.")
    assert not has_performance_numbers("The exit load is 1%.")
    assert cap_sentences("A. B. C. D. E.") == "A. B. C."
