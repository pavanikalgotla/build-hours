"""Offline tests for citation and label selection (implementation.md section 7.4)."""

from __future__ import annotations

from pathlib import Path

from config.settings import AllowlistEntry, Paths, Settings
from app import urls

AMC = "https://groww.in/mutual-funds/amc/hdfc-mutual-funds"
LARGE_CAP = "https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth"
FLEXI = "https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth"
ELSS = "https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth"
MID_CAP = "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth"
SEBI = "https://www.sebi.gov.in/"
AMFI = "https://www.amfiindia.com/"
FACTSHEET = "https://www.hdfcfund.com/"


def _settings(tmp_path: Path | None = None) -> Settings:
    base = Path(tmp_path or ".")
    return Settings(
        seed_urls=[AMC, LARGE_CAP, FLEXI, ELSS, MID_CAP],
        allowlist_urls=[
            AllowlistEntry(url=SEBI, type="education", title="SEBI investor education"),
            AllowlistEntry(url=AMFI, type="education", title="AMFI investor education"),
            AllowlistEntry(
                url=FACTSHEET,
                type="factsheet",
                scheme="HDFC Large Cap Fund Direct Growth",
                title="HDFC Large Cap Fund factsheet",
            ),
        ],
        paths=Paths(raw=base, chunks=base, embeddings=base, traces=base),
        chroma_persist_dir=base,
        debug_allow_partial_ingest=True,
    )


def test_scheme_page_selection(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    assert urls.scheme_seed_url(settings, "exit load of HDFC Large Cap Fund") == LARGE_CAP
    assert urls.scheme_seed_url(settings, "ELSS lock-in period") == ELSS
    assert urls.scheme_seed_url(settings, "HDFC Mid Cap Fund NAV") == MID_CAP
    assert urls.scheme_seed_url(settings, "HDFC Flexi Cap Direct Plan Growth") == FLEXI
    assert urls.scheme_seed_url(settings, "HDFC Equity Fund") == FLEXI


def test_unknown_question_falls_back_to_the_amc_page(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    assert urls.scheme_seed_url(settings, "How do I download a statement?") is None
    assert urls.closest_seed_url(settings, "How do I download a statement?") == AMC


def test_education_url_is_the_first_education_entry(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    assert urls.education_url(settings) == SEBI


def test_factsheet_selection(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    assert (
        urls.factsheet_url(settings, "HDFC Large Cap Fund Direct Growth") == FACTSHEET
    )
    # No scheme-specific factsheet: any factsheet is better than nothing.
    assert urls.factsheet_url(settings, "HDFC Mid Cap Fund Direct Growth") == FACTSHEET


def test_performance_url_prefers_the_factsheet(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    assert urls.performance_url(settings, "3-year returns of HDFC Large Cap Fund") == (
        FACTSHEET
    )


def test_performance_url_falls_back_to_the_scheme_page(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    assert urls.performance_url(settings, "returns of HDFC Mid Cap Fund") == MID_CAP


def test_labels(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    assert urls.label_for(LARGE_CAP, settings) == "HDFC Large Cap Fund Direct Growth"
    assert urls.label_for(AMC, settings) == "HDFC Mutual Fund"
    assert urls.label_for(SEBI, settings) == "SEBI investor education"


def test_is_allowed(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    assert urls.is_allowed(LARGE_CAP, settings)
    assert urls.is_allowed(SEBI, settings)
    assert not urls.is_allowed("https://evil.example.com/", settings)
