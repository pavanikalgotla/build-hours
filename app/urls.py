"""Citation and label helpers.

Every citation must come from ``seed_urls`` (the five Groww pages) or the
hand-maintained allowlist. Nothing else is ever cited.
"""

from __future__ import annotations

from urllib.parse import urlparse

from config.settings import Settings
from pipeline.load import PAGE_NAMES

# Distinctive phrases per scheme seed page. Used to bind a question to a scheme
# for miss and performance citations.
SCHEME_KEYWORDS: dict[str, tuple[str, ...]] = {
    "https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth": (
        "large cap",
        "large-cap",
        "largecap",
    ),
    "https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth": (
        "flexi cap",
        "flexi-cap",
        "flexicap",
        "equity fund",
        "flexi",
    ),
    "https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth": (
        "elss",
        "tax saver",
        "tax-saver",
        "tax saving",
        "tax savings",
    ),
    "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth": (
        "mid cap",
        "mid-cap",
        "midcap",
    ),
}

AMC_URL = "https://groww.in/mutual-funds/amc/hdfc-mutual-funds"


def is_allowed(url: str, settings: Settings) -> bool:
    return url in settings.allowed_citation_urls


def label_for(url: str, settings: Settings) -> str:
    """Human label for a citation URL."""
    if url in PAGE_NAMES:
        return PAGE_NAMES[url]
    for entry in settings.allowlist_urls:
        if entry.url == url:
            if entry.title:
                return entry.title
            if entry.scheme:
                return entry.scheme
            return urlparse(url).netloc
    return urlparse(url).netloc or url


def amc_seed_url(settings: Settings) -> str:
    if AMC_URL in settings.seed_urls:
        return AMC_URL
    return settings.seed_urls[0]


def scheme_seed_url(settings: Settings, question: str) -> str | None:
    """Best scheme seed page for a question, or ``None`` when no scheme matches."""
    text = question.lower()
    best_url: str | None = None
    best_score = 0
    for url in settings.seed_urls:
        keywords = SCHEME_KEYWORDS.get(url)
        if not keywords:
            continue
        score = sum(1 for keyword in keywords if keyword in text)
        if score > best_score:
            best_url, best_score = url, score
    return best_url


def closest_seed_url(settings: Settings, question: str) -> str:
    """Most relevant in-scope page for a miss: the scheme page, else the AMC page."""
    return scheme_seed_url(settings, question) or amc_seed_url(settings)


def education_url(settings: Settings) -> str:
    """One allowlisted education link, used for advice and PII refusals."""
    entries = settings.education_entries
    if entries:
        return entries[0].url
    return amc_seed_url(settings)


def scheme_factsheet(settings: Settings, scheme: str | None) -> str | None:
    """A factsheet bound to this exact scheme, or ``None`` if none is configured."""
    if not scheme:
        return None
    for entry in settings.factsheet_entries:
        if entry.scheme and entry.scheme.lower() == scheme.lower():
            return entry.url
    return None


def factsheet_url(settings: Settings, scheme: str | None = None) -> str | None:
    """Allowlisted factsheet for a scheme if configured, else any factsheet."""
    bound = scheme_factsheet(settings, scheme)
    if bound is not None:
        return bound
    entries = settings.factsheet_entries
    if entries:
        return entries[0].url
    return None


def performance_url(settings: Settings, question: str) -> str:
    """Factsheet for the named scheme, else that scheme's page, else the AMC page.

    An unrelated factsheet is never used: the citation must be for the scheme in
    the question, otherwise its own scheme page.
    """
    scheme = scheme_seed_url(settings, question)
    scheme_name = PAGE_NAMES.get(scheme) if scheme else None
    bound = scheme_factsheet(settings, scheme_name)
    if bound is not None:
        return bound
    if scheme is not None:
        return scheme
    return amc_seed_url(settings)


__all__ = [
    "AMC_URL",
    "SCHEME_KEYWORDS",
    "amc_seed_url",
    "closest_seed_url",
    "education_url",
    "factsheet_url",
    "performance",
    "scheme_factsheet",
    "is_allowed",
    "label_for",
    "performance_url",
    "scheme_seed_url",
]
