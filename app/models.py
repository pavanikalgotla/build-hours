"""Query-time models: citations, retrieval refs, traces, and the response envelope.

The ingestion models live in ``pipeline``; these describe the answer side.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator

Route = Literal["fact", "advice", "performance", "pii"]

DATE_LINE_TEMPLATE = "Last updated from sources: {date}"


class Citation(BaseModel):
    """The single visible link attached to every answer."""

    model_config = ConfigDict(extra="forbid")

    label: str
    url: str

    @field_validator("url")
    @classmethod
    def _https_only(cls, value: str) -> str:
        if not value.startswith("https://"):
            raise ValueError(f"citation URL must be https: {value}")
        return value


class RetrievedRef(BaseModel):
    """Compact record of one retrieved chunk, written into the trace."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    score: float
    source_url: str
    scheme_name: str = ""
    section: str = ""


class ResponseEnvelope(BaseModel):
    """The answer contract, as returned by the API and rendered by the UI."""

    model_config = ConfigDict(extra="forbid")

    answer: str
    citation: Citation
    last_updated: str
    route: Route

    @property
    def date_line(self) -> str:
        return DATE_LINE_TEMPLATE.format(date=self.last_updated)

    @property
    def rendered(self) -> str:
        """Answer body plus the mandatory date line."""
        return f"{self.answer.strip()}\n\n{self.date_line}"


class Trace(BaseModel):
    """One JSON trace per question, written for every route."""

    model_config = ConfigDict(extra="forbid")

    trace_id: str
    question: str
    route: Route
    route_reason: str = ""
    retrieved: list[RetrievedRef] = []
    prompt: str = ""
    raw_completion: str = ""
    final_answer: str = ""
    citation: str = ""
    last_updated: str
    redacted: bool = False


__all__ = [
    "DATE_LINE_TEMPLATE",
    "Citation",
    "ResponseEnvelope",
    "RetrievedRef",
    "Route",
    "Trace",
]
