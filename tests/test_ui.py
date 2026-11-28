"""Offline tests for the single-page UI and the ask endpoint (section 7.7)."""

from __future__ import annotations

from fastapi.testclient import TestClient

import app.ui as ui
from app.models import Citation, ResponseEnvelope

SEED = "https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth"


class _StubAssistant:
    def answer(self, question: str) -> ResponseEnvelope:
        return ResponseEnvelope(
            answer="The expense ratio is 1.00%.",
            citation=Citation(label="HDFC Large Cap Fund Direct Growth", url=SEED),
            last_updated="2026-11-14",
            route="fact",
        )


def _client() -> TestClient:
    return TestClient(ui.app)


def test_index_has_the_required_elements() -> None:
    html = _client().get("/").text

    assert "HDFC Mutual Fund Facts Assistant" in html
    assert "HDFC Mutual Fund pages on Groww" in html
    assert "Facts-only. No investment advice." in html
    assert html.count('class="example"') == 3
    assert "What is the expense ratio of HDFC Large Cap Fund Direct Growth?" in html
    assert "minimum SIP for HDFC Mid Cap Fund Direct Growth" in html
    assert "benchmark of HDFC Large Cap Fund Direct Growth" in html
    assert 'id="question"' in html
    assert 'id="submit"' in html


def test_examples_never_auto_submit() -> None:
    script = _client().get("/static/app.js").text
    # The example handler only fills the input.
    assert "input.value = button.textContent.trim();" in script
    assert "form.requestSubmit" not in script
    assert "form.submit(" not in script


def test_ask_rejects_an_empty_question() -> None:
    response = _client().post("/api/ask", json={"question": "   "})
    assert response.status_code == 422


def test_ask_returns_the_envelope(monkeypatch) -> None:
    monkeypatch.setattr(ui, "_assistant", _StubAssistant())
    response = _client().post("/api/ask", json={"question": "What is the exit load?"})

    assert response.status_code == 200
    body = response.json()
    assert body["route"] == "fact"
    assert body["citation"]["url"] == SEED
    assert body["last_updated"] == "2026-11-14"
    assert body["answer"] == "The expense ratio is 1.00%."


def test_health() -> None:
    assert _client().get("/health").json() == {"status": "ok"}
