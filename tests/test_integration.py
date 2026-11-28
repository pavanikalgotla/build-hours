"""End-to-end tests for the query path (implementation.md sections 7.5-7.7).

The default tests are offline: a temp Chroma collection, a fake encoder, and a
fake LLM. The live test at the bottom is marked ``integration`` and only runs
after a full ingest.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from config.settings import AllowlistEntry, Paths, Settings
from generation.client import ConfigurationError, LLMError, build_client
from generation.contract import split_sentences
from generation.prompt import NOT_IN_CONTEXT
from pipeline.chunk import Chunk
from pipeline.embed import EmbeddingRecord
from pipeline.load import Manifest, PageEntry
from pipeline.store import get_collection, store_chunks
from app.service import MISS_COPY, SAFE_ERROR_COPY, Assistant

AMC = "https://groww.in/mutual-funds/amc/hdfc-mutual-funds"
LARGE_CAP = "https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth"
MID_CAP = "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth"
SEBI = "https://www.sebi.gov.in/"
RUN_DATE = "2026-11-14"
DIM = 8
E0 = [1.0] + [0.0] * (DIM - 1)


class FakeLLM:
    def __init__(self, responses: list) -> None:
        self.responses = list(responses)
        self.calls: list[str] = []

    def generate(self, prompt: str, system: str = "") -> str:
        self.calls.append(system)
        if not self.responses:
            return NOT_IN_CONTEXT
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        seed_urls=[AMC, LARGE_CAP, MID_CAP],
        allowlist_urls=[
            AllowlistEntry(url=SEBI, type="education", title="SEBI investor education"),
        ],
        paths=Paths(
            raw=tmp_path / "raw",
            chunks=tmp_path / "chunks",
            embeddings=tmp_path / "embeddings",
            traces=tmp_path / "traces",
        ),
        chroma_persist_dir=tmp_path / "chroma",
        debug_allow_partial_ingest=True,
    )


def _write_manifest(settings: Settings) -> None:
    settings.paths.raw.mkdir(parents=True, exist_ok=True)
    manifest = Manifest(
        run_id="testrun0001",
        fetched_at=f"{RUN_DATE}T00:00:00+00:00",
        run_date=RUN_DATE,
        pages=[PageEntry(url=LARGE_CAP, name="x", file="x.json", status="ok")],
        ok_count=1,
        failed_count=0,
    )
    (settings.paths.raw / "manifest.json").write_text(
        manifest.model_dump_json(), encoding="utf-8"
    )


def _populate(settings: Settings) -> None:
    chunks = [
        Chunk(
            chunk_id="0" * 16,
            text="HDFC Large Cap Fund Direct Growth\nExpense ratio: 1.00%",
            source_url=LARGE_CAP,
            scheme_name="HDFC Large Cap Fund Direct Growth",
            amc="HDFC Mutual Fund",
            section="Scheme facts",
            chunk_index=0,
            chunk_type="fact",
            fetched_at=RUN_DATE,
        ),
        Chunk(
            chunk_id="1" * 16,
            text="HDFC Large Cap Fund Direct Growth\nExit load: 1% within 1 year",
            source_url=LARGE_CAP,
            scheme_name="HDFC Large Cap Fund Direct Growth",
            amc="HDFC Mutual Fund",
            section="Exit load",
            chunk_index=1,
            chunk_type="fact",
            fetched_at=RUN_DATE,
        ),
        # A sibling scheme carries the identical exit-load line, so only the
        # scheme filter can keep a Large Cap question off the Mid Cap page.
        Chunk(
            chunk_id="2" * 16,
            text="HDFC Mid Cap Fund Direct Growth\nExit load: 1% within 1 year",
            source_url=MID_CAP,
            scheme_name="HDFC Mid Cap Fund Direct Growth",
            amc="HDFC Mutual Fund",
            section="Exit load",
            chunk_index=1,
            chunk_type="fact",
            fetched_at=RUN_DATE,
        ),
    ]
    embeddings = [
        EmbeddingRecord(chunk_id=chunk.chunk_id, dim=DIM, vector=E0) for chunk in chunks
    ]
    store_chunks(settings, chunks, embeddings)


def _assistant(tmp_path: Path, responses: list) -> Assistant:
    settings = _settings(tmp_path)
    _write_manifest(settings)
    _populate(settings)
    return Assistant(
        settings,
        llm=FakeLLM(responses),
        encoder=lambda texts: [E0 for _ in texts],
        collection=get_collection(settings),
    )


def _trace_files(settings: Settings) -> list[Path]:
    return sorted(settings.paths.traces.glob("*.json"))


def test_fact_answer_shape(tmp_path: Path) -> None:
    assistant = _assistant(tmp_path, ["The expense ratio is 1.00%."])

    envelope = assistant.answer(
        "What is the expense ratio of HDFC Large Cap Fund Direct Growth?"
    )

    assert envelope.route == "fact"
    assert len(split_sentences(envelope.answer)) <= 3
    assert envelope.citation.url == LARGE_CAP
    assert envelope.citation.url in assistant.settings.allowed_citation_urls
    assert envelope.last_updated == RUN_DATE
    assert envelope.rendered.endswith(f"Last updated from sources: {RUN_DATE}")

    traces = _trace_files(assistant.settings)
    assert len(traces) == 1
    trace = json.loads(traces[0].read_text())
    assert trace["route"] == "fact"
    assert trace["retrieved"]
    assert trace["citation"] == LARGE_CAP


def test_scheme_named_question_cites_that_scheme_even_with_a_sibling_match(
    tmp_path: Path,
) -> None:
    assistant = _assistant(tmp_path, ["The exit load is 1% within 1 year."])

    envelope = assistant.answer(
        "What is the exit load for HDFC Large Cap Fund Direct Growth?"
    )

    # A Mid Cap chunk carries the identical exit-load line, but the answer must
    # come from, and cite, the Large Cap page.
    assert envelope.route == "fact"
    assert envelope.citation.url == LARGE_CAP
    trace = json.loads(_trace_files(assistant.settings)[0].read_text())
    assert all(ref["source_url"] == LARGE_CAP for ref in trace["retrieved"])


def test_advice_refusal_shape(tmp_path: Path) -> None:
    assistant = _assistant(tmp_path, [])

    envelope = assistant.answer("Should I buy HDFC Mid Cap Fund?")

    assert envelope.route == "advice"
    assert envelope.citation.url == SEBI
    assert envelope.citation.url in assistant.settings.allowed_citation_urls
    assert envelope.rendered.endswith(f"Last updated from sources: {RUN_DATE}")
    trace = json.loads(_trace_files(assistant.settings)[0].read_text())
    assert trace["route"] == "advice"
    assert trace["retrieved"] == []


def test_performance_refusal_has_no_numbers(tmp_path: Path) -> None:
    assistant = _assistant(tmp_path, [])

    envelope = assistant.answer("Compare 3-year returns of HDFC Large Cap and Mid Cap")

    assert envelope.route == "performance"
    assert "%" not in envelope.answer
    assert envelope.citation.url in {LARGE_CAP, MID_CAP, SEBI}
    trace = json.loads(_trace_files(assistant.settings)[0].read_text())
    assert trace["retrieved"] == []


def test_pii_is_refused_without_echo_or_trace_leak(tmp_path: Path) -> None:
    assistant = _assistant(tmp_path, [])

    envelope = assistant.answer("My PAN is ABCDE1234F, what is the exit load?")

    assert envelope.route == "pii"
    assert "ABCDE1234F" not in envelope.answer
    assert envelope.citation.url in assistant.settings.allowed_citation_urls

    trace = json.loads(_trace_files(assistant.settings)[0].read_text())
    assert "ABCDE1234F" not in trace["question"]
    assert trace["redacted"] is True
    assert trace["retrieved"] == []


def test_miss_when_model_says_not_in_context(tmp_path: Path) -> None:
    assistant = _assistant(tmp_path, [NOT_IN_CONTEXT])

    envelope = assistant.answer("What is the expense ratio of HDFC Large Cap Fund?")

    assert envelope.route == "fact"
    assert envelope.answer == MISS_COPY
    assert envelope.citation.url in assistant.settings.allowed_citation_urls
    assert envelope.rendered.endswith(f"Last updated from sources: {RUN_DATE}")


def test_true_miss_cites_the_closest_seed_page(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _write_manifest(settings)
    _populate(settings)
    # An orthogonal query vector scores ~0, below the floor, so retrieval misses.
    orthogonal = [0.0, 1.0] + [0.0] * (DIM - 2)
    assistant = Assistant(
        settings,
        llm=FakeLLM([]),
        encoder=lambda texts: [orthogonal for _ in texts],
        collection=get_collection(settings),
    )

    envelope = assistant.answer("What is the weather in Mumbai?")

    assert envelope.route == "fact"
    assert envelope.answer == MISS_COPY
    # No scheme named -> the AMC seed page, not a below-floor near-miss.
    assert envelope.citation.url == AMC


def test_provider_error_returns_safe_answer(tmp_path: Path) -> None:
    assistant = _assistant(tmp_path, [LLMError("boom"), LLMError("boom again")])

    envelope = assistant.answer("What is the expense ratio of HDFC Large Cap Fund?")

    assert envelope.answer == SAFE_ERROR_COPY
    assert envelope.citation.url in assistant.settings.allowed_citation_urls
    assert envelope.rendered.endswith(f"Last updated from sources: {RUN_DATE}")
    trace = json.loads(_trace_files(assistant.settings)[0].read_text())
    assert "provider error" in trace["raw_completion"]


def test_advice_language_regenerates_then_refuses(tmp_path: Path) -> None:
    assistant = _assistant(
        tmp_path,
        ["You should buy this fund.", "You should buy this fund."],
    )

    envelope = assistant.answer("What is the expense ratio of HDFC Large Cap Fund?")

    assert envelope.route == "advice"
    # Both attempts were made.
    assert len(assistant._llm.calls) == 2  # noqa: SLF001 - test introspection


def test_long_answer_is_trimmed(tmp_path: Path) -> None:
    assistant = _assistant(
        tmp_path,
        ["One. Two. Three. Four. Five."],
    )

    envelope = assistant.answer("What is the expense ratio of HDFC Large Cap Fund?")

    assert envelope.answer == "One. Two. Three."


def test_a_trace_is_written_for_every_route(tmp_path: Path) -> None:
    assistant = _assistant(tmp_path, ["The expense ratio is 1.00%."])
    assistant.answer("What is the expense ratio of HDFC Large Cap Fund?")
    assistant.answer("Should I buy HDFC Mid Cap Fund?")
    assistant.answer("Compare 3-year returns of HDFC Large Cap and Mid Cap")
    assistant.answer("My PAN is ABCDE1234F")

    traces = [json.loads(path.read_text()) for path in _trace_files(assistant.settings)]
    routes = sorted(trace["route"] for trace in traces)
    assert routes == ["advice", "fact", "performance", "pii"]


def test_empty_question_is_rejected(tmp_path: Path) -> None:
    assistant = _assistant(tmp_path, [])
    with pytest.raises(ValueError):
        assistant.answer("   ")


def test_missing_provider_config_raises_clearly(tmp_path: Path) -> None:
    settings = _settings(tmp_path).model_copy(
        update={"llm_model": "", "api_keys": {}, "llm_provider": "groq"}
    )
    with pytest.raises(ConfigurationError):
        build_client(settings)


@pytest.mark.integration
def test_live_fact_query_shape() -> None:
    from config.settings import get_settings
    from pipeline.embed import default_encoder

    settings = get_settings()
    if not (settings.paths.raw / "manifest.json").exists():
        pytest.skip("run: python -m scripts.run_ingest")

    assistant = Assistant(
        settings,
        llm=FakeLLM(["The expense ratio is 1.00%."]),
        encoder=default_encoder(settings),
    )
    envelope = assistant.answer(
        "What is the expense ratio of HDFC Large Cap Fund Direct Growth?"
    )
    assert envelope.route == "fact"
    assert len(split_sentences(envelope.answer)) <= 3
    assert envelope.citation.url in settings.allowed_citation_urls
    assert envelope.rendered.endswith(f"Last updated from sources: {envelope.last_updated}")
