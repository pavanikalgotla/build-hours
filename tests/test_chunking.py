"""Offline tests for the chunking stage (implementation.md section 4)."""

from __future__ import annotations

from pathlib import Path

import pytest

from config.settings import Paths, Settings
from pipeline.chunk import Chunk, chunk_document, chunk_documents, read_chunks
from pipeline.load import Block, RawDoc

URL = "https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth"
AMC_URL = "https://groww.in/mutual-funds/amc/hdfc-mutual-funds"


def _settings(chunks_dir: Path, **overrides) -> Settings:
    base = dict(
        seed_urls=[URL, AMC_URL],
        paths=Paths(raw=chunks_dir, chunks=chunks_dir, embeddings=chunks_dir, traces=chunks_dir),
        chroma_persist_dir=chunks_dir,
        debug_allow_partial_ingest=True,
    )
    base.update(overrides)
    return Settings(**base)


def _doc(url: str, name: str, blocks: list[Block]) -> RawDoc:
    return RawDoc(url=url, name=name, fetched_at="2026-11-14", blocks=blocks)


def test_facts_are_grouped_with_label_and_value(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    doc = _doc(
        URL,
        "HDFC Large Cap Fund Direct Growth",
        [
            Block(kind="heading", level=2, text="Scheme facts"),
            Block(kind="fact", label="Expense ratio", value="1.00%"),
            Block(kind="fact", label="Exit load", value="1% within 1 year"),
        ],
    )

    chunks = chunk_document(doc, settings)

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.chunk_type == "fact"
    assert chunk.section == "Scheme facts"
    assert chunk.scheme_name == "HDFC Large Cap Fund Direct Growth"
    assert chunk.amc == "HDFC Mutual Fund"
    assert "HDFC Large Cap Fund Direct Growth" in chunk.text  # scheme anchor
    assert "Expense ratio: 1.00%" in chunk.text
    assert "Exit load: 1% within 1 year" in chunk.text


def test_duplicate_facts_are_dropped(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    doc = _doc(
        URL,
        "HDFC Large Cap Fund Direct Growth",
        [
            Block(kind="fact", label="Min. for SIP", value="Rs. 100"),
            Block(kind="fact", label="Min. for SIP", value="Rs. 100"),
        ],
    )
    chunk = chunk_document(doc, settings)[0]
    assert chunk.text.count("Min. for SIP: Rs. 100") == 1


def test_returns_and_rankings_are_excluded(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    doc = _doc(
        URL,
        "HDFC Large Cap Fund Direct Growth",
        [
            Block(kind="heading", level=2, text="Scheme facts"),
            Block(kind="fact", label="Expense ratio", value="1.00%"),
            Block(kind="heading", level=2, text="Returns and rankings"),
            Block(kind="fact", label="Fund returns", value="+11.0% +13.1%"),
            Block(kind="fact", label="Rank ( Equity Large Cap )", value="50 17 15"),
            Block(kind="text", text="Past performance is not indicative of future returns."),
            Block(kind="heading", level=2, text="Compare similar funds"),
            Block(kind="fact", label="DSP Large Cap Fund", value="+0.18% +13.45%"),
        ],
    )

    chunks = chunk_document(doc, settings)

    text = "\n".join(c.text for c in chunks)
    assert "Expense ratio" in text
    assert "Fund returns" not in text
    assert "Rank" not in text
    assert "Compare similar funds" not in text
    assert "DSP Large Cap Fund" not in text
    assert all("return" not in c.section.lower() for c in chunks)


def test_returns_like_facts_dropped_even_without_returns_heading(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    doc = _doc(
        URL,
        "HDFC Large Cap Fund Direct Growth",
        [
            Block(kind="fact", label="1 year", value="Rs. 60,000 Rs. 62,889 + 4.81 %"),
            Block(kind="fact", label="Expense ratio", value="1.00%"),
        ],
    )
    text = "\n".join(c.text for c in chunk_document(doc, settings))
    assert "1 year" not in text
    assert "Expense ratio" in text


def test_amc_returns_table_and_performance_blurb_are_dropped(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    doc = _doc(
        AMC_URL,
        "HDFC Mutual Fund",
        [
            Block(kind="heading", level=2, text="List of HDFC Mutual Fund in India"),
            Block(
                kind="fact",
                label="Fund Name",
                value=(
                    "Category Risk NAV Expense Ratio 1Y Returns 3Y Returns "
                    "5Y Returns 7Y Returns 10Y Returns Rating Fund Size Exit Load"
                ),
            ),
            Block(
                kind="fact",
                label="HDFC Large Cap Fund",
                value=(
                    "Equity Very High 1,264.56 1.0 0.5% 11.0% 11.0% 13.7% "
                    "13.1% 4 ₹37,466 Exit load of 1% if redeemed within 1 year"
                ),
            ),
            Block(kind="heading", level=3, text="HDFC Large Cap Fund Direct Growth"),
            Block(
                kind="text",
                text=(
                    "Fund Performance: The fund's annualized returns for the past "
                    "3 years & 5 years has been around 11.01% & 10.96%."
                ),
            ),
            Block(
                kind="text",
                text=(
                    "Minimum Investment Amount: Lump sum minimum amount is ₹100 "
                    "and for SIP it is ₹100."
                ),
            ),
            Block(kind="fact", label="AUM", value="₹37,466Cr"),
        ],
    )

    text = "\n".join(c.text for c in chunk_document(doc, settings))

    assert "1Y Returns" not in text
    assert "0.5%" not in text
    assert "annualized returns" not in text
    assert "11.01%" not in text
    # The legitimate facts around the blurb survive.
    assert "AUM: ₹37,466Cr" in text
    assert "Minimum Investment Amount" in text


def test_prose_is_split_with_overlap(tmp_path: Path) -> None:
    settings = _settings(tmp_path, chunk_target_tokens=25, chunk_overlap_tokens=8)
    words = [f"word{i:02d}" for i in range(120)]
    doc = _doc(
        URL,
        "HDFC Large Cap Fund Direct Growth",
        [
            Block(kind="heading", level=2, text="Overview"),
            Block(kind="text", text=" ".join(words[:40])),
            Block(kind="text", text=" ".join(words[40:80])),
            Block(kind="text", text=" ".join(words[80:])),
        ],
    )

    chunks = [c for c in chunk_document(doc, settings) if c.chunk_type == "prose"]

    assert len(chunks) >= 3
    for earlier, later in zip(chunks, chunks[1:]):
        # Each chunk starts with the carried-over tail of the previous chunk.
        carried = later.text.split("\n")[0]
        assert carried
        assert carried in earlier.text


def test_no_headings_marks_prose_section(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    doc = _doc(
        URL,
        "HDFC Large Cap Fund Direct Growth",
        [Block(kind="text", text="A scheme with no headings at all.")],
    )
    chunk = chunk_document(doc, settings)[0]
    assert chunk.section == "prose"


def test_fact_chunks_have_no_overlap(tmp_path: Path) -> None:
    settings = _settings(tmp_path, chunk_target_tokens=10, chunk_overlap_tokens=0)
    doc = _doc(
        URL,
        "HDFC Large Cap Fund Direct Growth",
        [Block(kind="fact", label=f"Fact {i}", value=f"value {i}") for i in range(6)],
    )
    fact_chunks = [c for c in chunk_document(doc, settings) if c.chunk_type == "fact"]
    assert len(fact_chunks) >= 2
    # No shared fact lines between consecutive fact chunks.
    for earlier, later in zip(fact_chunks, fact_chunks[1:]):
        assert not (set(earlier.text.splitlines()) & set(later.text.splitlines()) - {
            "HDFC Large Cap Fund Direct Growth"
        })


def test_chunk_ids_are_deterministic_and_unique(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    doc = _doc(
        URL,
        "HDFC Large Cap Fund Direct Growth",
        [
            Block(kind="heading", level=2, text="Scheme facts"),
            Block(kind="fact", label="Expense ratio", value="1.00%"),
            Block(kind="text", text="Some prose about the scheme."),
        ],
    )
    first = chunk_document(doc, settings)
    second = chunk_document(doc, settings)

    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
    assert len({c.chunk_id for c in first}) == len(first)
    assert all(len(c.chunk_id) == 16 for c in first)


def test_chunk_documents_writes_jsonl(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    docs = [
        _doc(URL, "HDFC Large Cap Fund Direct Growth", [Block(kind="fact", label="Expense ratio", value="1.00%")]),
        _doc(AMC_URL, "HDFC Mutual Fund", [Block(kind="heading", level=2, text="Fund house"), Block(kind="text", text="HDFC Mutual Fund is an AMC.")]),
    ]

    chunks = chunk_documents(settings, docs)

    written = read_chunks(settings)
    assert [c.chunk_id for c in written] == [c.chunk_id for c in chunks]
    assert all(c.source_url in settings.seed_urls for c in written)
    assert all(c.chunk_id for c in written)


def test_chunk_rejects_a_second_url() -> None:
    with pytest.raises(ValueError):
        Chunk(
            chunk_id="x" * 16,
            text="see https://example.com/other",
            source_url=URL,
            scheme_name="s",
            amc="HDFC Mutual Fund",
            section="prose",
            chunk_index=0,
            chunk_type="prose",
            fetched_at="2026-11-14",
        )
