"""Offline tests for query-side retrieval (implementation.md section 7.3)."""

from __future__ import annotations

from pathlib import Path

import pytest

from config.settings import Paths, Settings
from pipeline.chunk import Chunk
from pipeline.embed import EmbeddingRecord
from pipeline.store import get_client, store_chunks
from retrieval.search import (
    CollectionMismatchError,
    above_floor,
    search,
)

URL = "https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth"
DIM = 8
E0 = [1.0] + [0.0] * (DIM - 1)
E1 = [0.0, 1.0] + [0.0] * (DIM - 2)


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        seed_urls=[URL],
        paths=Paths(
            raw=tmp_path, chunks=tmp_path, embeddings=tmp_path, traces=tmp_path
        ),
        chroma_persist_dir=tmp_path / "chroma",
        debug_allow_partial_ingest=True,
    )


def _chunk(index: int, text: str) -> Chunk:
    return Chunk(
        chunk_id=f"{index:016d}",
        text=text,
        source_url=URL,
        scheme_name="HDFC Large Cap Fund Direct Growth",
        amc="HDFC Mutual Fund",
        section="Scheme facts",
        chunk_index=index,
        chunk_type="fact",
        fetched_at="2026-11-14",
    )


def _encode_as(vector: list[float]):
    return lambda texts: [vector for _ in texts]


def _populate(settings: Settings, vectors: list[list[float]]) -> None:
    chunks = [_chunk(i, f"fact {i}") for i in range(len(vectors))]
    embeddings = [
        EmbeddingRecord(chunk_id=chunk.chunk_id, dim=len(vector), vector=vector)
        for chunk, vector in zip(chunks, vectors)
    ]
    store_chunks(settings, chunks, embeddings)


def test_search_returns_hits_sorted_by_score(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _populate(settings, [E1, E0])

    hits = search(settings, "expense ratio", encoder=_encode_as(E0))

    assert [hit.chunk_id for hit in hits] == ["0000000000000001", "0000000000000000"]
    assert hits[0].score == pytest.approx(1.0, abs=1e-6)
    assert hits[1].score == pytest.approx(0.0, abs=1e-6)
    assert hits[0].source_url == URL
    assert hits[0].scheme_name == "HDFC Large Cap Fund Direct Growth"


def test_top_k_limits_results(tmp_path: Path) -> None:
    settings = _settings(tmp_path).model_copy(update={"top_k": 1})
    _populate(settings, [E0, E1])

    hits = search(settings, "expense ratio", encoder=_encode_as(E0))

    assert len(hits) == 1
    assert hits[0].chunk_id == "0000000000000000"


def test_above_floor_filters(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _populate(settings, [E0, E1])

    hits = search(settings, "expense ratio", encoder=_encode_as(E0))

    relevant = above_floor(hits, 0.5)
    assert [hit.chunk_id for hit in relevant] == ["0000000000000000"]


def test_where_binds_results_to_one_source_url(tmp_path: Path) -> None:
    other = "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth"
    settings = _settings(tmp_path).model_copy(update={"seed_urls": [URL, other]})
    chunks = [
        _chunk(0, "fact 0"),
        Chunk(
            chunk_id="f" * 16,
            text="fact 1",
            source_url=other,
            scheme_name="HDFC Mid Cap Fund Direct Growth",
            amc="HDFC Mutual Fund",
            section="Scheme facts",
            chunk_index=1,
            chunk_type="fact",
            fetched_at="2026-11-14",
        ),
    ]
    embeddings = [
        EmbeddingRecord(chunk_id=chunk.chunk_id, dim=DIM, vector=E0) for chunk in chunks
    ]
    store_chunks(settings, chunks, embeddings)

    # Both chunks score 1.0, so only the filter can separate them.
    unfiltered = search(settings, "expense ratio", encoder=_encode_as(E0))
    assert {hit.source_url for hit in unfiltered} == {URL, other}

    filtered = search(
        settings, "expense ratio", encoder=_encode_as(E0), where={"source_url": URL}
    )
    assert [hit.source_url for hit in filtered] == [URL]


def test_empty_collection_returns_no_hits(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    get_client(settings).create_collection(
        name=settings.chroma_collection,
        metadata={"hnsw:space": "cosine", "embedding_model": settings.embedding_model, "dim": DIM},
    )

    assert search(settings, "expense ratio", encoder=_encode_as(E0)) == []


def test_model_mismatch_raises_reindex(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    client = get_client(settings)
    collection = client.create_collection(
        name=settings.chroma_collection,
        metadata={"hnsw:space": "cosine", "embedding_model": "other/model", "dim": DIM},
    )
    collection.add(ids=["x"], embeddings=[E0], documents=["a"], metadatas=[{"source_url": URL}])

    with pytest.raises(CollectionMismatchError, match="re-index required"):
        search(settings, "expense ratio", encoder=_encode_as(E0), collection=collection)


def test_dimension_mismatch_raises_reindex(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    client = get_client(settings)
    collection = client.create_collection(
        name=settings.chroma_collection,
        metadata={
            "hnsw:space": "cosine",
            "embedding_model": settings.embedding_model,
            "dim": DIM + 4,
        },
    )
    collection.add(ids=["x"], embeddings=[E0], documents=["a"], metadatas=[{"source_url": URL}])

    with pytest.raises(CollectionMismatchError, match="re-index required"):
        search(settings, "expense ratio", encoder=_encode_as(E0), collection=collection)
