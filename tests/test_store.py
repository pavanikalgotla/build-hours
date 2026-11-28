"""Offline tests for the Chroma store stage (implementation.md section 6)."""

from __future__ import annotations

from pathlib import Path

import pytest

from config.settings import Paths, Settings
from pipeline.chunk import Chunk
from pipeline.embed import EmbeddingManifest, EmbeddingRecord
from pipeline.store import (
    BATCH_SIZE,
    get_client,
    get_collection,
    store_chunks,
)

URL = "https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth"
DIM = 8


def _settings(tmp_path: Path, **overrides) -> Settings:
    base = dict(
        seed_urls=[URL],
        paths=Paths(
            raw=tmp_path,
            chunks=tmp_path,
            embeddings=tmp_path,
            traces=tmp_path,
        ),
        chroma_persist_dir=tmp_path / "chroma",
        debug_allow_partial_ingest=True,
    )
    base.update(overrides)
    return Settings(**base)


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


def _record(index: int, vector: list[float]) -> EmbeddingRecord:
    return EmbeddingRecord(chunk_id=f"{index:016d}", dim=len(vector), vector=vector)


def _vector(seed: float) -> list[float]:
    return [seed] + [0.0] * (DIM - 1)


def test_store_loads_every_chunk(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    chunks = [_chunk(i, f"fact {i}") for i in range(5)]
    embeddings = [_record(i, _vector(float(i + 1))) for i in range(5)]

    collection = store_chunks(settings, chunks, embeddings)

    assert collection.count() == 5
    stored = collection.get(ids=[c.chunk_id for c in chunks])
    assert set(stored["ids"]) == {c.chunk_id for c in chunks}
    assert set(stored["documents"]) == {c.text for c in chunks}


def test_collection_metadata_records_model_dim_and_cosine(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    chunks = [_chunk(0, "fact 0")]
    embeddings = [_record(0, _vector(1.0))]

    collection = store_chunks(settings, chunks, embeddings)

    assert collection.metadata["hnsw:space"] == "cosine"
    assert collection.metadata["embedding_model"] == settings.embedding_model
    assert collection.metadata["dim"] == DIM


def test_chunk_metadata_is_stored_without_text(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    chunks = [_chunk(0, "Expense ratio: 1.00%")]
    embeddings = [_record(0, _vector(1.0))]

    collection = store_chunks(settings, chunks, embeddings)

    meta = collection.get(ids=[chunks[0].chunk_id])["metadatas"][0]
    assert meta["source_url"] == URL
    assert meta["scheme_name"] == "HDFC Large Cap Fund Direct Growth"
    assert meta["amc"] == "HDFC Mutual Fund"
    assert meta["section"] == "Scheme facts"
    assert meta["chunk_type"] == "fact"
    assert meta["fetched_at"] == "2026-11-14"
    assert meta["chunk_index"] == 0
    assert "text" not in meta


def test_rerun_replaces_without_duplicates(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    chunks = [_chunk(i, f"fact {i}") for i in range(4)]
    embeddings = [_record(i, _vector(float(i + 1))) for i in range(4)]

    store_chunks(settings, chunks, embeddings)
    collection = store_chunks(settings, chunks, embeddings)

    assert collection.count() == 4
    assert len(collection.get()["ids"]) == 4


def test_rerun_with_fewer_chunks_shrinks_collection(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    first = [_chunk(i, f"fact {i}") for i in range(5)]
    first_emb = [_record(i, _vector(float(i + 1))) for i in range(5)]
    store_chunks(settings, first, first_emb)

    second = [_chunk(0, "fact 0")]
    second_emb = [_record(0, _vector(1.0))]
    collection = store_chunks(settings, second, second_emb)

    assert collection.count() == 1
    assert collection.get()["ids"] == [second[0].chunk_id]


def test_batching_handles_more_than_one_batch(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    count = BATCH_SIZE + 3
    chunks = [_chunk(i, f"fact {i}") for i in range(count)]
    embeddings = [_record(i, _vector(float(i + 1))) for i in range(count)]

    collection = store_chunks(settings, chunks, embeddings)

    assert collection.count() == count


def test_mismatched_chunks_and_embeddings_raise(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    chunks = [_chunk(0, "a"), _chunk(1, "b")]
    embeddings = [_record(0, _vector(1.0))]

    with pytest.raises(ValueError, match="do not match"):
        store_chunks(settings, chunks, embeddings)


def test_duplicate_chunk_ids_raise(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    chunks = [_chunk(0, "a"), _chunk(0, "b")]
    embeddings = [_record(0, _vector(1.0)), _record(0, _vector(2.0))]

    with pytest.raises(ValueError, match="duplicate chunk_id"):
        store_chunks(settings, chunks, embeddings)


def test_inconsistent_embedding_dims_raise(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    chunks = [_chunk(0, "a"), _chunk(1, "b")]
    embeddings = [_record(0, _vector(1.0)), _record(1, [1.0] * (DIM + 1))]

    with pytest.raises(ValueError, match="inconsistent embedding dimensions"):
        store_chunks(settings, chunks, embeddings)


def test_model_mismatch_raises(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    chunks = [_chunk(0, "a")]
    embeddings = [_record(0, _vector(1.0))]

    manifest = EmbeddingManifest(
        embedding_model="some/other-model",
        dim=DIM,
        count=1,
        generated_at="2026-11-14T00:00:00+00:00",
    )
    (settings.paths.embeddings / "manifest.json").write_text(
        manifest.model_dump_json(), encoding="utf-8"
    )

    with pytest.raises(RuntimeError, match="different model"):
        store_chunks(settings, chunks, embeddings)


def test_get_collection_round_trips(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    chunks = [_chunk(0, "a")]
    embeddings = [_record(0, _vector(1.0))]
    store_chunks(settings, chunks, embeddings)

    collection = get_collection(settings)

    assert collection.name == settings.chroma_collection
    assert collection.count() == 1
    assert get_client(settings) is get_client(settings)
