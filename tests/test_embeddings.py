"""Offline tests for the embedding stage (implementation.md section 5)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from config.settings import Paths, Settings
from pipeline.chunk import Chunk
from pipeline.embed import (
    embed_chunks,
    read_embedding_manifest,
    read_embeddings,
)

URL = "https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth"
DIM = 8


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        seed_urls=[URL],
        paths=Paths(raw=tmp_path, chunks=tmp_path, embeddings=tmp_path, traces=tmp_path),
        chroma_persist_dir=tmp_path,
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


def _fixed_encoder(vectors: list[list[float]]):
    def encode(texts: list[str]) -> list[list[float]]:
        assert len(texts) == len(vectors)
        return vectors

    return encode


def test_embed_chunks_writes_normalised_vectors(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    chunks = [_chunk(0, "Expense ratio: 1.00%"), _chunk(1, "Exit load: 1% within 1 year")]
    vectors = [[3.0, 4.0] + [0.0] * (DIM - 2), [0.0, 1.0] + [0.0] * (DIM - 2)]

    records = embed_chunks(settings, chunks, encoder=_fixed_encoder(vectors))

    assert len(records) == 2
    assert {r.chunk_id for r in records} == {c.chunk_id for c in chunks}
    assert all(r.dim == DIM for r in records)
    for record in records:
        norm = math.sqrt(sum(v * v for v in record.vector))
        assert math.isclose(norm, 1.0, rel_tol=1e-6)
    # [3, 4, 0, ...] normalises to [0.6, 0.8, 0, ...]
    assert records[0].vector[0] == pytest.approx(0.6, abs=1e-6)
    assert records[0].vector[1] == pytest.approx(0.8, abs=1e-6)


def test_embed_chunks_round_trips_and_writes_manifest(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    chunks = [_chunk(0, "a"), _chunk(1, "b")]
    vectors = [[1.0] * DIM, [0.5] * DIM]

    embed_chunks(settings, chunks, encoder=_fixed_encoder(vectors))

    written = read_embeddings(settings)
    assert [r.chunk_id for r in written] == [c.chunk_id for c in chunks]

    manifest = read_embedding_manifest(settings)
    assert manifest is not None
    assert manifest.embedding_model == settings.embedding_model
    assert manifest.dim == DIM
    assert manifest.count == 2
    assert manifest.normalized is True


def test_embed_chunks_rejects_count_mismatch(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    chunks = [_chunk(0, "a"), _chunk(1, "b")]
    with pytest.raises(ValueError, match="returned 1 vectors"):
        embed_chunks(settings, chunks, encoder=lambda texts: [[1.0] * DIM])


def test_embed_chunks_rejects_inconsistent_dims(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    chunks = [_chunk(0, "a"), _chunk(1, "b")]
    vectors = [[1.0] * DIM, [1.0] * (DIM + 1)]
    with pytest.raises(ValueError, match="inconsistent embedding dimensions"):
        embed_chunks(settings, chunks, encoder=_fixed_encoder(vectors))


def test_embed_chunks_rejects_zero_vector(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    chunks = [_chunk(0, "a")]
    with pytest.raises(ValueError, match="zero vector"):
        embed_chunks(settings, chunks, encoder=_fixed_encoder([[0.0] * DIM]))


def test_embed_chunks_rejects_duplicate_chunk_ids(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    chunks = [_chunk(0, "a"), _chunk(0, "b")]
    with pytest.raises(ValueError, match="duplicate chunk_id"):
        embed_chunks(settings, chunks, encoder=_fixed_encoder([[1.0] * DIM] * 2))


def test_read_embeddings_requires_the_file(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    with pytest.raises(FileNotFoundError):
        read_embeddings(settings)


def test_default_encoder_onnx_is_normalised(tmp_path: Path) -> None:
    """The serverless encoder produces the same 384-dim normalised vectors."""
    from pipeline.embed import default_encoder

    settings = _settings(tmp_path)
    settings.embedding_runtime = "onnx"
    vectors = default_encoder(settings)(["expense ratio of HDFC Large Cap Fund"])

    assert len(vectors) == 1
    assert len(vectors[0]) == 384
    assert math.isclose(math.sqrt(sum(v * v for v in vectors[0])), 1.0, abs_tol=1e-5)
