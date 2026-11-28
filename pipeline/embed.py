"""Ingestion stage 3: embed chunk text.

Consumes ``data/chunks/chunks.jsonl``; it embeds ``chunk.text`` only. Metadata
travels alongside the vector, never inside it.

Vectors are L2-normalised here (regardless of encoder), so the vector store can
use cosine distance. The model name and dimension are written to
``data/embeddings/manifest.json`` so the store and retrieval stages can detect
a model change and ask for a re-index.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from functools import lru_cache
from typing import Callable

from pydantic import BaseModel, ConfigDict, field_validator

from config.settings import Settings
from pipeline.chunk import Chunk, read_chunks

EMBEDDINGS_FILE = "embeddings.jsonl"
MANIFEST_FILE = "manifest.json"
ROUND_DIGITS = 6

Encoder = Callable[[list[str]], list[list[float]]]


class EmbeddingRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    dim: int
    vector: list[float]

    @field_validator("vector")
    @classmethod
    def _non_empty(cls, value: list[float]) -> list[float]:
        if not value:
            raise ValueError("embedding vector must not be empty")
        return value


class EmbeddingManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    embedding_model: str
    dim: int
    count: int
    normalized: bool = True
    generated_at: str


@lru_cache(maxsize=4)
def _get_model(name: str):  # pragma: no cover - loads a real model
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)


def default_encoder(settings: Settings) -> Encoder:  # pragma: no cover - heavy
    """Return an encoder backed by ``settings.embedding_model``.

    The deployed runtime uses the ONNX export of the same checkpoint, so no
    torch dependency is needed in the function bundle.
    """
    if settings.embedding_runtime == "onnx":
        from pipeline.onnx_encoder import encode

        return encode

    model = _get_model(settings.embedding_model)

    def encode(texts: list[str]) -> list[list[float]]:
        matrix = model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [[float(value) for value in row] for row in matrix]

    return encode


def _l2_normalize(vector: list[float]) -> list[float]:
    norm = sum(value * value for value in vector) ** 0.5
    if norm == 0.0:
        raise ValueError("cannot normalise a zero vector")
    return [value / norm for value in vector]


def embed_chunks(
    settings: Settings,
    chunks: list[Chunk] | None = None,
    encoder: Encoder | None = None,
) -> list[EmbeddingRecord]:
    """Embed every chunk and write ``data/embeddings/embeddings.jsonl``."""
    if chunks is None:
        chunks = read_chunks(settings)
    if encoder is None:
        encoder = default_encoder(settings)

    ids = [chunk.chunk_id for chunk in chunks]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate chunk_id found; re-run the chunk stage")

    vectors = encoder([chunk.text for chunk in chunks])
    if len(vectors) != len(chunks):
        raise ValueError(
            f"encoder returned {len(vectors)} vectors for {len(chunks)} chunks"
        )

    dims = {len(vector) for vector in vectors}
    if len(dims) > 1:
        raise ValueError(f"inconsistent embedding dimensions: {sorted(dims)}")
    dim = dims.pop() if dims else 0

    records: list[EmbeddingRecord] = []
    for chunk_id, vector in zip(ids, vectors):
        normalized = _l2_normalize(vector)
        rounded = [round(value, ROUND_DIGITS) for value in normalized]
        if not all(value == value and abs(value) != float("inf") for value in rounded):
            raise ValueError(f"non-finite embedding for chunk {chunk_id}")
        records.append(EmbeddingRecord(chunk_id=chunk_id, dim=len(rounded), vector=rounded))

    settings.paths.embeddings.mkdir(parents=True, exist_ok=True)
    output = settings.paths.embeddings / EMBEDDINGS_FILE
    output.write_text(
        "\n".join(record.model_dump_json() for record in records) + "\n",
        encoding="utf-8",
    )

    manifest = EmbeddingManifest(
        embedding_model=settings.embedding_model,
        dim=dim,
        count=len(records),
        generated_at=datetime.now(timezone.utc).isoformat(),
    )
    (settings.paths.embeddings / MANIFEST_FILE).write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )
    return records


def read_embeddings(settings: Settings) -> list[EmbeddingRecord]:
    path = settings.paths.embeddings / EMBEDDINGS_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run: python -m scripts.run_ingest --stage embed"
        )
    return [
        EmbeddingRecord.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def read_embedding_manifest(settings: Settings) -> EmbeddingManifest | None:
    path = settings.paths.embeddings / MANIFEST_FILE
    if not path.exists():
        return None
    return EmbeddingManifest.model_validate_json(path.read_text(encoding="utf-8"))


__all__ = [
    "EmbeddingManifest",
    "EmbeddingRecord",
    "default_encoder",
    "embed_chunks",
    "read_embedding_manifest",
    "read_embeddings",
]
