"""Ingestion stage 4: store chunks + embeddings in Chroma.

Reads ``data/chunks/chunks.jsonl`` and ``data/embeddings/embeddings.jsonl`` and
upserts them into the configured Chroma collection.

A full ingest **recreates** the collection, so re-running never appends
duplicates. The collection records the embedding model and dimension, letting
retrieval detect a model change and ask for a re-index.
"""

from __future__ import annotations

import chromadb
from chromadb.config import Settings as ChromaSettings

from config.settings import Settings
from pipeline.chunk import Chunk, read_chunks
from pipeline.embed import (
    EmbeddingRecord,
    read_embedding_manifest,
    read_embeddings,
)

BATCH_SIZE = 100
# Chroma keeps metadata values to scalars; text is stored as the document.
_METADATA_FIELDS = (
    "chunk_id",
    "source_url",
    "scheme_name",
    "amc",
    "section",
    "chunk_index",
    "chunk_type",
    "fetched_at",
)

_CLIENTS: dict[str, "chromadb.ClientAPI"] = {}


def get_client(settings: Settings) -> "chromadb.ClientAPI":
    """A cached PersistentClient at ``chroma_persist_dir``, telemetry off."""
    path = str(settings.chroma_persist_dir)
    client = _CLIENTS.get(path)
    if client is None:
        settings.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(
            path=path,
            settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
        )
        _CLIENTS[path] = client
    return client


def collection_metadata(settings: Settings, dim: int) -> dict:
    return {
        "hnsw:space": "cosine",
        "embedding_model": settings.embedding_model,
        "dim": dim,
    }


def _metadata_for(chunk: Chunk) -> dict:
    return {field: getattr(chunk, field) for field in _METADATA_FIELDS}


def _check_inputs(
    settings: Settings,
    chunks: list[Chunk],
    embeddings: list[EmbeddingRecord],
) -> int:
    chunk_ids = [chunk.chunk_id for chunk in chunks]
    embedding_ids = [record.chunk_id for record in embeddings]
    if len(set(chunk_ids)) != len(chunk_ids):
        raise ValueError("duplicate chunk_id in chunks.jsonl; re-run the chunk stage")
    if set(chunk_ids) != set(embedding_ids):
        missing = set(chunk_ids) - set(embedding_ids)
        extra = set(embedding_ids) - set(chunk_ids)
        raise ValueError(
            "chunks and embeddings do not match; re-run the embed stage "
            f"(missing={len(missing)}, extra={len(extra)})"
        )

    dims = {record.dim for record in embeddings}
    if len(dims) > 1:
        raise ValueError(f"inconsistent embedding dimensions: {sorted(dims)}")
    dim = dims.pop() if dims else 0

    manifest = read_embedding_manifest(settings)
    if manifest is not None and manifest.embedding_model != settings.embedding_model:
        raise RuntimeError(
            "embeddings were built with a different model "
            f"({manifest.embedding_model}); re-index required"
        )
    return dim


def store_chunks(
    settings: Settings,
    chunks: list[Chunk] | None = None,
    embeddings: list[EmbeddingRecord] | None = None,
) -> "chromadb.Collection":
    """Recreate the collection and load every chunk. Returns the collection."""
    if chunks is None:
        chunks = read_chunks(settings)
    if embeddings is None:
        embeddings = read_embeddings(settings)

    dim = _check_inputs(settings, chunks, embeddings)
    by_id = {record.chunk_id: record for record in embeddings}

    client = get_client(settings)
    # Full re-index: drop any previous copy so we never append duplicates.
    try:
        client.delete_collection(settings.chroma_collection)
    except Exception:  # noqa: BLE001 - collection simply may not exist yet
        pass

    collection = client.create_collection(
        name=settings.chroma_collection,
        metadata=collection_metadata(settings, dim),
    )

    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start : start + BATCH_SIZE]
        collection.add(
            ids=[chunk.chunk_id for chunk in batch],
            documents=[chunk.text for chunk in batch],
            embeddings=[by_id[chunk.chunk_id].vector for chunk in batch],
            metadatas=[_metadata_for(chunk) for chunk in batch],
        )

    return collection


def get_collection(settings: Settings) -> "chromadb.Collection":
    return get_client(settings).get_collection(settings.chroma_collection)


__all__ = [
    "collection_metadata",
    "get_client",
    "get_collection",
    "store_chunks",
]
