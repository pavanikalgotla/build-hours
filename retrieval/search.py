"""Query-side retrieval: embed the question, search Chroma, score the hits.

Uses the same embedding model and the same Chroma collection that ingestion
wrote. If the collection's stored model or dimension differs from config, it
raises a clear "re-index required" error instead of querying with mismatched
vectors.
"""

from __future__ import annotations

from typing import Callable

from pydantic import BaseModel, ConfigDict

from config.settings import Settings
from pipeline.embed import default_encoder
from pipeline.store import get_collection

Encoder = Callable[[list[str]], list[list[float]]]


class CollectionMismatchError(RuntimeError):
    """The stored collection was built with a different model or dimension."""


class SearchHit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    text: str
    score: float
    source_url: str
    scheme_name: str = ""
    section: str = ""
    chunk_type: str = ""
    fetched_at: str = ""


def _stored_metadata(collection) -> dict:
    metadata = getattr(collection, "metadata", None) or {}
    return metadata


def check_collection(settings: Settings, collection, query_dim: int) -> None:
    """Raise if the collection does not match the configured model/dimension."""
    metadata = _stored_metadata(collection)
    stored_model = metadata.get("embedding_model")
    if stored_model and stored_model != settings.embedding_model:
        raise CollectionMismatchError(
            "vector store was built with a different embedding model "
            f"({stored_model}); re-index required"
        )
    stored_dim = metadata.get("dim")
    if stored_dim is not None and int(stored_dim) != query_dim:
        raise CollectionMismatchError(
            "vector store dimension "
            f"({stored_dim}) does not match the query embedding ({query_dim}); "
            "re-index required"
        )


def search(
    settings: Settings,
    question: str,
    *,
    encoder: Encoder | None = None,
    collection=None,
    where: dict | None = None,
) -> list[SearchHit]:
    """Return the top-k chunks for ``question``, highest score first.

    ``where`` is an optional Chroma metadata filter. The fact path uses it to
    bind a scheme-named question to that scheme's own page, so a Large Cap
    question can never cite the Mid Cap page.
    """
    if collection is None:
        collection = get_collection(settings)
    if encoder is None:
        encoder = default_encoder(settings)

    vectors = encoder([question])
    if len(vectors) != 1:
        raise ValueError(f"encoder returned {len(vectors)} vectors for one question")
    vector = vectors[0]

    # Validate the store even when it is empty, so a model change is caught.
    check_collection(settings, collection, len(vector))

    count = collection.count()
    if count == 0:
        return []

    n_results = min(settings.top_k, count)
    result = collection.query(
        query_embeddings=[vector],
        n_results=n_results,
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    ids = result.get("ids", [[]])[0]
    documents = result.get("documents", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]

    hits: list[SearchHit] = []
    for chunk_id, text, metadata, distance in zip(ids, documents, metadatas, distances):
        metadata = metadata or {}
        hits.append(
            SearchHit(
                chunk_id=chunk_id,
                text=text or "",
                score=1.0 - float(distance),
                source_url=metadata.get("source_url", ""),
                scheme_name=metadata.get("scheme_name", ""),
                section=metadata.get("section", ""),
                chunk_type=metadata.get("chunk_type", ""),
                fetched_at=metadata.get("fetched_at", ""),
            )
        )
    hits.sort(key=lambda hit: hit.score, reverse=True)
    return hits


def above_floor(hits: list[SearchHit], floor: float) -> list[SearchHit]:
    return [hit for hit in hits if hit.score >= floor]


__all__ = [
    "CollectionMismatchError",
    "SearchHit",
    "above_floor",
    "check_collection",
    "search",
]
