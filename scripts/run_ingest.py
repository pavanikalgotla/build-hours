"""Ingestion CLI.

    python -m scripts.run_ingest --stage scrape   # fetch seed pages -> data/raw
    python -m scripts.run_ingest --stage load     # read + validate data/raw
    python -m scripts.run_ingest --stage chunk    # raw -> data/chunks/chunks.jsonl
    python -m scripts.run_ingest --stage embed    # chunks -> data/embeddings
    python -m scripts.run_ingest --stage store    # chunks + embeddings -> Chroma
    python -m scripts.run_ingest                  # full: scrape -> load -> chunk -> embed -> store
"""

from __future__ import annotations

import argparse
import sys

from config.settings import get_settings
from pipeline import chunk as chunk_stage
from pipeline import embed as embed_stage
from pipeline import load as load_stage
from pipeline import store as store_stage

STAGES = ("scrape", "load", "chunk", "embed", "store")
PENDING: tuple[str, ...] = ()


def _scrape() -> None:
    settings = get_settings()
    manifest = load_stage.scrape_documents(settings)
    print(
        f"scrape: run_id={manifest.run_id} run_date={manifest.run_date} "
        f"ok={manifest.ok_count} failed={manifest.failed_count}"
    )
    for page in manifest.pages:
        detail = page.error or page.file
        print(f"  [{page.status}] {page.url} -> {detail}")


def _load() -> None:
    settings = get_settings()
    documents = load_stage.load_documents(settings)
    print(f"load: {len(documents)} documents")
    for doc in documents:
        print(f"  {doc.name}: {len(doc.blocks)} blocks ({doc.fetched_at})")


def _chunk() -> None:
    settings = get_settings()
    documents = load_stage.load_documents(settings)
    chunks = chunk_stage.chunk_documents(settings, documents)
    facts = sum(chunk.chunk_type == "fact" for chunk in chunks)
    print(
        f"chunk: {len(chunks)} chunks ({facts} fact, {len(chunks) - facts} prose) "
        f"-> {settings.paths.chunks / chunk_stage.CHUNKS_FILE}"
    )
    for doc in documents:
        doc_chunks = [c for c in chunks if c.source_url == doc.url]
        print(f"  {doc.name}: {len(doc_chunks)} chunks")


def _embed() -> None:
    settings = get_settings()
    chunks = chunk_stage.read_chunks(settings)
    records = embed_stage.embed_chunks(settings, chunks)
    dim = records[0].dim if records else 0
    print(
        f"embed: {len(records)} vectors dim={dim} model={settings.embedding_model} "
        f"-> {settings.paths.embeddings / embed_stage.EMBEDDINGS_FILE}"
    )


def _store() -> None:
    settings = get_settings()
    chunks = chunk_stage.read_chunks(settings)
    embeddings = embed_stage.read_embeddings(settings)
    collection = store_stage.store_chunks(settings, chunks, embeddings)
    print(
        f"store: {collection.count()} vectors in '{settings.chroma_collection}' "
        f"at {settings.chroma_persist_dir} metadata={collection.metadata}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="run_ingest", description=__doc__)
    parser.add_argument("--stage", choices=STAGES, default=None)
    args = parser.parse_args(argv)

    if args.stage in (None, "scrape"):
        _scrape()
    if args.stage in (None, "load"):
        _load()
    if args.stage in (None, "chunk"):
        _chunk()
    if args.stage in (None, "embed"):
        _embed()
    if args.stage in (None, "store"):
        _store()

    if args.stage in PENDING:
        print(
            f"stage '{args.stage}' is not implemented yet; see implementation.md "
            f"section for the next phase.",
            file=sys.stderr,
        )
        return 2
    if args.stage is None:
        print(f"remaining stages not built yet: {', '.join(PENDING)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
