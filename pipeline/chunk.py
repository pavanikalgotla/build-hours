"""Ingestion stage 2: turn raw documents into embeddable chunks.

Consumes the ``RawDoc`` list from ``pipeline.load``; it never fetches or
re-parses HTML.

Two chunk shapes:

* ``fact``  - a tight group of ``label: value`` lines for one scheme, no overlap.
* ``prose`` - running text packed to ~``chunk_target_tokens`` with a
  ``chunk_overlap_tokens`` tail carried between adjacent chunks.

Returns, rankings, and peer comparisons are dropped: the assistant must never
serve computed or compared returns.
"""

from __future__ import annotations

import hashlib
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator

from config.settings import Settings
from pipeline.load import RawDoc, load_documents

AMC_NAME = "HDFC Mutual Fund"
SCHEME_DEFAULT_SECTION = "Scheme facts"
AMC_DEFAULT_SECTION = "AMC facts"
NO_HEADING_SECTION = "prose"
CHUNKS_FILE = "chunks.jsonl"

# Sections whose content is performance data or Groww chrome we must not serve.
EXCLUDED_SECTION_RE = re.compile(
    r"(return|rank|peer|compare similar funds|performance|rolling|calculator|nav history|"
    r"other amcs|why invest with groww|explore all mutual funds|download the app|"
    r"switch to direct|see all funds|commission on groww|list of hdfc mutual fund in india)",
    re.IGNORECASE,
)

# Return-bearing copy that hides under a non-returns heading: the AMC page's
# per-scheme "Fund Performance:" blurb and the "1Y Returns / 3Y Returns ..."
# column headers of its summary table. The heading alone does not catch these.
RETURNS_BLOCK_RE = re.compile(
    r"(annuali[sz]ed returns?|fund performance|trailing returns?|absolute returns?|"
    r"rolling returns?|category average|\bcagr\b|\bxirr\b|"
    r"\b\d+\s*y(?:ear|r)?s?\s+returns?\b)",
    re.IGNORECASE,
)

# Short stray strings from Groww's own UI (nav strips, app promos, widget labels).
CHROME_TEXT_RE = re.compile(
    r"^(commission on groww|switch to direct|help|mutual funds|download the app|"
    r"explore all mutual funds|products|groww|rating|\d+y annualised)$",
    re.IGNORECASE,
)

# A returns table can also leak in as plain facts (labels like "3 years").
EXCLUDED_LABEL_RE = re.compile(
    r"^(over the past|\d+\s*(year|years|month|months|day|days)|fund returns|"
    r"category average|rank|1y|3y|5y|10y)\b",
    re.IGNORECASE,
)


# --- token counting --------------------------------------------------------


def _load_encoder():
    try:  # pragma: no cover - depends on network/cache
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except Exception:  # noqa: BLE001 - fall back to a word count
        return None


_ENCODER = _load_encoder()


def count_tokens(text: str) -> int:
    if _ENCODER is not None:
        return len(_ENCODER.encode(text))
    return max(1, len(re.findall(r"\S+", text))) if text.strip() else 0


def _tail(text: str, max_tokens: int) -> str:
    """Return roughly the last ``max_tokens`` tokens of ``text``."""
    if max_tokens <= 0 or not text:
        return ""
    if _ENCODER is not None:
        tokens = _ENCODER.encode(text)
        if len(tokens) <= max_tokens:
            return text
        return _ENCODER.decode(tokens[-max_tokens:])
    words = text.split()
    if len(words) <= max_tokens:
        return text
    return " ".join(words[-max_tokens:])


# --- model -----------------------------------------------------------------


class Chunk(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    text: str
    source_url: str
    scheme_name: str
    amc: str
    section: str
    chunk_index: int
    chunk_type: Literal["fact", "prose"]
    fetched_at: str

    @field_validator("source_url")
    @classmethod
    def _https_only(cls, value: str) -> str:
        if not value.startswith("https://"):
            raise ValueError(f"chunk source_url must be https: {value}")
        return value

    @field_validator("text")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("chunk text must not be empty")
        if "http" in value:
            raise ValueError("a chunk must not contain a second source URL")
        return value


def chunk_id_for(source_url: str, index: int, text: str) -> str:
    payload = f"{source_url}|{index}|{text}".encode("utf-8")
    return hashlib.sha1(payload).hexdigest()[:16]


# --- chunking --------------------------------------------------------------


def _fact_line(label: str | None, value: str | None) -> str:
    return f"{(label or '').strip()}: {(value or '').strip()}"


def _is_chrome_text(text: str) -> bool:
    stripped = text.strip()
    if len(stripped) > 60:
        return False
    if CHROME_TEXT_RE.match(stripped):
        return True
    letters = [c for c in stripped if c.isalpha()]
    return len(letters) >= 3 and all(c.isupper() for c in letters)


def chunk_document(doc: RawDoc, settings: Settings) -> list[Chunk]:
    """Split one raw document into fact and prose chunks, in reading order."""
    default_section = (
        AMC_DEFAULT_SECTION if "/amc/" in doc.url else SCHEME_DEFAULT_SECTION
    )
    target = settings.chunk_target_tokens
    overlap = settings.chunk_overlap_tokens

    chunks: list[Chunk] = []
    heading: str | None = None
    excluded = False

    fact_lines: list[str] = []
    fact_section = default_section
    fact_tokens = 0
    fact_seen: set[str] = set()

    prose_parts: list[str] = []
    prose_section = NO_HEADING_SECTION
    prose_tokens = 0
    prose_has_body = False

    def add(text: str, section: str, chunk_type: Literal["fact", "prose"]) -> None:
        index = len(chunks)
        chunks.append(
            Chunk(
                chunk_id=chunk_id_for(doc.url, index, text),
                text=text,
                source_url=doc.url,
                scheme_name=doc.name,
                amc=AMC_NAME,
                section=section,
                chunk_index=index,
                chunk_type=chunk_type,
                fetched_at=doc.fetched_at,
            )
        )

    def flush_facts() -> None:
        nonlocal fact_lines, fact_tokens, fact_seen
        if fact_lines:
            # The scheme name anchors the embedding to this scheme.
            text = "\n".join([doc.name, *fact_lines])
            add(text, fact_section, "fact")
        fact_lines, fact_tokens, fact_seen = [], 0, set()

    def flush_prose(carry_overlap: bool) -> None:
        nonlocal prose_parts, prose_tokens, prose_has_body
        if prose_parts and prose_has_body:
            text = "\n".join(prose_parts).strip()
            if text:
                add(text, prose_section, "prose")
            tail = _tail(text, overlap) if carry_overlap else ""
            prose_parts = [tail] if tail else []
            prose_tokens = count_tokens(tail) if tail else 0
        else:
            # A heading with no body yet: drop it rather than emit an empty chunk.
            prose_parts, prose_tokens = [], 0
        prose_has_body = False

    for block in doc.blocks:
        if block.kind == "heading":
            flush_facts()
            flush_prose(carry_overlap=False)
            heading = block.text
            excluded = bool(EXCLUDED_SECTION_RE.search(heading))
            if not excluded:
                prose_section = heading
                prose_parts = [heading]
                prose_tokens = count_tokens(heading)
            continue

        if excluded:
            continue

        if block.kind == "fact":
            if EXCLUDED_LABEL_RE.match((block.label or "").strip()):
                continue
            line = _fact_line(block.label, block.value)
            if RETURNS_BLOCK_RE.search(line):
                continue
            if line in fact_seen:
                continue
            section = heading or default_section
            line_tokens = count_tokens(line)
            if fact_lines and (fact_section != section or fact_tokens + line_tokens > target):
                flush_facts()
            if not fact_lines:
                fact_section = section
            fact_lines.append(line)
            fact_seen.add(line)
            fact_tokens += line_tokens
            continue

        # Prose-like block: text, list_item, or table_row.
        flush_facts()
        piece = (
            " | ".join(block.cells or []) if block.kind == "table_row" else block.text
        ).strip()
        if not piece or _is_chrome_text(piece):
            continue
        if RETURNS_BLOCK_RE.search(piece):
            continue
        section = heading or NO_HEADING_SECTION
        piece_tokens = count_tokens(piece)
        if prose_parts and (prose_section != section or prose_tokens + piece_tokens > target):
            flush_prose(carry_overlap=prose_section == section)
        if not prose_parts:
            prose_section = section
        prose_parts.append(piece)
        prose_tokens += piece_tokens
        prose_has_body = True

    flush_facts()
    flush_prose(carry_overlap=False)
    return chunks


def chunk_documents(
    settings: Settings, documents: list[RawDoc] | None = None
) -> list[Chunk]:
    """Chunk every loaded document and write ``data/chunks/chunks.jsonl``."""
    if documents is None:
        documents = load_documents(settings)

    chunks: list[Chunk] = []
    for doc in documents:
        chunks.extend(chunk_document(doc, settings))

    for chunk in chunks:
        if chunk.source_url not in settings.seed_urls:
            raise ValueError(f"chunk source_url is not a seed URL: {chunk.source_url}")

    settings.paths.chunks.mkdir(parents=True, exist_ok=True)
    output = settings.paths.chunks / CHUNKS_FILE
    output.write_text(
        "\n".join(chunk.model_dump_json() for chunk in chunks) + "\n",
        encoding="utf-8",
    )
    return chunks


def read_chunks(settings: Settings) -> list[Chunk]:
    """Read ``chunks.jsonl`` back into models."""
    path = settings.paths.chunks / CHUNKS_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run: python -m scripts.run_ingest --stage chunk"
        )
    return [
        Chunk.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


__all__ = [
    "Chunk",
    "chunk_document",
    "chunk_documents",
    "chunk_id_for",
    "count_tokens",
    "read_chunks",
]
