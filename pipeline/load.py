"""Ingestion stage 1: scrape the five seed pages and load them back.

Two halves, on purpose:

``scrape_documents``  network I/O -> ``data/raw/<slug>.json`` + ``manifest.json``
``load_documents``    reads and validates those files, no network

Links found on a page are never followed. Only URLs in ``settings.seed_urls``
are fetched, and each raw document carries exactly one source URL.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Iterable, Literal
from uuid import uuid4

import httpx
from bs4 import BeautifulSoup, Tag
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from config.settings import Settings

# --- constants -------------------------------------------------------------

MANIFEST_NAME = "manifest.json"

# Below this many characters of structured text we assume the page is a
# JavaScript shell and fall back to trafilatura.
MIN_STRUCTURED_CHARS = 400

# Canonical page names from PRD.md. Used first so names are deterministic and
# do not depend on how the live page renders its <h1>.
PAGE_NAMES = {
    "https://groww.in/mutual-funds/amc/hdfc-mutual-funds": "HDFC Mutual Fund",
    "https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth": (
        "HDFC Large Cap Fund Direct Growth"
    ),
    "https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth": (
        "HDFC Flexi Cap Direct Plan Growth"
    ),
    "https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth": (
        "HDFC ELSS Tax Saver Fund Direct Plan Growth"
    ),
    "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth": (
        "HDFC Mid Cap Fund Direct Growth"
    ),
}

# Chrome the page never contributes facts with; removed before extraction.
STRIP_TAGS = (
    "script",
    "style",
    "noscript",
    "template",
    "nav",
    "header",
    "footer",
    "aside",
    "form",
    "iframe",
    "svg",
    "button",
)

HEADING_TAGS = ("h1", "h2", "h3", "h4", "h5", "h6")
PROSE_TAGS = ("p", "blockquote", "figcaption")

KNOWN_FACT_LABELS = {
    "expense ratio",
    "exit load",
    "minimum sip",
    "min sip",
    "min for sip",
    "minimum sip amount",
    "minimum investment",
    "min investment",
    "minimum withdrawal",
    "lock-in period",
    "lock in period",
    "lock-in",
    "riskometer",
    "benchmark",
    "nav",
    "aum",
    "fund size",
    "category",
    "fund manager",
    "launch date",
    "scheme type",
}

FACT_LABEL_HINTS = (
    "expense",
    "exit load",
    "lock",
    "riskometer",
    "benchmark",
    "aum",
)

FACT_LINE_RE = re.compile(
    r"^(?P<label>[A-Za-z][A-Za-z0-9 /().%&'\-]{1,45}?)\s*[:\u2013\u2014\-]\s*(?P<value>\S.{0,80})$"
)

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# --- models ----------------------------------------------------------------


class Block(BaseModel):
    """One structured piece of a raw page."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["heading", "text", "list_item", "table_row", "fact"]
    text: str = ""
    level: int | None = None
    label: str | None = None
    value: str | None = None
    cells: list[str] | None = None

    @model_validator(mode="after")
    def _check_shape(self) -> "Block":
        if self.kind == "heading":
            if self.level is None or not 1 <= self.level <= 6:
                raise ValueError("heading blocks need a level between 1 and 6")
            if not self.text:
                raise ValueError("heading blocks need text")
        elif self.kind == "fact":
            if not self.label or not self.value:
                raise ValueError("fact blocks need both label and value")
        elif self.kind == "table_row":
            if not self.cells:
                raise ValueError("table_row blocks need cells")
        elif not self.text:
            raise ValueError(f"{self.kind} blocks need text")
        return self


class RawDoc(BaseModel):
    """One scraped page: exactly one source URL."""

    model_config = ConfigDict(extra="forbid")

    url: str
    name: str
    fetched_at: str
    blocks: list[Block]

    @field_validator("url")
    @classmethod
    def _https_only(cls, value: str) -> str:
        if not value.startswith("https://"):
            raise ValueError(f"raw document URL must be https: {value}")
        return value

    @field_validator("fetched_at")
    @classmethod
    def _date_only(cls, value: str) -> str:
        if not DATE_RE.match(value):
            raise ValueError(f"fetched_at must be YYYY-MM-DD, got {value!r}")
        return value

    @field_validator("blocks")
    @classmethod
    def _non_empty(cls, blocks: list[Block]) -> list[Block]:
        if not blocks:
            raise ValueError("a raw document must contain at least one block")
        return blocks


class PageEntry(BaseModel):
    """Per-URL status inside the manifest."""

    model_config = ConfigDict(extra="forbid")

    url: str
    name: str = ""
    file: str = ""
    status: Literal["ok", "failed"]
    error: str | None = None


class Manifest(BaseModel):
    """Run record for one scrape: the source of the 'last updated' date."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    fetched_at: str
    run_date: str
    pages: list[PageEntry]
    ok_count: int
    failed_count: int

    @field_validator("run_date")
    @classmethod
    def _date_only(cls, value: str) -> str:
        if not DATE_RE.match(value):
            raise ValueError(f"run_date must be YYYY-MM-DD, got {value!r}")
        return value

    @model_validator(mode="after")
    def _counts_match(self) -> "Manifest":
        ok = sum(page.status == "ok" for page in self.pages)
        failed = sum(page.status == "failed" for page in self.pages)
        if ok != self.ok_count or failed != self.failed_count:
            raise ValueError(
                "manifest counts do not match pages "
                f"(ok={ok} vs {self.ok_count}, failed={failed} vs {self.failed_count})"
            )
        return self


# --- helpers ---------------------------------------------------------------


def slug_from_url(url: str) -> str:
    """Stable file name for a seed URL: /mutual-funds/amc/x -> amc-x."""
    path = httpx.URL(url).path.strip("/")
    parts = [p for p in path.split("/") if p]
    if parts and parts[0] == "mutual-funds":
        parts = parts[1:]
    slug = "-".join(parts) or "page"
    return re.sub(r"[^a-z0-9\-]+", "-", slug.lower()).strip("-")


def page_name(url: str, title: str | None = None) -> str:
    """Prefer the canonical PRD name, then the page title, then the slug."""
    if url in PAGE_NAMES:
        return PAGE_NAMES[url]
    if title:
        cleaned = clean_text(title)
        # Groww titles look like "HDFC Large Cap Fund ... - Groww".
        cleaned = re.sub(r"\s*[|\u2013\u2014-]\s*Groww\s*$", "", cleaned)
        if cleaned:
            return cleaned
    return slug_from_url(url)


def clean_text(value: str | None) -> str:
    return re.sub(r"\s+", " ", value or "").strip()


def _block_text(block: Block) -> str:
    """Text of a block for length checks, including fact label/value pairs."""
    if block.kind == "fact":
        return f"{block.label}: {block.value}"
    if block.kind == "table_row":
        return " | ".join(block.cells or [])
    return block.text


def _normalize_label(label: str) -> str:
    return re.sub(r"\s+", " ", label.lower().replace(".", " ")).strip()


def _is_fact_label(label: str) -> bool:
    normalized = _normalize_label(label)
    if not normalized or len(normalized) > 45:
        return False
    if normalized in KNOWN_FACT_LABELS:
        return True
    return any(re.search(rf"\b{hint}\b", normalized) for hint in FACT_LABEL_HINTS)


def _select_main(soup: BeautifulSoup) -> Tag:
    for finder in (
        lambda: soup.find("main"),
        lambda: soup.find("article"),
        lambda: soup.find(attrs={"role": "main"}),
    ):
        found = finder()
        if isinstance(found, Tag):
            return found
    return soup.body if isinstance(soup.body, Tag) else soup


def _trafilatura_blocks(html: str) -> list[Block]:
    """Fallback for JavaScript-shell pages. Optional dependency."""
    try:
        import trafilatura
    except ImportError:  # pragma: no cover - dependency is in requirements.txt
        return []
    try:
        extracted = trafilatura.extract(html, include_comments=False, include_tables=True)
    except Exception:  # pragma: no cover - defensive
        return []
    if not extracted:
        return []
    return [Block(kind="text", text=clean_text(line)) for line in extracted.splitlines() if clean_text(line)]


def extract_blocks(html: str) -> tuple[list[Block], str | None]:
    """Return structured blocks and the page title from raw HTML.

    Never follows links: link anchors are reduced to their text.
    """
    soup = BeautifulSoup(html, "lxml")

    title = None
    if soup.title and soup.title.string:
        title = clean_text(soup.title.string)

    for tag in soup.find_all(STRIP_TAGS):
        tag.decompose()

    main = _select_main(soup)
    emitted: set[int] = set()
    # Document position per tag, so blocks from the different passes can be
    # re-sorted into reading order (headings before the facts they introduce).
    position = {
        id(node): index
        for index, node in enumerate(main.descendants)
        if isinstance(node, Tag)
    }
    pending: list[tuple[int, Block]] = []

    def is_covered(node: Tag) -> bool:
        """True if the node itself or an ancestor was already turned into a block."""
        return id(node) in emitted or any(id(parent) in emitted for parent in node.parents)

    def emit(block: Block, node: Tag) -> None:
        pending.append((position.get(id(node), 0), block))
        emitted.add(id(node))

    # Table rows and definition lists first: these are the reliable fact rows.
    for table in main.find_all("table"):
        for row in table.find_all("tr"):
            cells = [clean_text(cell.get_text(" ")) for cell in row.find_all(["td", "th"])]
            cells = [c for c in cells if c]
            if len(cells) >= 2:
                emit(Block(kind="fact", label=cells[0], value=" ".join(cells[1:])), row)
            elif cells:
                emit(Block(kind="table_row", cells=cells), row)

    for dl in main.find_all("dl"):
        terms = dl.find_all("dt")
        defs = dl.find_all("dd")
        for term, definition in zip(terms, defs):
            label, value = clean_text(term.get_text(" ")), clean_text(definition.get_text(" "))
            if label and value:
                emit(Block(kind="fact", label=label, value=value), term)

    # Groww fact rows: a container whose two children are a leaf label and a
    # leaf value, e.g. <div><div>Expense ratio</div><div>0.78%</div></div>.
    for node in main.find_all(["div", "span"]):
        if is_covered(node):
            continue
        kids = [c for c in node.find_all(recursive=False) if isinstance(c, Tag)]
        if len(kids) != 2 or kids[0].find(True) or kids[1].find(True):
            continue
        label = clean_text(kids[0].get_text(" "))
        value = clean_text(kids[1].get_text(" "))
        if label and value and _is_fact_label(label) and len(value) <= 80:
            emit(Block(kind="fact", label=label, value=value), node)

    # Then walk the tree in document order, skipping anything already captured.
    for node in main.descendants:
        if not isinstance(node, Tag) or node.name is None:
            continue
        if is_covered(node):
            continue

        name = node.name.lower()
        text = clean_text(node.get_text(" "))

        if name in HEADING_TAGS:
            if text:
                emit(Block(kind="heading", level=int(name[1]), text=text), node)
        elif name in PROSE_TAGS:
            if text:
                match = FACT_LINE_RE.match(text)
                if match and _is_fact_label(match.group("label")):
                    emit(
                        Block(
                            kind="fact",
                            label=clean_text(match.group("label")),
                            value=clean_text(match.group("value")),
                        ),
                        node,
                    )
                else:
                    emit(Block(kind="text", text=text), node)
        elif name == "li":
            if text:
                emit(Block(kind="list_item", text=text), node)
        elif name in ("div", "span"):
            if node.find(HEADING_TAGS + PROSE_TAGS + ("li", "table", "dl")) is not None:
                continue
            # Leaf containers may still hold "Label: value" fact pairs.
            match = FACT_LINE_RE.match(text)
            if match and _is_fact_label(match.group("label")):
                emit(
                    Block(
                        kind="fact",
                        label=clean_text(match.group("label")),
                        value=clean_text(match.group("value")),
                    ),
                    node,
                )
            elif (
                name == "div"
                and not node.find_all(recursive=False)
                and len(text) >= 3
                and node.find_parent("a") is None
            ):
                # Plain leaf text, e.g. the value under an "Exit load" heading.
                # Text inside an anchor is navigation chrome, not page content.
                emit(Block(kind="text", text=text), node)

    blocks = [block for _, block in sorted(pending, key=lambda item: item[0])]

    total_chars = sum(len(_block_text(b)) for b in blocks)
    if total_chars < MIN_STRUCTURED_CHARS:
        fallback = _trafilatura_blocks(html)
        if sum(len(_block_text(b)) for b in fallback) > total_chars:
            blocks = fallback

    return blocks, title


# --- scrape (network) ------------------------------------------------------


def fetch_html(url: str, settings: Settings, client: httpx.Client | None = None) -> str:
    """Fetch one page. Redirects are allowed; links are never followed."""
    headers = {"User-Agent": settings.user_agent, "Accept-Language": "en-IN,en;q=0.9"}
    if client is not None:
        response = client.get(url, headers=headers)
    else:
        response = httpx.get(
            url,
            headers=headers,
            follow_redirects=True,
            timeout=settings.fetch_timeout_s,
        )
    response.raise_for_status()
    return response.text


def scrape_documents(settings: Settings, client: httpx.Client | None = None) -> Manifest:
    """Fetch every seed URL, write raw docs + manifest, return the manifest."""
    settings.require_five_seeds()
    settings.paths.raw.mkdir(parents=True, exist_ok=True)

    run_id = uuid4().hex[:12]
    now = datetime.now(timezone.utc)
    run_date = now.date().isoformat()

    pages: list[PageEntry] = []
    owns_client = client is None
    if owns_client:
        client = httpx.Client(
            follow_redirects=True,
            timeout=settings.fetch_timeout_s,
            headers={"User-Agent": settings.user_agent},
        )

    try:
        for url in settings.seed_urls:
            file_name = f"{slug_from_url(url)}.json"
            name = PAGE_NAMES.get(url, "")
            try:
                html = fetch_html(url, settings, client=client)
                blocks, title = extract_blocks(html)
                if not blocks:
                    raise ValueError("extraction produced no blocks")
                name = page_name(url, title)
                doc = RawDoc(url=url, name=name, fetched_at=run_date, blocks=blocks)
                (settings.paths.raw / file_name).write_text(
                    doc.model_dump_json(indent=2), encoding="utf-8"
                )
                pages.append(PageEntry(url=url, name=name, file=file_name, status="ok"))
            except Exception as exc:  # noqa: BLE001 - recorded, never swallowed
                pages.append(
                    PageEntry(
                        url=url,
                        name=name,
                        file=file_name,
                        status="failed",
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
    finally:
        if owns_client and client is not None:
            client.close()

    manifest = Manifest(
        run_id=run_id,
        fetched_at=now.isoformat(),
        run_date=run_date,
        pages=pages,
        ok_count=sum(p.status == "ok" for p in pages),
        failed_count=sum(p.status == "failed" for p in pages),
    )
    (settings.paths.raw / MANIFEST_NAME).write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )

    if manifest.ok_count < 5 and not settings.debug_allow_partial_ingest:
        failed = [p.url for p in pages if p.status == "failed"]
        raise RuntimeError(
            f"Only {manifest.ok_count}/5 pages scraped successfully. Failed: {failed}. "
            "Set debug_allow_partial_ingest for a debug run."
        )

    return manifest


# --- load (disk) -----------------------------------------------------------


def load_documents(settings: Settings) -> list[RawDoc]:
    """Read and validate what ``scrape_documents`` wrote. No network calls."""
    manifest_path = settings.paths.raw / MANIFEST_NAME
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Missing {manifest_path}. Run: python -m scripts.run_ingest --stage scrape"
        )

    manifest = Manifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))

    if manifest.ok_count < 5 and not settings.debug_allow_partial_ingest:
        raise RuntimeError(
            f"Manifest has only {manifest.ok_count}/5 successful pages; refusing to load."
        )

    by_url: dict[str, RawDoc] = {}
    for page in manifest.pages:
        if page.status != "ok":
            continue
        doc = RawDoc.model_validate_json(
            (settings.paths.raw / page.file).read_text(encoding="utf-8")
        )
        if doc.url != page.url:
            raise ValueError(f"raw document URL {doc.url} does not match manifest {page.url}")
        if doc.url not in settings.seed_urls:
            raise ValueError(f"raw document URL is not a seed URL: {doc.url}")
        if doc.fetched_at != manifest.run_date:
            raise ValueError(
                f"{doc.url}: fetched_at {doc.fetched_at} != run_date {manifest.run_date}"
            )
        by_url[doc.url] = doc

    return [by_url[url] for url in settings.seed_urls if url in by_url]


def iter_block_text(blocks: Iterable[Block]) -> Iterable[str]:
    """Flatten blocks to text; handy for the chunker and tests."""
    for block in blocks:
        yield _block_text(block)


__all__ = [
    "Block",
    "Manifest",
    "PageEntry",
    "RawDoc",
    "extract_blocks",
    "fetch_html",
    "iter_block_text",
    "load_documents",
    "page_name",
    "scrape_documents",
    "slug_from_url",
]
