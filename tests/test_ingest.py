"""Offline tests for the scrape/load stage (implementation.md section 2-3)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from config.settings import Paths, Settings
from pipeline.load import (
    Block,
    Manifest,
    PageEntry,
    RawDoc,
    extract_blocks,
    load_documents,
    page_name,
    scrape_documents,
    slug_from_url,
)

FIXTURE = Path(__file__).parent / "fixtures" / "sample_page.html"
URL = "https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth"


def _blocks_by_kind(blocks: list[Block], kind: str) -> list[Block]:
    return [b for b in blocks if b.kind == kind]


def test_slug_from_url_drops_the_mutual_funds_prefix() -> None:
    assert slug_from_url(URL) == "hdfc-large-cap-fund-direct-growth"
    assert (
        slug_from_url("https://groww.in/mutual-funds/amc/hdfc-mutual-funds")
        == "amc-hdfc-mutual-funds"
    )


def test_page_name_prefers_the_canonical_prd_name() -> None:
    assert page_name(URL, "Something else - Groww") == "HDFC Large Cap Fund Direct Growth"


def test_extract_blocks_strips_chrome_and_keeps_structure() -> None:
    html = FIXTURE.read_text(encoding="utf-8")
    blocks, title = extract_blocks(html)

    assert title == "HDFC Large Cap Fund Direct Growth - Groww"

    text = " ".join(b.text for b in blocks)
    assert "tracking" not in text  # <script>
    assert "display: block" not in text  # <style>
    assert "Groww is a platform" not in text  # <footer>
    assert "recommended funds" not in text  # <aside>

    headings = [b.text for b in _blocks_by_kind(blocks, "heading")]
    assert headings[0] == "HDFC Large Cap Fund Direct Growth"
    assert "Overview" in headings

    facts = {(b.label, b.value) for b in _blocks_by_kind(blocks, "fact")}
    assert ("Expense ratio", "0.78%") in facts  # table row
    assert ("Minimum SIP", "Rs. 100") in facts
    assert ("Benchmark", "NIFTY 100 Total Return Index") in facts  # <dl>
    assert ("Exit load", "1% if redeemed within 1 year") in facts

    # Two-child fact tiles and the benchmark row must pair label with value.
    assert ("Fund size (AUM)", "Rs. 37,466.30 Cr") in facts
    assert ("Min. for SIP", "Rs. 100") in facts
    assert ("Fund benchmark", "NIFTY 100 Total Return Index") in facts

    assert any("open ended equity scheme" in b.text for b in _blocks_by_kind(blocks, "text"))
    assert any(b.text.startswith("Log in to the registrar") for b in _blocks_by_kind(blocks, "list_item"))


def test_blocks_reject_bad_shapes() -> None:
    with pytest.raises(ValueError):
        Block(kind="heading", text="no level")
    with pytest.raises(ValueError):
        Block(kind="fact", label="Expense ratio")
    with pytest.raises(ValueError):
        Block(kind="text", text="")


def test_raw_doc_requires_one_https_url_and_blocks() -> None:
    with pytest.raises(ValueError):
        RawDoc(url="http://groww.in/x", name="x", fetched_at="2026-11-14", blocks=[Block(kind="text", text="a")])
    with pytest.raises(ValueError):
        RawDoc(url=URL, name="x", fetched_at="14-11-2026", blocks=[Block(kind="text", text="a")])
    with pytest.raises(ValueError):
        RawDoc(url=URL, name="x", fetched_at="2026-11-14", blocks=[])


def test_manifest_counts_must_match_pages() -> None:
    pages = [PageEntry(url=URL, status="ok", file="x.json")]
    with pytest.raises(ValueError):
        Manifest(
            run_id="abc",
            fetched_at="2026-11-14T00:00:00+00:00",
            run_date="2026-11-14",
            pages=pages,
            ok_count=0,
            failed_count=0,
        )


def _settings(raw_dir: Path, seed_urls: list[str]) -> Settings:
    return Settings(
        seed_urls=seed_urls,
        paths=Paths(raw=raw_dir, chunks=raw_dir, embeddings=raw_dir, traces=raw_dir),
        chroma_persist_dir=raw_dir,
        debug_allow_partial_ingest=True,
    )


def test_load_documents_reads_only_ok_pages_in_seed_order(tmp_path: Path) -> None:
    seed_urls = [
        "https://groww.in/mutual-funds/amc/hdfc-mutual-funds",
        URL,
        "https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth",
    ]
    settings = _settings(tmp_path, seed_urls)

    pages = []
    for index, url in enumerate(seed_urls):
        slug = slug_from_url(url)
        if index == 1:
            pages.append(PageEntry(url=url, status="failed", file=f"{slug}.json", error="TimeoutError"))
            continue
        doc = RawDoc(
            url=url,
            name=page_name(url),
            fetched_at="2026-11-14",
            blocks=[Block(kind="heading", level=1, text=page_name(url))],
        )
        (tmp_path / f"{slug}.json").write_text(doc.model_dump_json(), encoding="utf-8")
        pages.append(PageEntry(url=url, name=doc.name, file=f"{slug}.json", status="ok"))

    manifest = Manifest(
        run_id="deadbeef0001",
        fetched_at="2026-11-14T10:00:00+00:00",
        run_date="2026-11-14",
        pages=pages,
        ok_count=2,
        failed_count=1,
    )
    (tmp_path / "manifest.json").write_text(manifest.model_dump_json(), encoding="utf-8")

    documents = load_documents(settings)

    assert [d.url for d in documents] == [seed_urls[0], seed_urls[2]]
    assert all(d.url in seed_urls for d in documents)


def test_load_documents_fails_without_a_manifest(tmp_path: Path) -> None:
    settings = _settings(tmp_path, [URL])
    with pytest.raises(FileNotFoundError):
        load_documents(settings)


class _FakeResponse:
    def __init__(self, text: str) -> None:
        self.text = text

    def raise_for_status(self) -> None:
        return None


class _FakeClient:
    """Minimal httpx.Client stand-in that fails for chosen URLs."""

    def __init__(self, failing: set[str]) -> None:
        self.failing = failing

    def get(self, url: str, headers: dict | None = None) -> _FakeResponse:
        if url in self.failing:
            raise RuntimeError("simulated network failure")
        return _FakeResponse(FIXTURE.read_text(encoding="utf-8"))


def _five_seeds() -> list[str]:
    return [
        "https://groww.in/mutual-funds/amc/hdfc-mutual-funds",
        URL,
        "https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth",
        "https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth",
        "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth",
    ]


def test_scrape_records_failures_instead_of_skipping(tmp_path: Path) -> None:
    seed_urls = _five_seeds()
    settings = _settings(tmp_path, seed_urls)
    client = _FakeClient(failing={seed_urls[2]})

    manifest = scrape_documents(settings, client=client)

    assert manifest.ok_count == 4
    assert manifest.failed_count == 1
    failed = [p for p in manifest.pages if p.status == "failed"]
    assert failed[0].url == seed_urls[2]
    assert "simulated network failure" in (failed[0].error or "")
    # Manifest is written even when a page fails.
    assert (tmp_path / "manifest.json").exists()
    # Only successful pages have a raw document.
    assert not (tmp_path / f"{slug_from_url(seed_urls[2])}.json").exists()


def test_scrape_aborts_below_five_pages_without_debug_flag(tmp_path: Path) -> None:
    seed_urls = _five_seeds()
    settings = _settings(tmp_path, seed_urls).model_copy(
        update={"debug_allow_partial_ingest": False}
    )
    client = _FakeClient(failing=set(seed_urls))

    with pytest.raises(RuntimeError):
        scrape_documents(settings, client=client)

    # The manifest is still on disk for inspection.
    assert (tmp_path / "manifest.json").exists()


@pytest.mark.integration
def test_live_manifest_has_five_pages() -> None:
    from config.settings import get_settings

    settings = get_settings()
    manifest_path = settings.paths.raw / "manifest.json"
    if not manifest_path.exists():
        pytest.skip("run: python -m scripts.run_ingest --stage scrape")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["ok_count"] == 5
    assert len(load_documents(settings)) == 5
