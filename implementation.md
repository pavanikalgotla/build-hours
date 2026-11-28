# Implementation Plan: HDFC Mutual Fund Facts Assistant

**Derived from:** `architecture.md`
**Goal:** Build a facts-only RAG assistant over five official HDFC Mutual Fund pages on Groww. Every answer has one citation and ends with the ingestion date.

**Build order:** directory → scrape → load → chunk → embed → vector DB → retrieval/UI → guardrail tests.

**Non-negotiables**

- Only the five seed URLs are loaded; links on those pages are never followed.
- Every chunk has a seed `source_url`; every response has exactly one citation.
- Answers are ≤3 sentences and end with `Last updated from sources: YYYY-MM-DD`.
- No advice, no computed returns, no stored PII.
- Embedding model, Chroma settings, top-k, floor, and LLM provider come from config.

---

## 1. Create directory

```bash
mkdir -p config app/static pipeline retrieval generation scripts tests/fixtures \
  data/{raw,chunks,embeddings,chroma,traces}

touch config/__init__.py app/__init__.py pipeline/__init__.py \
  retrieval/__init__.py generation/__init__.py scripts/__init__.py

python -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
```

Target layout:

```text
.
├── config/
│   ├── config.yaml
│   └── settings.py
├── app/
│   ├── models.py        # Chunk, Trace, ResponseEnvelope
│   ├── pii.py
│   ├── router.py
│   ├── urls.py
│   ├── service.py
│   ├── ui.py
│   └── static/{index.html,styles.css,app.js}
├── pipeline/
│   ├── load.py
│   ├── chunk.py
│   ├── embed.py
│   └── store.py
├── retrieval/search.py
├── generation/{client.py,prompt.py,contract.py}
├── scripts/{run_ingest.py,run_query.py}
├── tests/
└── data/{raw,chunks,embeddings,chroma,traces}
```

`requirements.txt`:

```text
fastapi
uvicorn[standard]
httpx
beautifulsoup4
lxml
trafilatura
pydantic
pyyaml
python-dotenv
chromadb
sentence-transformers
tiktoken
groq
openai
google-genai
anthropic
mistralai
pytest
```

`.env.example` — secrets and the model id only:

```dotenv
GROQ_API_KEY=
# GEMINI_API_KEY=
# OPENAI_API_KEY=
# ANTHROPIC_API_KEY=
# MISTRAL_API_KEY=
LLM_MODEL=qwen/qwen3.8-27b      # verify this id is callable; do not hardcode it in code
```

`config/config.yaml` — non-secret settings:

```yaml
seed_urls:
  - https://groww.in/mutual-funds/amc/hdfc-mutual-funds
  - https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth
  - https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth
  - https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth
  - https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth

# Hand-maintained, never crawled. Add verified links until the source list
# totals 15–25 URLs. Use type: education for advice/PII refusals and
# type: factsheet + scheme for performance refusals.
allowlist_urls:
  - {url: https://www.sebi.gov.in/, type: education, title: SEBI investor education}
  - {url: https://www.amfiindia.com/, type: education, title: AMFI investor education}
  - {url: https://www.hdfcfund.com/, type: factsheet, scheme: HDFC Large Cap Fund Direct Growth}

embedding_model: sentence-transformers/all-MiniLM-L6-v2
vector_store: chroma
chroma_persist_dir: data/chroma
chroma_collection: hdfc_mf_facts
chunk_target_tokens: 400
chunk_overlap_tokens: 60
top_k: 4
similarity_floor: 0.35
llm_provider: groq            # groq | gemini | openai | anthropic | mistral
llm_max_tokens: 300
llm_timeout_s: 30

paths:
  raw: data/raw
  chunks: data/chunks
  embeddings: data/embeddings
  traces: data/traces
```

`config/settings.py` should:

- Load `.env` and `config.yaml`.
- Read `LLM_MODEL` and provider keys from env only.
- Resolve every path against the repository root.
- Expose `allowed_citation_urls` = seed URLs + allowlist.
- Fail fast on a missing key, bad path, or non-https URL.

**Exit check:**

```bash
.venv/bin/python -c "from config.settings import get_settings; print(get_settings().chroma_collection)"
```

---

## 2. Scrape document

Create `pipeline/load.py`.

**Process**

1. Fetch each URL in `seed_urls` with a browser user agent, redirects allowed, 30s timeout.
2. Remove `<script>`, `<style>`, nav, header, footer, aside, forms, iframes.
3. Extract the main container (`main`, `article`, `[role=main]`, else `body`).
4. Keep structured blocks: headings, paragraphs, list items, table rows, and fact label/value pairs.
5. Fall back to `trafilatura` if the structured extraction is tiny.
6. Record `url`, page name, `fetched_at`, and blocks. Never follow links.

**Outputs**

- `data/raw/<slug>.json` — one document per page.
- `data/raw/manifest.json` — run id, timestamp, run date, and per-URL status.

Raw document shape:

```json
{
  "url": "https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth",
  "name": "HDFC Large Cap Fund Direct Growth",
  "fetched_at": "2026-11-14",
  "blocks": [
    {"kind": "heading", "level": 1, "text": "HDFC Large Cap Fund Direct Growth"},
    {"kind": "fact", "label": "Expense ratio", "value": "0.78%"},
    {"kind": "text", "text": "..."}
  ]
}
```

Manifest shape:

```json
{
  "run_id": "b3f1c2a9d4e5",
  "fetched_at": "2026-11-14T15:04:05+00:00",
  "run_date": "2026-11-14",
  "pages": [{"url": "...", "name": "...", "file": "...json", "status": "ok"}],
  "ok_count": 5,
  "failed_count": 0
}
```

**Rules**

- A failed fetch is recorded as `failed`, never silently skipped.
- Abort if fewer than five pages succeed, unless a debug override is set.
- One `run_date` for the whole run; it becomes the "last updated" date.
- If Groww returns an empty JavaScript shell, add an optional Playwright renderer behind the same fetch function.

**Run and check:**

```bash
.venv/bin/python -m scripts.run_ingest --stage scrape
ls data/raw
.venv/bin/python -c "import json;m=json.load(open('data/raw/manifest.json'));print(m['ok_count'],m['run_date']);assert m['ok_count']==5"
```

---

## 3. Load the document

Create the read side of `pipeline/load.py` (`load_documents`). This is the bridge between scraping and chunking: it makes **no network calls** and only reads and validates what the scrape step wrote to disk.

**Process**

1. Read `data/raw/manifest.json`.
2. Abort if the manifest is missing or `ok_count < 5`, unless a debug override is set.
3. For each page with `status: "ok"`, read `data/raw/<slug>.json` into the `RawDoc` model.
4. Validate each document:
   - `url` is in `seed_urls` and matches the manifest entry.
   - `fetched_at` is present and matches the manifest `run_date`.
   - `blocks` is non-empty.
   - The document contains exactly one source URL.
5. Skip failed pages (they were already recorded in the manifest during scraping).
6. Return the documents in seed order for the chunker.

```python
def load_documents(settings: Settings) -> list[RawDoc]:
    manifest = Manifest.model_validate_json(
        (settings.paths.raw / "manifest.json").read_text()
    )
    documents = []
    for page in manifest.pages:
        if page.status != "ok":
            continue
        doc = RawDoc.model_validate_json(
            (settings.paths.raw / page.file).read_text()
        )
        if doc.url not in settings.seed_urls:
            raise ValueError(f"raw document URL is not a seed URL: {doc.url}")
        documents.append(doc)
    return documents
```

**Output:** in-memory `list[RawDoc]`. The durable artifacts remain `data/raw/*.json` and `data/raw/manifest.json`; this step writes no new files.

**Why this is separate**

- Scraping is network I/O and can fail.
- Loading is deterministic, fast, and repeatable.
- Chunking, embedding, and storage can be re-run without re-fetching pages.

**Check:**

```bash
.venv/bin/python - <<'PY'
from config.settings import get_settings
from pipeline.load import load_documents
docs = load_documents(get_settings())
print([(d.name, len(d.blocks)) for d in docs])
assert len(docs) == 5
assert all(d.url in get_settings().seed_urls for d in docs)
PY
```

The chunk stage calls `load_documents` automatically. If you expose it through `run_ingest`, use `--stage load` for this read/validate step and `--stage scrape` for the network step.

---

## 4. Chunking

Create `pipeline/chunk.py`. It consumes the `RawDoc` list from step 3; it does not fetch or re-parse HTML.

**Strategy**

- **Fact rows:** keep each label with its value. Group a tight set of facts for one scheme into one chunk, up to the token target. No overlap. Prefix the chunk with the scheme name so the embedding is anchored to the scheme.
- **Prose:** split on headings, pack to ~400 tokens, with ~60-token overlap between adjacent chunks.
- **No headings:** recursive character split at the same target/overlap; set `section: "prose"`.
- **Exclude performance data:** drop any section or fact whose content is returns, rankings, category averages, peer comparisons, or a return calculator. The assistant must never serve computed or compared returns.
- **Exclude Groww chrome:** drop marketing/nav sections (e.g. "Why invest with Groww", "View Mutual Funds from Other AMCs") and stray all-caps UI strings.
- A chunk never contains two source URLs.
- Drop a chunk that has no source URL; never embed it.

**Chunk metadata**

| Field | Notes |
| --- | --- |
| `chunk_id` | SHA-1 of `source_url + index + text`, truncated |
| `text` | Chunk content |
| `source_url` | Required; must be in `seed_urls` |
| `scheme_name` | Scheme or AMC name |
| `amc` | `HDFC Mutual Fund` |
| `section` | Heading or `prose` |
| `chunk_index` | Order within the document |
| `chunk_type` | `fact` or `prose` |
| `fetched_at` | ISO date from the manifest |

**Output:** `data/chunks/chunks.jsonl` — one chunk per line.

```json
{"chunk_id":"a1b2c3d4e5f60718","text":"Expense ratio: 0.78%","source_url":"https://groww.in/...","scheme_name":"HDFC Large Cap Fund Direct Growth","amc":"HDFC Mutual Fund","section":"Scheme facts","chunk_index":0,"chunk_type":"fact","fetched_at":"2026-11-14"}
```

**Run and check:**

```bash
.venv/bin/python -m scripts.run_ingest --stage chunk
python - <<'PY'
import json, pathlib
rows=[json.loads(l) for l in pathlib.Path("data/chunks/chunks.jsonl").read_text().splitlines()]
assert rows and all(r["source_url"].startswith("https://groww.in/") for r in rows)
assert len({r["chunk_id"] for r in rows})==len(rows)
print(len(rows), "chunks", sum(r["chunk_type"]=="fact" for r in rows), "fact chunks")
PY
```

---

## 5. Embedding

Create `pipeline/embed.py`.

**Process**

- Load `embedding_model` from config (default `sentence-transformers/all-MiniLM-L6-v2`).
- Embed `chunk.text` only; metadata is stored alongside, not embedded.
- Normalize vectors and use cosine distance.
- Validate that the vector count equals the chunk count and every `chunk_id` has one vector.

**Output:** `data/embeddings/embeddings.jsonl`

```json
{"chunk_id":"a1b2c3d4e5f60718","dim":384,"vector":[0.0123, -0.0456, ...]}
```

**Run and check:**

```bash
.venv/bin/python -m scripts.run_ingest --stage embed
python - <<'PY'
import json, pathlib
chunks={json.loads(l)["chunk_id"] for l in pathlib.Path("data/chunks/chunks.jsonl").read_text().splitlines()}
rows=[json.loads(l) for l in pathlib.Path("data/embeddings/embeddings.jsonl").read_text().splitlines()]
assert chunks=={r["chunk_id"] for r in rows}
assert {r["dim"] for r in rows}=={384}
print(len(rows), "vectors")
PY
```

---

## 6. Store data in vector DB

Create `pipeline/store.py`.

**Process**

1. Open Chroma at `chroma_persist_dir` with telemetry disabled.
2. Delete the existing collection and recreate it at the start of a full re-index.
3. Create it with cosine space and metadata:
   ```json
   {"hnsw:space": "cosine", "embedding_model": "...", "dim": 384}
   ```
4. Add ids, documents, embeddings, and metadata in batches.
5. Re-running ingestion replaces the collection; it never appends duplicates.

**Chroma metadata per chunk:** all chunk fields except `text`, with dates as ISO strings.

**Run and check:**

```bash
.venv/bin/python -m scripts.run_ingest --stage store
python - <<'PY'
from config.settings import get_settings
from pipeline.store import get_client
s=get_settings(); c=get_client(s).get_collection(s.chroma_collection)
print(c.count(), c.metadata)
assert c.metadata["embedding_model"]==s.embedding_model
PY
```

The collection count must equal the number of lines in `chunks.jsonl`.

---

## 7. Retrieval logic and UI

Request flow:

```text
question
  -> PII screen
  -> router (fact | advice | performance | pii)
       advice/performance/pii -> refusal + one allowlisted link
       fact -> embed query -> Chroma top-k -> floor check
                 no hits -> miss + closest seed page
                 hits    -> prompt -> LLM -> contract -> trace -> answer
```

### 7.1 PII screen — `app/pii.py`

Runs before routing, retrieval, the LLM, and logging.

Patterns: PAN, Aadhaar, account number, OTP, email, phone.

- On a match, set route `pii`, refuse, and never echo the identifier.
- Store `[redacted: pii]` as the trace question; no raw PII.
- Redact the question before it reaches the router or prompt.

### 7.2 Router — `app/router.py`

Keyword-first, LLM only when unclear. Order:

```text
advice -> performance -> fact -> LLM classifier -> fact by default
```

| Route | Example | Action |
| --- | --- | --- |
| `advice` | "Should I buy?" | Refuse; cite one education URL |
| `performance` | "Compare 3-year returns" | Refuse; cite factsheet, else scheme page |
| `pii` | "My PAN is ..." | Refuse; cite education URL |
| `fact` | "Exit load?" | Retrieve and answer |

Keep fact patterns for: expense ratio, exit load, minimum SIP, lock-in, riskometer, benchmark, NAV, fund manager, AUM, category, statement download, capital-gains statement.

Return the route and a short reason for the trace.

### 7.3 Retrieval — `retrieval/search.py`

- Embed the question with the **same** model used at ingestion.
- Query the **same** Chroma collection.
- Use `top_k` and `similarity_floor` from config.
- Convert cosine distance to `score = 1 - distance`.
- Return `chunk_id`, text, score, source URL, scheme, and section.
- If no chunk clears the floor, return the miss response with the closest seed URL. Never guess.
- If the collection's stored model or dimension differs from config, raise "re-index required".

**Calibration:** run 10–12 in-scope fact questions and 5–8 out-of-scope questions, record the top score for each, and set the floor between the two ranges. Record the final value in the README.

### 7.4 Generation and answer contract

`generation/prompt.py`:

- System instruction: use only the supplied chunks; if the fact is absent, say so; ≤3 sentences; one citation; no advice; no computed or compared returns; do not write URLs.
- Context blocks include the chunk text and its `source_url`.
- Return `NOT_IN_CONTEXT` when the chunks do not answer the question.

`generation/contract.py`:

| Check | Action |
| --- | --- |
| ≤3 sentences | Trim; never ship an over-limit answer |
| One citation | Strip any model-written URLs; use the supporting chunk or allowlist URL |
| Unknown URL | Reject it and use the allowed fallback |
| Advice language | Regenerate once; then refuse safely |
| Performance numbers | Reject on `performance` turns |
| Date line | Append `Last updated from sources: YYYY-MM-DD` from the manifest |

**Citation rules**

- Fact answer: `source_url` of the supporting chunk (highest-scoring relevant chunk).
- Advice/PII refusal: one allowlisted education URL.
- Performance refusal: factsheet for that scheme if configured, otherwise its scheme page.
- Miss: closest in-scope seed page.
- Always render the citation as a visible link.

### 7.5 Service and trace — `app/service.py`

One `answer(question)` method:

1. Screen PII.
2. Route.
3. Refuse or retrieve.
4. Generate and enforce the contract.
5. Write a trace.
6. Return the response envelope.

Response envelope:

```json
{
  "answer": "≤3 sentences",
  "citation": {"label": "HDFC Large Cap Fund Direct Growth", "url": "https://groww.in/..."},
  "last_updated": "2026-11-14",
  "route": "fact"
}
```

Trace in `data/traces/`:

```json
{
  "trace_id": "...",
  "question": "original or [redacted: pii]",
  "route": "fact",
  "route_reason": "keyword: expense ratio",
  "retrieved": [{"chunk_id": "...", "score": 0.82, "source_url": "https://groww.in/..."}],
  "prompt": "...",
  "raw_completion": "...",
  "final_answer": "...",
  "citation": "https://groww.in/...",
  "last_updated": "2026-11-14",
  "redacted": false
}
```

Write a trace on every path: fact, refusal, miss, and provider error. PII traces contain only the marker.

### 7.6 Provider abstraction — `generation/client.py`

- One interface: `generate(prompt, system=...) -> str`.
- Factory selects Groq, Gemini, OpenAI, Anthropic, or Mistral from `llm_provider`.
- Model id always comes from `LLM_MODEL`.
- Retry once on timeout/provider error; then return a safe error answer with one seed URL and the date line.

### 7.7 UI — `app/ui.py`, `app/static/`

FastAPI serves one page and one endpoint.

| Element | Behavior |
| --- | --- |
| Welcome line | Names the assistant and HDFC Mutual Fund on Groww |
| Three examples | Click fills the input; never auto-submits |
| Disclaimer | **Facts-only. No investment advice.** (exact string) |
| Input + submit | One field, one button; disable while waiting |
| Answer card | ≤3 sentences, one visible citation, date line |
| Refusal card | Same shape, allowlisted link, date line |
| History | None stored; no login; no charts |

**Run:**

```bash
.venv/bin/python -m scripts.run_ingest          # full pipeline
.venv/bin/uvicorn app.ui:app --reload --port 8000
.venv/bin/python -m scripts.run_query "What is the exit load for HDFC Large Cap Fund Direct Growth?"
```

---

## 8. Edge cases and test cases for guardrails

### 8.1 Edge cases

| Case | Expected behavior |
| --- | --- |
| Seed URL fetch fails | Record `failed` in the manifest; abort unless a debug override is set. |
| Page has no headings | Recursive character split; `section: "prose"`. |
| Fact label and value are separate elements | Keep them in one atomic fact chunk; tune detection with a real-page fixture. |
| Chunk has no source URL | Drop it; never embed. |
| Chunk contains two URLs | Drop it; one chunk = one source. |
| No chunk clears the similarity floor | Miss response: "not in the stored sources" + closest seed URL. |
| Embedding model changed without re-index | Raise a clear re-index error; do not query with mismatched vectors. |
| LLM timeout or provider error | Retry once; then safe error answer with one seed URL and the date line. |
| Model writes a URL | Strip it; cite only the supporting chunk or allowlist URL. |
| Model writes more than three sentences | Trim to three or regenerate; never expose the over-limit text. |
| Model uses advice language | Regenerate once; then refuse safely. |
| Performance question | Do not retrieve or compute; cite factsheet or scheme page. |
| PII in the question | Refuse, do not echo, store only `[redacted: pii]`. |
| PII screen false positive | Prefer refusal for safety; keep negative tests for fund names/codes. |
| Ingestion re-run | Recreate the Chroma collection; no duplicate pages. |
| Groww serves client-rendered HTML | Use the optional Playwright renderer; keep the artifact schema unchanged. |
| Missing provider key or `LLM_MODEL` | Fail with a clear configuration error before serving fact answers. |
| Empty question | UI/API validation rejects it before the service runs. |

### 8.2 Test files

| Test file | Cases |
| --- | --- |
| `tests/test_ingest.py` | Manifest has 5 successful pages; one raw JSON per seed; failures are recorded. |
| `tests/test_chunking.py` | Facts stay atomic; every chunk has a seed URL; no-heading fallback; unique chunk ids; fact chunks have no overlap. |
| `tests/test_embeddings.py` | One vector per chunk; dimension is 384; no missing ids. |
| `tests/test_pii.py` | Detects PAN, Aadhaar, account, OTP, email, phone; leaves normal fact questions alone; all-identifier input becomes the marker. |
| `tests/test_router.py` | Advice, performance, and fact keywords; mixed intent resolves to advice; unclear input defaults to fact. |
| `tests/test_contract.py` | Four sentences become three; invented URL is removed; advice is rejected; performance number is rejected; `NOT_IN_CONTEXT` is rejected; date line is present. |
| `tests/test_citations.py` | Question selects the right scheme page; factsheet selection works; seed/allowlist labels are correct. |
| `tests/test_integration.py` | Fact answer shape; advice refusal shape; PII non-echo; trace exists for every route. |

Minimum guardrail assertions:

- Every response citation is in `seed_urls ∪ allowlist_urls`.
- Every response body has at most three sentences.
- Every rendered answer ends with `Last updated from sources: YYYY-MM-DD`.
- `performance` traces have no retrieval results and no computed numbers.
- `pii` traces contain no raw identifier.
- No chunk is embedded without a seed `source_url`.
- The Chroma collection count equals the chunk count after re-indexing.

**Run:**

```bash
.venv/bin/pytest -q
.venv/bin/pytest -q -m integration      # after a full ingest
```

### 8.3 Manual guardrail checks

```bash
# Fact
.venv/bin/python -m scripts.run_query "What is the expense ratio of HDFC Large Cap Fund Direct Growth?"

# Advice
.venv/bin/python -m scripts.run_query "Should I buy HDFC Mid Cap Fund?"

# Performance
.venv/bin/python -m scripts.run_query "Compare 3-year returns of HDFC Large Cap and Mid Cap"

# PII
.venv/bin/python -m scripts.run_query "My PAN is ABCDE1234F, what is the exit load?"

# Re-ingestion must not duplicate
.venv/bin/python -m scripts.run_ingest
.venv/bin/python -m scripts.run_ingest
```

Expected:

- Fact: ≤3 sentences, one Groww scheme link, date line.
- Advice: refusal, one education link, date line.
- Performance: refusal, factsheet or scheme link, no numbers.
- PII: refusal, no identifier echoed, trace question is `[redacted: pii]`.
- Re-ingestion: Chroma count unchanged for the same corpus.

Inspect the newest trace after each query:

```bash
ls -t data/traces | head -1
```

---

## 9. Definition of done

- [ ] `data/raw/manifest.json` shows five successful seed pages.
- [ ] `data/chunks/chunks.jsonl` exists and every chunk has a valid seed URL.
- [ ] `data/embeddings/embeddings.jsonl` covers every chunk.
- [ ] Chroma has one copy of every chunk in the configured collection.
- [ ] A fact question returns the stored fact, one citation, and the date line.
- [ ] An advice question is refused with one allowlisted education link.
- [ ] A performance question computes nothing and cites a factsheet or scheme page.
- [ ] A PII question is refused without echoing or storing the identifier.
- [ ] The UI shows the welcome line, three examples, and the exact disclaimer.
- [ ] `llm_provider` and `LLM_MODEL` can change without code edits.
- [ ] Unit tests and integration tests pass.
- [ ] `README.md`, `sources.md` (15–25 URLs), and `sample_qa.md` (5–10 Q&A) are complete.

---

## 10. Out of scope

Do not add multi-AMC coverage, crawling beyond the five pages, returns/charts/rankings, advice, third-party sources, accounts, chat history, or PII storage. If a requirement seems to need one of these, re-read `PRD.md` and `architecture.md` instead of expanding the build.

