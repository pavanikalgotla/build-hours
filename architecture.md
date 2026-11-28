# Architecture: HDFC Mutual Fund Facts Assistant

**Status:** Draft
**Source of truth:** `PRD.md` (and `Doc/ProblemStatement.txt`)
**Purpose:** A facts-only RAG assistant over five official HDFC Mutual Fund pages on Groww. Every answer cites exactly one URL and ends with the ingestion date.

---

## 1. Architectural Goals

| Goal | Architectural decision |
| --- | --- |
| Traceable answers | Every chunk carries a source URL; every response carries exactly one citation from the corpus or allowlist. |
| Facts only, no advice | A pre-retrieval router classifies each turn as `fact`, `advice`, `performance`, or `pii`, and only `fact` reaches retrieval. |
| Inspectable RAG demo | Each pipeline stage writes an artifact to disk before the next stage starts. |
| Config over code | Embedding model, vector store, top-k, similarity floor, paths, and LLM provider are config values, not call-site constants. |
| No PII | Input is pattern-screened before logging; raw text is never persisted for `pii` turns. |
| Small blast radius | Five seed pages only; no link following; the allowlist is manually curated. |

---

## 2. System Context

```
+-------------------+          +-----------------------------+
|  Retail user /    |  HTTPS   |  Web UI (single page)       |
|  Support team     |--------->|  welcome, 3 examples,       |
+-------------------+          |  input, answer + citation   |
                               +--------------+--------------+
                                              |
                                              v
                               +-----------------------------+
                               |  App / API layer            |
                               |  (FastAPI or Streamlit)     |
                               +--------------+--------------+
                                              |
                       +----------------------+----------------------+
                       |                                             |
                       v                                             v
            +----------------------+                     +----------------------+
            |  Query pipeline      |                     |  Ingestion pipeline  |
            |  PII screen ->       |                     |  load -> chunk ->    |
            |  router -> retrieve  |                     |  embed -> upsert     |
            |  -> generate         |                     +----------+-----------+
            +----------+-----------+                                |
                       |                                            |
                       v                                            v
            +----------------------+                     +----------------------+
            |  ChromaDB collection |<--------------------|  ChromaDB collection |
            +----------+-----------+                     +----------------------+
                       |
                       v
            +----------------------+
            |  LLM provider        |
            |  (Groq by default)   |
            +----------------------+
```

The UI never talks to Chroma or the LLM directly. The app layer owns config loading, routing, retrieval, generation, artifact writes, and the answer contract.

---

## 3. Layered View

| Layer | Responsibility | Key modules (suggested) |
| --- | --- | --- |
| Presentation | Welcome line, three example questions, input, answer card, disclaimer, "last updated" line. | `app/ui.py` |
| Orchestration | Request lifecycle, router, retrieval, generation, response assembly, trace writing. | `app/service.py`, `app/router.py` |
| Ingestion | Fetch, clean, chunk, embed, upsert, manifest. | `pipeline/load.py`, `pipeline/chunk.py`, `pipeline/embed.py`, `pipeline/store.py` |
| Retrieval | Query embedding, top-k search, similarity floor, citation selection. | `retrieval/search.py` |
| Generation | Prompt construction, LLM client abstraction, response validation. | `generation/prompt.py`, `generation/client.py`, `generation/contract.py` |
| Configuration | Seed URLs, allowlist, model ids, store settings, thresholds, paths. | `config/config.yaml`, `.env`, `config/settings.py` |
| Persistence | Raw docs, chunks, embeddings, Chroma directory, traces. | `data/` |

---

## 4. Ingestion Pipeline

Ingestion is a batch, offline path. It runs top to bottom, and each stage's output is committed to disk before the next stage reads it. Re-running ingestion **replaces** the collection; it does not append duplicates.

### 4.1 Stage 1 — Data loading

**Input:** `seed_urls` from `config.yaml` (exactly five URLs).

**Process:**
1. Fetch each URL over HTTP with a normal browser user agent.
2. Extract main content; strip `<script>`, navigation chrome, footers, and outbound links.
3. Never follow links found on the page.
4. Record `url`, `name` (scheme or AMC), and `fetched_at`.

**Output:** `data/raw/<slug>.json` per URL plus `data/raw/manifest.json` containing the run timestamp and URL-to-file map.

**Failure behavior:** A failed fetch is recorded in the manifest as `failed` and does not silently disappear. Ingestion does not proceed with fewer than five successful pages unless explicitly overridden for a debug run.

### 4.2 Stage 2 — Chunking

Structure-aware chunking because Groww pages mix a compact fact block with prose.

```
document
  |
  +-- detect fact rows (label + value pairs)
  |       |
  |       +-- keep each labeled fact, or a tight group of facts for one scheme,
  |           in one chunk (label never separated from value)
  |           -> no overlap
  |
  +-- remaining prose
          |
          +-- split on headings
          +-- pack to ~400 tokens
          +-- ~60-token overlap between adjacent prose chunks
          |
          +-- no headings? fall back to recursive character splitting
              at the same target/overlap, section = "prose"
```

**Rules:**
- A chunk never contains two source URLs.
- A chunk without a source URL is dropped and not embedded.
- Fact chunks are atomic and have no overlap.
- Metadata attached to every chunk: `chunk_id`, `source_url`, `scheme_name`, `amc`, `section`, `chunk_index`, `fetched_at`, `chunk_type` (`fact` or `prose`).

**Output:** `data/chunks/chunks.jsonl` (one JSON object per line).

### 4.3 Stage 3 — Embedding

- Model: `embedding_model` from config, default `sentence-transformers/all-MiniLM-L6-v2`.
- Embed `chunk.text` only; metadata is stored alongside, not embedded.
- Validate vector count equals chunk count and that every `chunk_id` has a vector.

**Output:** `data/embeddings/embeddings.jsonl` — `{chunk_id, vector dim, vector}` aligned by `chunk_id`. If Chroma is treated as the embedding record, this directory may contain a manifest that points at the Chroma persist directory instead.

### 4.4 Stage 4 — Vector store

- Store: ChromaDB, at `chroma_persist_dir`, collection `chroma_collection`.
- Upsert documents, embeddings, and metadata.
- Reset/recreate the collection at the start of a full re-index so there is exactly one copy of each page.

**Output:** Chroma persist directory.

### 4.5 Ingestion run order

```
load  -> write data/raw + manifest
chunk -> read raw -> write data/chunks/chunks.jsonl
embed -> read chunks -> write data/embeddings
store -> read chunks + embeddings -> upsert Chroma
```

The ingestion timestamp (`fetched_at` / run date) is the single source for the `Last updated from sources:` line.

---

## 5. Query Pipeline

```
user message
   |
   v
[1] PII screen  --match--> refuse (pii), do not persist raw text
   | no match
   v
[2] Router (keyword pre-check, LLM only when unclear)
   |
   +-- advice ------> refuse, cite one education URL from allowlist
   +-- performance -> refuse to compute/compare, cite factsheet URL or scheme page
   +-- pii --------> refuse, cite safe education URL, no raw persistence
   +-- fact -------> [3] retrieve
                        |
                        v
                   top-k chunks + scores
                        |
                        +-- all below similarity floor --> "not in stored sources"
                        |                                  + closest seed URL
                        |
                        +-- at least one above floor ----> generate
                                                             |
                                                             v
                                                    [4] contract enforcement
                                                             |
                                                             v
                                                    answer + 1 citation + date
                                                             |
                                                             v
                                                    write trace
```

### 5.1 PII screen

Runs before routing and before any logging. Patterns cover PAN, Aadhaar, account numbers, OTPs, email, and phone numbers.

- If a match is found, the turn is classified `pii`.
- The raw message is **not** written to the trace.
- The response does not echo the identifier.
- If redaction would leave an empty question, the trace stores a redaction marker such as `[redacted: pii]`.

### 5.2 Router

The router returns one of `fact`, `advice`, `performance`, `pii`.

- Deterministic keyword checks handle clear cases cheaply (`should I buy`, `which is better`, `calculate returns`, `my PAN`).
- The LLM classifier is invoked only when keywords are inconclusive.
- `advice` and `performance` short-circuit retrieval; the assistant never retrieves scheme performance data to answer them.
- Routing labels and the reason are written into the trace.

### 5.3 Retrieval

- Query embedding uses the **same** `embedding_model` that built the collection.
- Search runs against the **same** Chroma collection written at ingestion.
- `top_k` (default 4) and `similarity_floor` come from config.
- Results include `chunk_id`, text, score, and `source_url`.
- If no chunk clears the floor, the assistant returns the miss response: state the fact is not in the stored sources and cite the most relevant in-scope seed page.

### 5.4 Citation selection

- **Fact answers:** the citation is the `source_url` of the single chunk that directly supports the stated fact.
- If multiple chunks support the answer, pick the most direct one (highest score among chunks that contain the specific fact).
- **Refusals:** the citation is one allowlisted education URL (`advice`/`pii`) or the scheme's factsheet URL, otherwise its scheme page (`performance`).
- The citation is always rendered as a visible link, never implied.

### 5.5 Generation

**Prompt inputs:** system instruction, retrieved chunks (text + `source_url`), the user question, and the routing label.

**System instruction requirements:**
- Use only the supplied chunks.
- If the fact is absent, say so; do not use model memory.
- Maximum three sentences.
- Exactly one citation.
- No advice language.
- No computed or compared returns.

**Output:** raw completion, then a contract-checked final answer.

### 5.6 Answer contract enforcement

A deterministic validator runs after generation and can rewrite or reject:

| Check | Enforcement |
| --- | --- |
| ≤ 3 sentences | Trim/reject; never ship over the limit. |
| Exactly one citation URL | Must be in seed list or allowlist; reject unknown hosts/URLs. |
| Visible link | Rendered as Markdown/HTML link in the UI. |
| `Last updated from sources: YYYY-MM-DD` | Appended from ingestion timestamp, not request time. |
| No computed performance numbers | Pattern/regex check for return-like numbers in `performance` turns. |
| No advice language | Blocklist ("you should", "recommended", "good time to buy", etc.). |

The validator is the last line of defense; the prompt is the first.

### 5.7 Trace

One JSON trace per question in `data/traces/`, written after the response is assembled:

```json
{
  "trace_id": "...",
  "question": "redacted or original post-PII-screen text",
  "route": "fact",
  "route_reason": "keyword: expense ratio",
  "retrieved": [
    {"chunk_id": "...", "score": 0.82, "source_url": "https://groww.in/..."}
  ],
  "prompt": "...",
  "raw_completion": "...",
  "final_answer": "...",
  "citation": "https://groww.in/...",
  "last_updated": "2026-11-14",
  "redacted": false
}
```

For `pii` turns, `question` is a redaction marker and no identifier is stored.

---

## 6. Data Model

### 6.1 Chunk

| Field | Type | Notes |
| --- | --- | --- |
| `chunk_id` | string | Stable hash of `source_url` + index + text. |
| `text` | string | Chunk content. |
| `source_url` | string | Required; must be a seed URL. |
| `scheme_name` | string | Scheme or AMC name. |
| `amc` | string | `HDFC Mutual Fund`. |
| `section` | string | Heading or `prose`. |
| `chunk_index` | integer | Order within the document. |
| `chunk_type` | enum | `fact` or `prose`. |
| `fetched_at` | ISO date | Drives "last updated". |

### 6.2 Allowlist entry

| Field | Type | Notes |
| --- | --- | --- |
| `url` | string | Official AMC/SEBI/AMFI/factsheet page. |
| `type` | enum | `education` or `factsheet`. |
| `scheme` | string \| null | Optional scheme binding for factsheet links. |

### 6.3 Response envelope

```json
{
  "answer": "string (<= 3 sentences)",
  "citation": {"label": "...", "url": "..."},
  "last_updated": "YYYY-MM-DD",
  "route": "fact | advice | performance | pii"
}
```

---

## 7. Configuration

Configuration is split into secrets (`.env`) and non-secret settings (`config.yaml`).

### 7.1 `.env`

| Variable | Purpose |
| --- | --- |
| `GROQ_API_KEY` | Required when `llm_provider: groq`. |
| `LLM_MODEL` | Model id passed to the selected provider (no hardcoded model string in code). |
| Provider keys | `GEMINI_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `MISTRAL_API_KEY` only when that provider is selected. |

### 7.2 `config.yaml`

```yaml
seed_urls:
  - https://groww.in/mutual-funds/amc/hdfc-mutual-funds
  - https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth
  - https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth
  - https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth
  - https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth

allowlist_urls:
  - url: https://www.sebi.gov.in/...        # example education entry
    type: education
  - url: https://www.amfiindia.com/...       # example education entry
    type: education
  - url: https://www.hdfcfund.com/...        # example factsheet entry
    type: factsheet
    scheme: HDFC Large Cap Fund Direct Growth

embedding_model: sentence-transformers/all-MiniLM-L6-v2
vector_store: chroma
chroma_persist_dir: data/chroma
chroma_collection: hdfc_mf_facts
chunk_target_tokens: 400
chunk_overlap_tokens: 60
top_k: 4
similarity_floor: 0.35
llm_provider: groq            # groq | gemini | openai | anthropic | mistral

paths:
  raw: data/raw
  chunks: data/chunks
  embeddings: data/embeddings
  traces: data/traces
```

### 7.3 Provider abstraction

All LLM calls go through one client interface (`generate(prompt) -> str`). The factory selects an implementation from `llm_provider`; the model id always comes from `LLM_MODEL`. Switching providers is a config edit, not a code edit. Changing the embedding model requires re-indexing because query and document vectors must match.

---

## 8. UI Architecture

Single page, no login, no stored chat history.

| Element | Behavior |
| --- | --- |
| Welcome line | Names the assistant and the in-scope AMC (HDFC Mutual Fund on Groww). |
| Three example questions | Click fills the input; they do not auto-submit. |
| Disclaimer | Persistent: **Facts-only. No investment advice.** |
| Input + submit | One text field and one submit control. |
| Answer card | ≤ 3 sentences, one visible citation link, `Last updated from sources: YYYY-MM-DD`. |
| Refusal card | Same shape, one allowlisted link, same date line. |

No charts, no return figures, no account state.

---

## 9. Safety and Compliance

- **Source allowlisting:** Retrieval only uses the five seed URLs; citations are restricted to seed URLs plus the allowlist. Unknown URLs are rejected by the contract validator.
- **No crawling outward:** Ingestion never follows links from the seed pages.
- **No PII:** PII screen runs before routing and logging. `pii` turns are not persisted verbatim and identifiers are never echoed.
- **No performance computation:** Router sends performance requests to refusal; the contract validator checks for computed return-like output.
- **No advice:** Keyword blocklist plus prompt instruction plus post-generation validation.
- **Disclaimer:** The exact string **Facts-only. No investment advice.** appears in the UI, README, and sample Q&A.

---

## 10. Error Handling and Edge Cases

| Case | Behavior |
| --- | --- |
| Seed URL fetch fails | Record `failed` in manifest; abort unless a debug override is set. |
| Page has no headings | Recursive character split fallback, `section: prose`. |
| Chunk missing source URL | Drop the chunk; never embed it. |
| No chunk clears similarity floor | Miss response: "not in the stored sources" + closest seed URL. |
| LLM timeout / provider error | Retry once; on failure return a safe error answer with a single seed URL and the date line. |
| Model emits multiple citations | Contract validator reduces to the single most direct citation. |
| Model exceeds three sentences | Trim to three or regenerate; never expose the over-limit output. |
| Model invents a URL | Reject; replace with the supporting chunk's `source_url`. |
| Query contains PII | Refuse, redact trace, do not echo. |
| Ingestion re-run | Recreate the collection so pages are not duplicated. |

---

## 11. Suggested Repository Layout

```
.
├── PRD.md
├── architecture.md
├── README.md
├── config/
│   ├── config.yaml
│   └── settings.py
├── pipeline/
│   ├── load.py
│   ├── chunk.py
│   ├── embed.py
│   └── store.py
├── retrieval/
│   └── search.py
├── generation/
│   ├── client.py
│   ├── prompt.py
│   └── contract.py
├── app/
│   ├── router.py
│   ├── service.py
│   └── ui.py
├── scripts/
│   ├── run_ingest.py
│   └── run_query.py
├── data/
│   ├── raw/
│   ├── chunks/
│   ├── embeddings/
│   ├── chroma/
│   └── traces/
├── sources.md
├── sample_qa.md
└── .env.example
```

---

## 12. Sequence: Fact Question

```
User -> UI: "What is the expense ratio of HDFC Large Cap Fund Direct Growth?"
UI -> Service: message
Service -> PII screen: check
PII screen -> Service: no match
Service -> Router: classify
Router -> Service: fact
Service -> Embedder: embed question (same model as ingestion)
Embedder -> Service: query vector
Service -> Chroma: top-k search
Chroma -> Service: chunks + scores + source_urls
Service -> LLM: system instruction + chunks + question
LLM -> Service: raw completion
Service -> Contract: validate sentences, citation, no advice, no computed returns
Contract -> Service: final answer + citation
Service -> Traces: write trace JSON
Service -> UI: answer + visible citation + "Last updated from sources: YYYY-MM-DD"
```

## 13. Sequence: Advice or Performance Question

```
User -> UI: "Should I buy this fund?" / "Compare 3-year returns"
UI -> Service: message
Service -> PII screen: no match
Service -> Router: classify
Router -> Service: advice | performance
Service -> Allowlist: pick one education or factsheet URL
Service -> Traces: write trace (no retrieval)
Service -> UI: <=3 sentence refusal + one allowlisted link + date line
```

---

## 14. Phase-Wise Delivery

| Phase | Scope | Exit criterion |
| --- | --- | --- |
| 1. Data loading | Fetch and persist five pages + manifest. | `data/raw/` has one artifact per seed URL. |
| 2. Chunking | Structure-aware fact/prose chunks. | `data/chunks/chunks.jsonl` exists; every chunk has a seed `source_url`. |
| 3. Embedding | Embed chunks with the configured model. | `data/embeddings/` aligned to chunk ids. |
| 4. Vector store | Upsert into Chroma at configured path/collection. | Collection is queryable and contains one copy per page. |
| 5. Retrieval | Query path with top-k and similarity floor. | Traces show retrieved chunks, scores, and source URLs. |
| 6. Generation + UI | Router, prompts, contract enforcement, single-page UI. | Fact and refusal questions return ≤3 sentences with one official link and the date line. |

---

## 15. Acceptance Criteria Mapping

| PRD criterion | Architectural mechanism |
| --- | --- |
| 1. Only five seed URLs loaded | `seed_urls` config + no link following in loader. |
| 2. Every chunk has a seed URL | Chunk schema requires `source_url`; invalid chunks dropped. |
| 3. Default embedding model | `embedding_model` config default. |
| 4. Vectors in Chroma | `chroma_persist_dir` + `chroma_collection`. |
| 5. Fact answers only from chunks | Retrieval + prompt "use only supplied chunks" + contract validator. |
| 6. Statement answer from stored text | Same fact path; citation from supporting chunk. |
| 7. Advice refusal ≤3 sentences + education link | Router `advice` + allowlist citation + contract cap. |
| 8. No computed returns | Router `performance` + no-performance prompt + validator. |
| 9. PII not traced | PII screen before logging; redaction marker. |
| 10. UI elements present | UI architecture section. |
| 11. Date line on every answer | Timestamp appended from ingestion `fetched_at`. |
| 12. Provider switch without code edit | Provider factory keyed on `llm_provider`; model id from `LLM_MODEL`. |

---

## 16. Known Limits

- Coverage is one AMC and four schemes plus the AMC overview page.
- Facts are only as fresh as the last ingestion run; the date line reflects that run.
- Groww markup changes can degrade fact-row detection; the prose fallback still indexes the page with weaker boundaries.
- The assistant cannot see a user's holdings or statements; download answers describe public steps only.
- A small corpus and small embedding model will miss paraphrases that do not resemble page text; the miss path is a citation plus "not in the stored sources".
- The Groq model id must be valid for the account; if rejected, set `LLM_MODEL` to a callable Qwen model rather than silently switching providers.
