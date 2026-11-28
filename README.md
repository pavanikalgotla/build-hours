# HDFC Mutual Fund Facts Assistant

A facts-only retrieval assistant over **five fixed HDFC Mutual Fund pages on Groww**. It answers published scheme facts with one visible citation, refuses advice, performance questions, and personal data, and never follows links or invents a URL.

Every response has exactly one citation, is at most three sentences, and ends with `Last updated from sources: YYYY-MM-DD`, where the date comes from the ingestion manifest.

---

## 1. Quick start

Requires Python 3.13 (developed on 3.13.17).

```bash
# 1. Environment
/usr/local/bin/python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt

# 2. Secrets and model id (never committed)
cp .env.example .env
#   edit .env: set GROQ_API_KEY (or the key for your chosen provider)
#              and LLM_MODEL

# 3. Build the corpus (scrape -> load -> chunk -> embed -> store)
.venv/bin/python -m scripts.run_ingest

# 4. Ask a question
.venv/bin/python -m scripts.run_query "What is the expense ratio of HDFC Large Cap Fund Direct Growth?"

# 5. Or start the web UI
.venv/bin/uvicorn app.ui:app --reload --port 8000
#   open http://localhost:8000
```

Fact answers need a provider key. Refusals and misses work without one.

---

## Deploy to Vercel

The repo is deployment-ready: `pyproject.toml` points Vercel at `app.ui:app`, `vercel.json` sets a 60-second function timeout, `requirements.txt` is the torch-free runtime set, and the 116-chunk corpus plus ONNX weights are committed. The function bundle is roughly 350 MB (under Vercel's 500 MB limit); the ONNX export produces the same vectors as the local torch model (cosine 1.0 on calibration probes).

**Dashboard steps**

1. Vercel → **Add New… → Project** → import `https://github.com/pavanikalgotla/build-hours.git`.
2. Framework preset: **FastAPI**. Root Directory: `.` (default). Leave Build Command and Output Directory at their defaults — Vercel installs `requirements.txt`.
3. Add these **Environment Variables** for Production (and Preview if you want previews to answer facts):

   | Name | Value |
   | --- | --- |
   | `GROQ_API_KEY` | your Groq API key |
   | `LLM_MODEL` | `qwen/qwen3.8-27b` |

   Vercel sets `VERCEL=1` automatically. `vercel_bootstrap.py` then sets `EMBEDDING_RUNTIME=onnx`, `HDFC_CHROMA_DIR=/tmp/hdfc-mf-chroma`, and `HDFC_TRACES_DIR=/tmp/hdfc-mf-traces`. You do **not** need to add those three yourself.
4. **Deploy**. Check `https://<project>.vercel.app/health` → `{"status":"ok"}`.

**CLI alternative** (needs Node 20+):

```bash
npm i -g vercel
vercel login
vercel link
vercel env add GROQ_API_KEY production
vercel env add LLM_MODEL production
vercel --prod
```

`.env` is never committed — set secrets only in Vercel. To refresh the deployed corpus, re-run the local ingest, commit the changed `data/raw/manifest.json`, `data/chunks/chunks.jsonl`, `data/embeddings/`, and `data/chroma/`, then redeploy.

---

## 2. Configuration

Two files, with a deliberate split:

| File | Holds |
| --- | --- |
| `config/config.yaml` | Seeds, allowlist, embedding model, vector store, thresholds, paths, provider name |
| `.env` | Provider API key and `LLM_MODEL` only — secrets and the model id never live in YAML |

Key `config.yaml` settings:

| Setting | Value | Meaning |
| --- | --- | --- |
| `seed_urls` | 5 Groww pages | The entire crawled corpus; nothing else is fetched |
| `allowlist_urls` | 18 typed entries | Education / factsheet links used only for refusal citations |
| `embedding_model` | `sentence-transformers/all-MiniLM-L6-v2` | Must match the model used at index time |
| `top_k` | `4` | Chunks sent to the model |
| `similarity_floor` | `0.35` | Below this, the answer is a miss (see §6) |
| `llm_provider` | `groq` | `groq`, `gemini`, `openai`, `anthropic`, or `mistral` |
| `chunk_target_tokens` / `chunk_overlap_tokens` | `400` / `60` | Prose chunk window |

Switching providers is a config edit: change `llm_provider` in `config.yaml`, put the matching key in `.env`, and set `LLM_MODEL` to a model that provider actually serves. No code changes are needed. The client is built lazily, only on the fact path.

### Environment variables

```dotenv
GROQ_API_KEY=            # required for the default provider
LLM_MODEL=qwen/qwen3.8-27b
# Set only the key for the provider you select:
# GEMINI_API_KEY= / OPENAI_API_KEY= / ANTHROPIC_API_KEY= / MISTRAL_API_KEY=
```

A missing key or model id raises a clear `ConfigurationError` before a fact answer is attempted; provider call errors retry once and then return a safe error answer.

---

## 3. Ingestion stages

`scripts/run_ingest.py` runs all four stages with no arguments, or one at a time:

```bash
.venv/bin/python -m scripts.run_ingest --stage scrape   # network -> data/raw + manifest.json
.venv/bin/python -m scripts.run_ingest --stage load     # read + validate data/raw (disk only)
.venv/bin/python -m scripts.run_ingest --stage chunk    # raw -> data/chunks/chunks.jsonl
.venv/bin/python -m scripts.run_ingest --stage embed    # chunks -> data/embeddings
.venv/bin/python -m scripts.run_ingest --stage store    # chunks + embeddings -> Chroma
```

Run order matters: each stage reads the previous stage's files. `store` recreates the collection, so a full re-ingest never appends duplicates. Changing `embedding_model` requires re-running `chunk`, `embed`, and `store`; retrieval detects a stale model or dimension and raises `CollectionMismatchError` asking for a re-index.

Generated artifacts are gitignored:

```
data/raw/         raw blocks + manifest.json (run_date is the citation date)
data/chunks/      chunks.jsonl
data/embeddings/  embeddings.jsonl + manifest.json
data/chroma/      persistent Chroma collection
data/traces/      one JSON trace per question
```

---

## 4. Query paths

```
question
  -> PII screen        (match -> refuse, redact, never persist the identifier)
  -> router            advice -> refuse | performance -> refuse | fact -> retrieve
  -> retrieve          top-k chunks, optionally bound to the named scheme's page
  -> similarity floor  below floor -> miss
  -> generate          context-only prompt; NOT_IN_CONTEXT -> miss
  -> contract          <=3 sentences, strip model URLs, reject advice/return claims
  -> one citation + date line + trace
```

Routing order is **advice → performance → fact → LLM classifier → fact by default**. Advice and performance short-circuit retrieval. The LLM classifier is only called when keywords are inconclusive.

Citation rules:

| Route | Citation |
| --- | --- |
| `fact` | Supporting chunk's `source_url` (one of the five seeds) |
| `advice` / `pii` | First allowlisted education URL (SEBI) |
| `performance` | The named scheme's factsheet, else its scheme page |
| miss | Closest seed — the named scheme's page, else the AMC page |

Scheme-named questions are filtered to that scheme's own page at retrieval time. Without this, the identical "Exit load of 1% ..." line on four scheme pages lets a Large Cap question retrieve and cite the Mid Cap page.

---

## 5. Tests

```bash
.venv/bin/python -m pytest -q                      # offline + live integration (134 passed)
.venv/bin/python -m pytest -q -m "not integration" # offline only (132 passed)
```

Integration tests use the real corpus with a fake encoder and LLM; they need a completed ingest but no provider key. See `tests/test_{ingest,chunking,embeddings,store,pii,router,contract,citations,search,integration,ui}.py`.

---

## 6. Similarity floor calibration

Run `.venv/bin/python -m scripts.calibrate` to print per-question top scores. On the current 116-chunk corpus:

- In-scope minimum: **0.4167** (`How do I download a capital-gains statement?`)
- Clearly out-of-scope maximum: **0.2240**
- One vocabulary-sharing outlier: `Tell me a joke about mutual funds.` scores **0.5813**

The configured floor stays at **0.35** — above the clearly out-of-scope range and below every in-scope fact question. The joke outlier is not solved by raising the floor (that would cut into in-scope questions); it is caught by the LLM's `NOT_IN_CONTEXT` gate. The calibration script reports this overlap explicitly rather than suggesting a misleading midpoint.

---

## 7. Scope and known limits

**In scope:** published facts from the five seed pages — expense ratio, exit load, minimum SIP / investment, AUM, NAV, benchmark, fund manager, category, riskometer, scheme objective, and fund-house launch date.

**Never produced:** investment advice, recommendations, portfolio or suitability opinions, computed or compared returns, rankings, predictions, or links outside the source list.

Known limits:

- A Groq key is present in `.env`, and `qwen/qwen3.8-27b` was verified against the live Groq model list on 2026-11-24. Fact answers still depend on that key remaining valid; refusals and misses work offline.
- If you switch providers, use a model that provider actually serves and update both `llm_provider` and `LLM_MODEL`.
- The five pages do not contain an ELSS **lock-in** figure or **capital-gains statement** download steps. Those intents are classified as facts but return a miss, because the facts-only contract forbids answering from memory.
- NAV and AUM are point-in-time values; the answer includes the page's own date where available.
- Returns tables and per-scheme "Fund Performance" prose are dropped at chunk time. Holdings include asset-allocation percentages, which are portfolio weights, not returns.
- `www.hdfcfund.com` returns HTTP 403 to automated clients from this environment; the allowlisted factsheets use the official `files.hdfcfund.com` PDFs instead.
- There is no stored chat history, login, or PII persistence. Traces store questions only in redacted form on the PII route.

---

## 8. File map

```
app/         models, pii screen, router, citation helpers, service, FastAPI UI + static assets
retrieval/   query embedding, Chroma search, similarity floor, scheme filtering
generation/  prompt, answer contract, provider client factory
pipeline/    load, chunk, embed, store stages
config/      config.yaml + typed settings loader
scripts/     run_ingest, run_query, calibrate
tests/       offline guardrail tests + live integration tests
sources.md   the 23 verified source URLs and citation rules
sample_qa.md 10 captured questions and answers incl. refusals
```

Design details: `architecture.md`, `PRD.md`, and `implementation.md`.
