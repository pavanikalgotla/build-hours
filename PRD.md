# PRD: HDFC Mutual Fund Facts Assistant

**Status:** Draft  
**Product:** Facts-only FAQ assistant for a fixed set of HDFC Mutual Fund pages on Groww  
**Source:** `Doc/ProblemStatement.txt`

## 1. Summary

Build a small retrieval-augmented assistant that answers factual questions about HDFC Mutual Fund schemes using only official public pages. Every answer cites one source link. The assistant does not give investment advice, compare returns, or accept personal data.

The prototype is a RAG demo. Each pipeline stage persists its output so the run can be inspected: load, chunk, embed, store, retrieve, answer.

## 2. Problem

Retail users and support or content teams repeatedly ask the same scheme facts: expense ratio, exit load, minimum SIP, ELSS lock-in, riskometer, benchmark, and how to download statements. Answers must stay traceable to a public page and must not drift into recommendations.

## 3. Users

| User | Job to be done |
| --- | --- |
| Retail user comparing schemes | Look up one published fact and the page it came from |
| Support or content team | Answer a repetitive mutual-fund question with a citation, without writing advice |

## 4. Goals

1. Answer a factual question about the in-scope schemes from the stored corpus.
2. Attach exactly one citation URL to every answer, including refusals.
3. Refuse portfolio, buy/sell, and other opinion questions with a short facts-only message and one educational link.
4. Keep answers to three sentences or fewer, and stamp when sources were last loaded.
5. Persist every RAG stage so the demo can show raw pages, chunks, embeddings, the vector store, and the retrieved context.

## 5. Non-goals

- Investment advice, portfolio construction, or buy/sell/hold opinions.
- Computing, ranking, or comparing returns or any other performance claim.
- Scraping pages linked from the five seed URLs.
- Screenshots or use of the Groww app backend.
- Third-party blogs, forums, or news as sources.
- Collecting or storing PAN, Aadhaar, account numbers, OTPs, email addresses, or phone numbers.
- Multi-AMC coverage, user accounts, or a production support console.

## 6. Scope

### 6.1 Ingestion corpus

Load and store only these five public pages. Do not follow links on them.

| # | Page | URL |
| --- | --- | --- |
| 1 | AMC overview — HDFC Mutual Fund | https://groww.in/mutual-funds/amc/hdfc-mutual-funds |
| 2 | Large Cap — HDFC Large Cap Fund Direct Growth | https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth |
| 3 | Flexi Cap — HDFC Flexi Cap Direct Plan Growth | https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth |
| 4 | ELSS — HDFC ELSS Tax Saver Fund Direct Plan Growth | https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth |
| 5 | Mid Cap — HDFC Mid Cap Fund Direct Growth | https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth |

URLs above are reconstructed from line-wrapped text in the problem statement. Confirm each URL resolves before ingestion.

### 6.2 Citation allowlist (not crawled)

The problem statement also asks for a source list of 15–25 URLs and for citations that can point at AMC, SEBI, or AMFI pages. That list is separate from the crawl.

- Retrieval over scheme facts uses the five Groww pages only.
- A hand-maintained allowlist in config holds extra official public URLs used when the assistant refuses or redirects: SEBI or AMFI investor-education pages, and official factsheet links when someone asks about returns.
- The assistant never retrieves from a URL that is not in the five-page corpus or this allowlist.
- The submitted source list is the five seed URLs plus the allowlist, within the 15–25 URL range. Allowlist entries are typed in; they are not discovered by crawling.

### 6.3 Questions the assistant answers

Factual lookups only, for example:

- Expense ratio of a named in-scope scheme
- Exit load
- Minimum SIP
- ELSS lock-in
- Riskometer
- Benchmark
- How to download a capital-gains or account statement, as described on the stored pages

If the fact is not present in the retrieved chunks, the assistant says it is not in the stored sources and cites the most relevant in-scope page. It does not fill the gap from model memory.

### 6.4 Questions the assistant refuses

Refuse, and do not answer from general knowledge:

- “Should I buy or sell?” and any portfolio, suitability, or allocation question
- Requests to compute, compare, or rank returns or other performance
- Requests that include or ask the user to provide PAN, Aadhaar, account numbers, OTPs, email, or phone

Refusal copy is polite, states that the assistant shares published facts only, and includes one relevant allowlisted educational link. Performance questions point at the official factsheet link from the allowlist when one exists for that scheme; otherwise they point at the scheme page and say returns are not computed here.

If a message contains a disallowed identifier, do not store the raw message. Respond that personal identifiers are not accepted, and do not echo the identifier back.

## 7. User experience

A single small page:

- Welcome line naming the assistant and the in-scope AMC (HDFC Mutual Fund on Groww).
- Three example questions the user can click to fill the input. Suggested examples:
  1. What is the expense ratio of HDFC Large Cap Fund Direct Growth?
  2. What is the lock-in for HDFC ELSS Tax Saver Fund Direct Plan Growth?
  3. How do I download a capital-gains statement?
- Persistent note: **Facts-only. No investment advice.**
- One text input and a submit control.
- The answer shows at most three sentences, one citation link, and a line: `Last updated from sources: <date>`.
- The date is the ingestion timestamp of the corpus, not the clock time of the question.

No login, no chat history stored with personal data, and no charts of returns.

## 8. Answer contract

Every response, including refusals, follows this shape:

1. At most three sentences.
2. Exactly one citation URL, chosen from the corpus or the allowlist. The link is visible, not only implied.
3. A final line: `Last updated from sources: YYYY-MM-DD`.
4. No performance numbers computed by the model.
5. No advice language (“you should”, “recommended”, “good time to buy”).

The model may only state a scheme fact that appears in the retrieved chunks. The citation URL must be the source URL of the chunk used for that fact. If several chunks support the answer, cite the single most direct one.

## 9. RAG pipeline

Stages run in order. Each stage writes its artifact to disk before the next stage starts, so the demo can open the files without re-running the model.

| Stage | What it does | Artifact |
| --- | --- | --- |
| 1. Data loading | Fetch the five seed URLs over HTTP. Keep main text. Drop scripts, navigation chrome, and outbound links. Record URL, scheme or AMC name, and fetch time. | `data/raw/` — one document per URL plus a manifest |
| 2. Chunking | Split each document with the strategy in §9.1. Attach metadata: source URL, scheme name, AMC, section label, chunk index, fetched_at. | `data/chunks/` — JSONL of chunks |
| 3. Embedding | Embed chunk text with the configured model. | `data/embeddings/` — vectors aligned to chunk ids, or the Chroma persist directory if the store is the embedding record |
| 4. Vector store | Upsert chunks and vectors into ChromaDB. Collection name comes from config. | Chroma persist directory |
| 5. Retrieval | Embed the user question with the same model. Return top-k chunks from the same collection, with scores and source URLs. | `data/traces/` — one JSON trace per question |
| 6. Generation | Send the instruction, retrieved chunks, and the user question to the configured LLM. Enforce the answer contract. | Same trace file: prompt, raw completion, final answer, citation |

Re-running ingestion replaces the collection for this demo. It does not append a second copy of the same pages.

### 9.1 Chunking strategy

Groww scheme pages mix a compact fact block (expense ratio, exit load, minimum SIP, lock-in, riskometer, benchmark) with longer prose (overview, statement download steps).

Use structure-aware chunking:

- Detect fact rows and keep each labeled fact, or a tight group of fact rows for one scheme, in a single chunk. Do not split a fact label from its value.
- Split remaining prose on headings, then pack to a target size.
- Target size: about 400 tokens. Overlap: about 60 tokens, and only on prose chunks. Fact chunks have no overlap.
- If a page has no detectable headings, fall back to recursive character splitting at the same target size and overlap, and mark the chunk section as `prose`.
- Never put two different source URLs in one chunk.

Chunk metadata is required for citation. A chunk without a source URL is not embedded.

### 9.2 Retrieval

- Embedding model for queries is the same model used at ingestion. Both values come from one config field.
- Vector database for queries is the same Chroma collection written at ingestion.
- Default top-k is 4. This value lives in config.
- A similarity floor lives in config. If no chunk clears it, the assistant does not invent an answer; it says the fact is not in the stored sources and cites the closest in-scope page.

### 9.3 Generation and routing

Before retrieval, a short classifier (same LLM, or a deterministic keyword check plus the LLM when unclear) labels the turn as one of:

- `fact` — retrieve and answer under the answer contract
- `advice` — refuse; cite one educational allowlist URL; do not retrieve scheme performance
- `performance` — refuse to compute or compare; cite the official factsheet allowlist URL or the scheme page
- `pii` — refuse; do not persist the user text; cite the facts-only disclaimer path or an educational URL that contains no request to share identifiers

The system instruction tells the model: use only the supplied chunks; if the fact is absent, say so; maximum three sentences; one citation; no advice; no computed returns.

## 10. Configuration

Embedding model, vector store, and LLM provider are settings, not hardcoded call sites.

`.env` holds secrets and the selected model id only:

- `GROQ_API_KEY` when the provider is Groq
- `LLM_MODEL` — model id passed to the provider. The problem statement names `qwen/qwen3.8-27b` as the Groq model to put in this variable. The app reads the variable; it does not hardcode that string.
- Keys for other providers only if that provider is selected: Gemini, OpenAI, Anthropic, Mistral

`config.yaml` (or equivalent) holds non-secret settings:

- `seed_urls` — the five pages
- `allowlist_urls` — educational and factsheet links, each tagged `education` or `factsheet` and optionally tied to a scheme
- `embedding_model` — default `sentence-transformers/all-MiniLM-L6-v2`
- `vector_store` — `chroma`
- `chroma_persist_dir`
- `chroma_collection`
- `chunk_target_tokens`, `chunk_overlap_tokens`
- `top_k`, `similarity_floor`
- `llm_provider` — one of `groq`, `gemini`, `openai`, `anthropic`, `mistral`. Default `groq`
- Paths for raw, chunks, embeddings, and traces

Changing provider or embedding model is a config edit plus a re-index when the embedding model changes. Query embeddings always match the model that built the collection.

## 11. Safety and compliance

- Public sources only. No authenticated Groww session, no backend captures, no third-party blogs.
- No PII ingestion. Input that matches PAN, Aadhaar, account-number, OTP, email, or phone patterns is dropped before logging.
- Traces store the question only after PII stripping. If stripping would leave the question empty, store a redaction marker instead of the original text.
- No performance claims in copy, prompts, or sample Q&A.
- Disclaimer used in the UI, README, and sample file: **Facts-only. No investment advice.**

## 12. Deliverables

| Deliverable | Contents |
| --- | --- |
| Working prototype | Runnable app, or a demo video of three minutes or less if it is not hosted |
| Source list | CSV or Markdown of the 15–25 URLs: five seed pages plus the allowlist |
| README | Setup, environment variables, how to run each pipeline stage, scope (HDFC AMC and the four schemes), and known limits |
| Sample Q&A | 5–10 queries with the assistant’s answers and links, covering both facts and at least one refusal |
| Disclaimer snippet | The exact UI string: Facts-only. No investment advice. |

## 13. Acceptance criteria

1. Ingestion fetches only the five seed URLs and writes a raw artifact per URL.
2. Chunk files exist, and every chunk has a source URL from the seed list.
3. Embeddings use `sentence-transformers/all-MiniLM-L6-v2` unless config overrides it.
4. Vectors live in ChromaDB at the configured path and collection.
5. A fact question about expense ratio, exit load, minimum SIP, lock-in, riskometer, or benchmark returns that fact only when the chunk contains it, with one seed URL.
6. “How do I download a capital-gains statement?” is answered only from stored text, with one citation.
7. “Should I buy this fund?” is refused, stays within three sentences, and includes one allowlisted educational link.
8. A returns or comparison question does not calculate a number and points at a factsheet or scheme page.
9. A question containing an email or PAN is not written to the trace.
10. The UI shows the welcome line, three example questions, and “Facts-only. No investment advice.”
11. Every answer ends with `Last updated from sources:` and the ingestion date.
12. Switching `llm_provider` in config changes which client is called without a code edit. The model id comes from `LLM_MODEL`.

## 14. Known limits

- Coverage is one AMC and four schemes, plus the AMC overview page.
- Facts go stale until the load stage is run again. The “last updated” line is that run’s date.
- Groww page markup can change and break section detection; the prose fallback still indexes the page, with weaker fact boundaries.
- The assistant cannot see the investor’s own holdings or statements. Download answers describe the public steps only.
- Small corpus and a small embedding model will miss paraphrases that do not resemble the page text. The miss path is a citation plus “not in the stored sources,” not a guessed fact.
- The named Groq model id must be valid for the account’s Groq catalog. If `qwen/qwen3.8-27b` is rejected, set `LLM_MODEL` to a Qwen model the key can call. Do not silently swap providers.

## 15. Success check for the demo

A reviewer can open the stage folders in order, ask one in-scope fact question and one advice question, and see a three-sentence answer with a single official link in both cases.
