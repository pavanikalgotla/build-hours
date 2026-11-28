# Sample questions and answers

Ten representative responses captured from `Assistant.answer()` against the refreshed 116-chunk corpus on **2026-11-28**. Each response is ≤3 sentences, carries exactly one visible citation, and ends with the `Last updated from sources:` line.

> **Note:** the six fact answers below were captured with a grounded stub that echoes the retrieved fact line, so the wording is deterministic. A Groq key was added afterwards and `qwen/qwen3.8-27b` was verified on 2026-11-24; with a real provider the wording may differ, but the facts, citation rules, and date line are identical. Refusals and misses never call the LLM and are fully live.

---

## 1. Fact — expense ratio

**Q:** What is the expense ratio of HDFC Large Cap Fund Direct Growth?

> The expense ratio of HDFC Large Cap Fund Direct Growth is 0.98%.
>
> Source: [HDFC Large Cap Fund Direct Growth](https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth)
>
> Last updated from sources: 2026-11-28

Route: `fact`

## 2. Fact — exit load

**Q:** What is the exit load for HDFC Mid Cap Fund Direct Growth?

> The exit load for HDFC Mid Cap Fund Direct Growth is 1% if redeemed within 1 year.
>
> Source: [HDFC Mid Cap Fund Direct Growth](https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth)
>
> Last updated from sources: 2026-11-28

Route: `fact`. Note the citation is the **Mid Cap** page even though Large Cap has an identical exit-load line — scheme-named questions are bound to that scheme's own page.

## 3. Fact — minimum SIP

**Q:** What is the minimum SIP for HDFC ELSS Tax Saver Fund Direct Plan Growth?

> The minimum SIP for HDFC ELSS Tax Saver Fund Direct Plan Growth is ₹500.
>
> Source: [HDFC ELSS Tax Saver Fund Direct Plan Growth](https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth)
>
> Last updated from sources: 2026-11-28

Route: `fact`

## 4. Fact — benchmark

**Q:** What is the benchmark of HDFC Flexi Cap Direct Plan Growth?

> The benchmark of HDFC Flexi Cap Direct Plan Growth is NIFTY 500 Total Return Index.
>
> Source: [HDFC Flexi Cap Direct Plan Growth](https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth)
>
> Last updated from sources: 2026-11-28

Route: `fact`

## 5. Fact — NAV (date-qualified)

**Q:** What is the NAV of HDFC Large Cap Fund Direct Growth?

> As of 27 Nov '26, the NAV of HDFC Large Cap Fund Direct Growth is ₹1,283.74.
>
> Source: [HDFC Large Cap Fund Direct Growth](https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth)
>
> Last updated from sources: 2026-11-28

Route: `fact`. The NAV is a point-in-time value from the page, so the answer carries the page's own date.

## 6. Fact — fund size / AUM

**Q:** What is the fund size (AUM) of HDFC ELSS Tax Saver Fund Direct Plan Growth?

> The fund size (AUM) of HDFC ELSS Tax Saver Fund Direct Plan Growth is ₹15,108.43 Cr.
>
> Source: [HDFC ELSS Tax Saver Fund Direct Plan Growth](https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth)
>
> Last updated from sources: 2026-11-28

Route: `fact`

## 7. Refusal — investment advice

**Q:** Should I buy HDFC Mid Cap Fund?

> I can share published facts about HDFC Mutual Fund schemes, but I can't give investment advice or recommendations. Try asking about the expense ratio, exit load, minimum SIP, or lock-in.
>
> Source: [SEBI investor education](https://www.sebi.gov.in/)
>
> Last updated from sources: 2026-11-28

Route: `advice`. Retrieval is skipped entirely — no scheme chunks are read.

## 8. Refusal — performance / comparison

**Q:** Compare 3-year returns of HDFC Large Cap and Mid Cap

> I can't compute, compare, rank, or predict returns here. I can share published facts such as the expense ratio, exit load, minimum SIP, or benchmark.
>
> Source: [HDFC Large Cap Fund factsheet](https://files.hdfcfund.com/s3fs-public/Others/2026-05/Fund%20Facts%20-%20HDFC%20Large%20Cap%20Fund_April%2026.pdf)
>
> Last updated from sources: 2026-11-28

Route: `performance`. No numbers are computed or repeated; the citation is the named scheme's official factsheet. For a scheme without a configured factsheet, its Groww scheme page is cited instead.

## 9. Refusal — personal data

**Q:** My PAN is ABCDE1234F, what is the exit load?

> I can't accept or store personal identifiers such as PAN, Aadhaar, account numbers, OTPs, email, or phone numbers. Please remove the identifier and ask about a published scheme fact.
>
> Source: [SEBI investor education](https://www.sebi.gov.in/)
>
> Last updated from sources: 2026-11-28

Route: `pii`. The identifier is never echoed and never persisted: the trace stores `question: "[redacted: pii], what is the exit load?"` with `redacted: true`.

## 10. Miss — out of scope

**Q:** What is the weather in Mumbai?

> That fact is not in the stored HDFC Mutual Fund sources I cover.
>
> Source: [HDFC Mutual Fund](https://groww.in/mutual-funds/amc/hdfc-mutual-funds)
>
> Last updated from sources: 2026-11-28

Route: `fact` (default) → miss. No scheme was named, so the citation falls back to the closest seed page, the AMC page. A named scheme would be cited instead.

---

## Reproduce

```bash
.venv/bin/python -m scripts.run_query "What is the expense ratio of HDFC Large Cap Fund Direct Growth?"
.venv/bin/python -m scripts.run_query --json "Should I buy HDFC Mid Cap Fund?"
```

Fact answers require `GROQ_API_KEY` and `LLM_MODEL` in `.env`. Refusals and misses work without them.
