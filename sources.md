# Source list (23 URLs)

The assistant uses two distinct source sets. **Only the five seed pages are fetched and indexed.** The 18 allowlist entries are hand-maintained, never crawled, and are used only for citations on refusal paths. All URLs were verified with an HTTP 200 probe on **2026-11-24**.

Total: 5 seeds + 18 allowlist = **23 URLs** (the required 15–25 range).

## Crawled corpus — the five seed pages

These are the only pages retrieved from. No link found on them is ever followed. Together they produce `data/chunks/chunks.jsonl`.

| # | URL | Page name |
| --- | --- | --- |
| 1 | https://groww.in/mutual-funds/amc/hdfc-mutual-funds | HDFC Mutual Fund |
| 2 | https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth | HDFC Large Cap Fund Direct Growth |
| 3 | https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth | HDFC Flexi Cap Direct Plan Growth |
| 4 | https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth | HDFC ELSS Tax Saver Fund Direct Plan Growth |
| 5 | https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth | HDFC Mid Cap Fund Direct Growth |

> Note: seed #3 has the slug `hdfc-equity-fund-direct-growth`, but Groww renders it as **HDFC Flexi Cap Direct Plan Growth**. `pipeline/load.py` pins this canonical name.

## Allowlist — education links (14)

Used as the single citation for `advice` and `pii` refusals. The first entry is the default education link.

| # | URL | Title |
| --- | --- | --- |
| 6 | https://www.sebi.gov.in/ | SEBI investor education |
| 7 | https://www.amfiindia.com/ | AMFI investor education |
| 8 | https://investor.sebi.gov.in/ | SEBI investor education portal |
| 9 | https://investor.sebi.gov.in/Investor-charter.html | SEBI investor charter |
| 10 | https://investor.sebi.gov.in/Investor-support.html | SEBI investor support |
| 11 | https://investor.sebi.gov.in/due_diligence.html | SEBI due diligence guidance |
| 12 | https://investor.sebi.gov.in/cautiontoinvestor.html | SEBI investor cautions |
| 13 | https://investor.sebi.gov.in/smartinvestor.html | SEBI smart investor |
| 14 | https://investor.sebi.gov.in/moneymatters.html | SEBI money matters |
| 15 | https://investor.sebi.gov.in/inv_aware_edu_videos.html | SEBI investor education videos |
| 16 | https://investor.sebi.gov.in/secure_ur_inv_account.html | SEBI secure your investment account |
| 17 | https://www.amfiindia.com/mutual-fund | AMFI mutual fund basics |
| 18 | https://www.amfiindia.com/net-asset-value | AMFI NAV information |
| 19 | https://www.mutualfundssahihai.com/en | Mutual Funds Sahi Hai investor education |

## Allowlist — scheme factsheets (4)

Used as the single citation for `performance` refusals when the question names that scheme. If no scheme-specific factsheet is configured, the scheme's own seed page is used instead.

| # | URL | Bound scheme |
| --- | --- | --- |
| 20 | https://files.hdfcfund.com/s3fs-public/Others/2026-05/Fund%20Facts%20-%20HDFC%20Large%20Cap%20Fund_April%2026.pdf | HDFC Large Cap Fund Direct Growth |
| 21 | https://files.hdfcfund.com/s3fs-public/Others/2026-09/Fund%20Facts%20-%20HDFC%20Flexi%20Cap%20Fund_September%2026_0.pdf | HDFC Flexi Cap Direct Plan Growth |
| 22 | https://files.hdfcfund.com/s3fs-public/Others/2026-09/Fund%20Facts%20-%20HDFC%20Mid-Cap%20Fund_August%2026.pdf | HDFC Mid Cap Fund Direct Growth |
| 23 | https://files.hdfcfund.com/s3fs-public/Others/2026-10/Fund%20Facts%20-%20HDFC%20ELSS%20-%20Tax%20Saver%20Fund.pdf | HDFC ELSS Tax Saver Fund Direct Plan Growth |

The `www.hdfcfund.com` HTML pages return HTTP 403 to automated clients from this environment; the `files.hdfcfund.com` PDFs above are the official factsheet files and return 200. They were found via the official HDFC factsheet index at https://www.hdfcfund.com/mutual-funds/factsheets.

## Citation rules

Every response has exactly one citation, chosen from the set above:

| Route | Citation |
| --- | --- |
| `fact` | The `source_url` of the supporting chunk (always one of the five seeds) |
| `advice` / `pii` | First education entry (SEBI) |
| `performance` | The named scheme's factsheet, else that scheme's seed page |
| miss | The closest seed page — the named scheme's page, else the AMC page |

Unknown URLs are rejected by `app/models.py` and `generation/contract.py`; the model cannot invent a link.
