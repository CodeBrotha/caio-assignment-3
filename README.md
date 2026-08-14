# Company Data Enrichment Agent

Reads a CSV of company names and augments it with each company's **head
office address**, **main phone number**, and **official website**, looked up
live via the Claude API's web search tool. Every fact is cross-checked
before being written out, to catch hallucinations.

## How it works

For each company, the script:

1. **Research pass A** — asks Claude to find the HQ address, phone, and
   website using live web search, citing the source URL for each fact. If it
   can't find something, it's told to return `null` rather than guess.

2. **Research pass B** — asks a *fresh* Claude call to do the same research
   completely independently (it never sees pass A's answer), as a blind
   second opinion.

3. **Cross-check** — the script programmatically compares A vs. B for each
   field (normalizing phone numbers, website domains, and fuzzy-matching
   addresses):
   - Both agree → marked `verified`
   - Only one found a value → marked `single_source`
   - Both found *different* values → a **third, tie-breaking** Claude call
     does additional research to try to resolve the conflict; if it can't,
     the field is left blank and flagged `conflict_unresolved`
   - Neither found anything → `not_found`

   **Phone numbers get one extra layer of handling.** Companies routinely
   publish several legitimate numbers (a corporate HQ switchboard, a consumer
   customer-service line, investor relations, etc). If the two passes report
   different numbers, the script first checks whether that's because they
   found different *kinds* of number (`phone_type`: `corporate_hq` /
   `customer_service` / `other`) rather than one of them being wrong. If so,
   it's not treated as a hallucination conflict — it reports the
   `corporate_hq` number (preferring the head-office line over a support
   line) and marks it `verified_multiple_numbers`, noting the other number in
   case it's useful to you too. A tiebreak call is only triggered when the
   numbers differ *and* the type doesn't explain why.
   
4. Every row gets an `overall_confidence` of `verified`, `partial`,
   `not_found`, or `needs_review`, so you can filter the output and manually
   check anything not fully verified.

This won't catch every possible error (both passes could in theory make the
same mistake), but it substantially reduces single-pass hallucination risk
and — importantly — surfaces disagreement instead of silently picking one
answer.

## Setup

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...   # your own API key
```

## Usage

```bash
python enrich_companies.py --input companies.csv --output companies_enriched.csv
```

A sample input file (`sample_companies.csv`) is included to try it out:

```bash
python enrich_companies.py --input sample_companies.csv --output sample_enriched.csv --verbose
```

### Useful options

| Flag | Purpose |
|---|---|
| `--name-column` | Column holding company names (default `company_name`) |
| `--delay` | Seconds to pause between companies, default `1.0` (be polite to rate limits) |
| `--resume` | Skip companies already written to `--output` — safe to re-run after an interruption |
| `--no-conflict-resolution` | Skip the extra tie-breaking call; conflicts are just flagged instead |
| `--verbose` | Print progress/debug logging |

The output is written **incrementally, row by row**, so if the script is
interrupted partway through a large file you can rerun it with `--resume`
and it will pick up where it left off (no repeated API charges for
already-completed companies).

## Output columns

`company_name, head_office_address, address_confidence,
address_source, phone_number, phone_type, phone_confidence, phone_source,
website, website_confidence, website_source, overall_confidence, notes`

`phone_type` is one of `corporate_hq`, `customer_service`, `other`, or blank
if not found.

`*_confidence` values: `verified`, `verified_multiple_numbers` (phone only —
see above), `single_source`, `conflict_resolved`, `conflict_unresolved`,
`not_found`.

## Cost & rate limits

Each company costs **2 API calls** normally, and up to **5** if fields
conflict and need tie-breaking (each call may itself run several web
searches internally, which also incurs web search costs). For a large list,
budget accordingly and consider running a small batch first. See
[Claude API pricing](https://docs.claude.com/en/docs/about-claude/pricing)
for current rates, and the
[web search tool docs](https://docs.claude.com/en/docs/agents-and-tools/tool-use/web-search-tool)
for search-specific pricing.

## Limitations

- Web search quality varies by company size/region — very small or private
  companies may have thin or no online presence, resulting in `not_found`.
- The model is instructed not to guess, but instructions reduce, not
  eliminate, model error. Treat `needs_review` rows as requiring a human
  look, and spot-check even `verified` rows for anything business-critical.
- This is a synchronous, single-process script intended for batches of up
  to a few hundred to low thousands of companies. For very large lists,
  consider parallelizing calls (with appropriate rate-limit backoff) or
  using the [Batches API](https://docs.claude.com/en/docs/build-with-claude/batch-processing).
