#!/usr/bin/env python3
"""
enrich_companies.py

Reads a CSV of company names, looks up each company's head office address,
phone number, and website using the Claude API (with the built-in web_search
tool), cross-checks every fact with a second independent research pass to
guard against hallucination, and writes an augmented CSV.

Usage:
    export ANTHROPIC_API_KEY=sk-ant-...
    python enrich_companies.py --input companies.csv --output companies_enriched.csv

See README.md for full documentation.
"""

import argparse
import csv
import difflib
import json
import logging
import os
import re
import sys
import time
from dataclasses import dataclass, field
from typing import Optional

import anthropic

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODEL = "claude-sonnet-5"
WEB_SEARCH_TOOL = {"type": "web_search_20260318", "name": "web_search", "max_uses": 6}
MAX_TOKENS = 2000

RESEARCH_SCHEMA_NOTE = (
    '{"head_office_address": string|null, "phone_number": string|null, '
    '"phone_type": "corporate_hq"|"customer_service"|"other"|null, '
    '"website": string|null, '
    '"sources": {"head_office_address": string|null, "phone_number": string|null, '
    '"website": string|null}, "notes": string}'
)

RESEARCH_SYSTEM_PROMPT = f"""You are a careful corporate research analyst.

Use the web_search tool to find CURRENT, VERIFIABLE information about the
company you are given. You must find, if possible:

- head_office_address: the full street address of the company's global or
  primary head office / headquarters
- phone_number: the main published phone number for that head office
- phone_type: what kind of number phone_number actually is. Companies often
  publish several numbers that serve different purposes (a general corporate
  HQ switchboard vs. a consumer customer-service / warranty / support line vs.
  something else like investor relations or press). Classify phone_number as
  exactly one of: "corporate_hq" (reaches the head office / corporate
  switchboard), "customer_service" (a consumer-facing support/help line), or
  "other" (anything else, e.g. investor relations, press, a specific regional
  office). Prefer to report a "corporate_hq" number if you can find one; only
  fall back to reporting a "customer_service" number if that is the only
  number you can find.
- website: the company's official website (canonical domain, e.g. https://example.com)

Rules (follow strictly):
1. Only report a fact if you actually saw it stated on a real page returned by
   web_search. Prefer the company's own official website, then stock exchange
   filings, then reputable business directories (e.g. LinkedIn, Crunchbase,
   Bloomberg, D&B). Do not rely on memory alone.
2. If you cannot find a fact with reasonable confidence, set that field to null.
   Never guess, infer, or fabricate an address, phone number, or URL.
3. If several offices are listed, use the head office / global HQ, not a
   regional or branch office, unless that is the only one you can find.
4. For "sources", give the URL you actually used to confirm each field
   (null if that field is null).
5. Respond with ONLY valid JSON and nothing else (no markdown fences, no
   commentary before or after). Match exactly this schema:
{RESEARCH_SCHEMA_NOTE}
"""

VERIFY_SYSTEM_PROMPT = f"""You are an independent fact-checker performing a
BLIND second opinion. You have not seen any other analyst's findings and must
not assume what they concluded.

Research the company you are given from scratch using the web_search tool and
report what you find, following exactly the same rules as below:

1. Only report a fact you actually saw on a real page returned by web_search.
   Prefer the company's own official website, then filings, then reputable
   business directories.
2. If you cannot find a fact confidently, set it to null. Never guess.
3. Use the head office / global HQ if multiple locations exist.
4. For phone_number, also classify phone_type as exactly one of:
   "corporate_hq" (head office / corporate switchboard), "customer_service"
   (consumer support/help line), or "other" (investor relations, press, a
   specific regional office, etc). Prefer to report a "corporate_hq" number
   if you can find one.
5. Cite the source URL you used for each field.
6. Respond with ONLY valid JSON, matching exactly this schema:
{RESEARCH_SCHEMA_NOTE}
"""

TIEBREAK_SYSTEM_PROMPT = """Two analysts researched the same company
independently and disagree on some fields. Use the web_search tool to do your
own additional research and determine which value (if either) is correct.

If the field in question is phone_number: keep in mind that companies often
have multiple legitimate numbers for different purposes (corporate HQ
switchboard vs. customer service vs. other). A disagreement may mean one
analyst found a "corporate_hq" number and the other found a
"customer_service" number -- both can be correct simultaneously. In that
case, prefer resolving to a "corporate_hq" number if one exists, and say so
in resolved_type.

Respond with ONLY valid JSON matching exactly this schema:
{"resolved_value": string|null, "resolved_type": "corporate_hq"|"customer_service"|"other"|null,
 "resolution_confidence": "high"|"low",
 "source": string|null, "explanation": string}

If you cannot confidently resolve the conflict, set resolved_value to null and
resolution_confidence to "low". resolved_type only applies to phone_number
tiebreaks; leave it null for other fields."""


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class FieldResult:
    value: Optional[str] = None
    confidence: str = "not_found"  # verified | single_source | conflict_resolved | conflict_unresolved |
                                    # verified_multiple_numbers | not_found
    source: Optional[str] = None
    note: str = ""
    phone_type: Optional[str] = None  # only populated for the phone field: corporate_hq | customer_service | other


@dataclass
class CompanyRecord:
    company_name: str
    address: FieldResult = field(default_factory=FieldResult)
    phone: FieldResult = field(default_factory=FieldResult)
    website: FieldResult = field(default_factory=FieldResult)
    overall_confidence: str = "not_found"
    notes: str = ""


CSV_FIELDS = [
    "company_name",
    "head_office_address",
    "address_confidence",
    "address_source",
    "phone_number",
    "phone_type",
    "phone_confidence",
    "phone_source",
    "website",
    "website_confidence",
    "website_source",
    "overall_confidence",
    "notes",
]


def record_to_row(rec: CompanyRecord) -> dict:
    return {
        "company_name": rec.company_name,
        "head_office_address": rec.address.value or "",
        "address_confidence": rec.address.confidence,
        "address_source": rec.address.source or "",
        "phone_number": rec.phone.value or "",
        "phone_type": rec.phone.phone_type or "",
        "phone_confidence": rec.phone.confidence,
        "phone_source": rec.phone.source or "",
        "website": rec.website.value or "",
        "website_confidence": rec.website.confidence,
        "website_source": rec.website.source or "",
        "overall_confidence": rec.overall_confidence,
        "notes": rec.notes,
    }


# ---------------------------------------------------------------------------
# Claude API helpers
# ---------------------------------------------------------------------------

def call_claude(client: anthropic.Anthropic, system_prompt: str, user_prompt: str,
                 max_retries: int = 4) -> str:
    """Call Claude with the web_search tool and return the concatenated text
    of the final response (tool-use/tool-result blocks are handled
    automatically by the API in a single call since Claude keeps searching
    internally until it produces its final text turn)."""
    delay = 2.0
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = client.messages.create(
                model=MODEL,
                max_tokens=MAX_TOKENS,
                system=system_prompt,
                tools=[WEB_SEARCH_TOOL],
                messages=[{"role": "user", "content": user_prompt}],
            )
            text_parts = [b.text for b in resp.content if b.type == "text"]
            return "\n".join(text_parts).strip()
        except (anthropic.RateLimitError, anthropic.APIStatusError, anthropic.APIConnectionError) as e:
            last_err = e
            logging.warning("API error (attempt %d/%d): %s", attempt, max_retries, e)
            time.sleep(delay)
            delay *= 2
    raise RuntimeError(f"Claude API call failed after {max_retries} attempts: {last_err}")


def extract_json(text: str) -> Optional[dict]:
    """Best-effort extraction of a JSON object from a model response, even if
    it added stray text or markdown fences around it."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = text[start:end + 1]
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            return None
    return None


# ---------------------------------------------------------------------------
# Normalization / comparison helpers (used for the hallucination check)
# ---------------------------------------------------------------------------

def normalize_phone(phone: Optional[str]) -> Optional[str]:
    if not phone:
        return None
    digits = re.sub(r"\D", "", phone)
    return digits[-9:] if len(digits) >= 9 else digits or None


def normalize_domain(url: Optional[str]) -> Optional[str]:
    if not url:
        return None
    d = url.strip().lower()
    d = re.sub(r"^https?://", "", d)
    d = re.sub(r"^www\.", "", d)
    d = d.split("/")[0]
    return d or None


def normalize_address(addr: Optional[str]) -> Optional[str]:
    if not addr:
        return None
    a = addr.lower()
    a = re.sub(r"[^a-z0-9]+", " ", a)
    return " ".join(a.split())


def similar(a: Optional[str], b: Optional[str], threshold: float) -> bool:
    if not a or not b:
        return False
    return difflib.SequenceMatcher(None, a, b).ratio() >= threshold


# ---------------------------------------------------------------------------
# Core lookup + hallucination check for one company
# ---------------------------------------------------------------------------

def research_company(client: anthropic.Anthropic, company_name: str,
                      system_prompt: str) -> dict:
    prompt = f"Company: {company_name}"
    raw = call_claude(client, system_prompt, prompt)
    data = extract_json(raw)
    if data is None:
        logging.warning("Could not parse JSON for %s; raw response: %.300s", company_name, raw)
        data = {"head_office_address": None, "phone_number": None, "website": None,
                 "sources": {}, "notes": "parse_error"}
    return data


def tiebreak_field(client: anthropic.Anthropic, company_name: str, field_name: str,
                    value_a: Optional[str], value_b: Optional[str],
                    type_a: Optional[str] = None, type_b: Optional[str] = None) -> FieldResult:
    prompt = (
        f"Company: {company_name}\n"
        f"Field in question: {field_name}\n"
        f"Analyst A found: {value_a!r}" + (f" (type: {type_a})" if type_a else "") + "\n"
        f"Analyst B found: {value_b!r}" + (f" (type: {type_b})" if type_b else "") + "\n"
        "Determine the correct value."
    )
    raw = call_claude(client, TIEBREAK_SYSTEM_PROMPT, prompt)
    data = extract_json(raw) or {}
    resolved = data.get("resolved_value")
    resolved_type = data.get("resolved_type")
    conf = data.get("resolution_confidence", "low")
    if resolved and conf == "high":
        return FieldResult(value=resolved, confidence="conflict_resolved",
                            source=data.get("source"), note=data.get("explanation", ""),
                            phone_type=resolved_type)
    return FieldResult(value=None, confidence="conflict_unresolved",
                        source=None, note=data.get("explanation", "Unresolved conflict between two independent lookups."),
                        phone_type=None)


def build_phone_result(val_a, type_a, src_a, val_b, type_b, src_b) -> FieldResult:
    """Phone numbers get special handling because companies legitimately
    publish multiple numbers for different purposes (HQ switchboard vs.
    customer service, etc). A mismatch in the raw number is not automatically
    a hallucination -- it may just mean the two analysts found different,
    both-correct numbers. We only treat it as a genuine conflict needing a
    tiebreak when the numbers differ AND we can't explain the difference by
    differing phone_type."""
    if val_a is None and val_b is None:
        return FieldResult(value=None, confidence="not_found", source=None, phone_type=None)
    if val_a is not None and val_b is None:
        return FieldResult(value=val_a, confidence="single_source", source=src_a, phone_type=type_a,
                            note="Only one of two independent lookups found this value.")
    if val_a is None and val_b is not None:
        return FieldResult(value=val_b, confidence="single_source", source=src_b, phone_type=type_b,
                            note="Only one of two independent lookups found this value.")

    numbers_match = normalize_phone(val_a) == normalize_phone(val_b) and normalize_phone(val_a) is not None

    if numbers_match:
        # Same number, possibly disagreeing on type -- not a real conflict.
        resolved_type = type_a or type_b
        if type_a and type_b and type_a != type_b:
            note = f"Both lookups found the same number but classified its type differently ({type_a} vs {type_b})."
        else:
            note = "Confirmed by two independent lookups."
        return FieldResult(value=val_a, confidence="verified", source=src_a or src_b,
                            phone_type=resolved_type, note=note)

    # Numbers differ. If the types differ (e.g. one corporate_hq, one
    # customer_service), both are likely legitimate -- prefer the
    # corporate_hq one rather than flagging a false conflict.
    if type_a and type_b and type_a != type_b:
        if type_a == "corporate_hq":
            chosen_val, chosen_src, chosen_type, other_val = val_a, src_a, type_a, val_b
        elif type_b == "corporate_hq":
            chosen_val, chosen_src, chosen_type, other_val = val_b, src_b, type_b, val_a
        else:
            # Neither is explicitly the HQ switchboard -- keep A but flag both.
            chosen_val, chosen_src, chosen_type, other_val = val_a, src_a, type_a, val_b
        return FieldResult(
            value=chosen_val, confidence="verified_multiple_numbers", source=chosen_src, phone_type=chosen_type,
            note=(f"Two different, both-legitimate numbers found ({val_a!r} [{type_a}] vs. "
                  f"{val_b!r} [{type_b}]). Reporting the {chosen_type} number; "
                  f"the other ({other_val!r}) may still be useful depending on your purpose."),
        )

    # Same (or unknown) type but different numbers -- genuine conflict.
    return FieldResult(value=None, confidence="conflict", source=None, phone_type=None,
                        note=f"Conflict: analyst A said {val_a!r} ({type_a}), analyst B said {val_b!r} ({type_b}).")


def build_field_result(name_a, val_a, src_a, val_b, src_b, comparator) -> FieldResult:
    if val_a is None and val_b is None:
        return FieldResult(value=None, confidence="not_found", source=None)
    if val_a is not None and val_b is None:
        return FieldResult(value=val_a, confidence="single_source", source=src_a,
                            note="Only one of two independent lookups found this value.")
    if val_a is None and val_b is not None:
        return FieldResult(value=val_b, confidence="single_source", source=src_b,
                            note="Only one of two independent lookups found this value.")
    # both found something -- compare
    if comparator(val_a, val_b):
        return FieldResult(value=val_a, confidence="verified", source=src_a or src_b,
                            note="Confirmed by two independent lookups.")
    return FieldResult(value=None, confidence="conflict", source=None,
                        note=f"Conflict: analyst A said {val_a!r}, analyst B said {val_b!r}.")


def enrich_one_company(client: anthropic.Anthropic, company_name: str,
                        resolve_conflicts: bool = True) -> CompanyRecord:
    rec = CompanyRecord(company_name=company_name)

    a = research_company(client, company_name, RESEARCH_SYSTEM_PROMPT)
    b = research_company(client, company_name, VERIFY_SYSTEM_PROMPT)

    a_sources = a.get("sources") or {}
    b_sources = b.get("sources") or {}

    addr_result = build_field_result(
        "head_office_address", a.get("head_office_address"), a_sources.get("head_office_address"),
        b.get("head_office_address"), b_sources.get("head_office_address"),
        comparator=lambda x, y: similar(normalize_address(x), normalize_address(y), 0.55),
    )
    phone_result = build_phone_result(
        a.get("phone_number"), a.get("phone_type"), a_sources.get("phone_number"),
        b.get("phone_number"), b.get("phone_type"), b_sources.get("phone_number"),
    )
    website_result = build_field_result(
        "website", a.get("website"), a_sources.get("website"),
        b.get("website"), b_sources.get("website"),
        comparator=lambda x, y: normalize_domain(x) == normalize_domain(y) and normalize_domain(x) is not None,
    )

    # For genuine conflicts, spend one extra call to try to resolve each field.
    if resolve_conflicts:
        if addr_result.confidence == "conflict":
            addr_result = tiebreak_field(client, company_name, "head_office_address",
                                          a.get("head_office_address"), b.get("head_office_address"))
        if phone_result.confidence == "conflict":
            phone_result = tiebreak_field(client, company_name, "phone_number",
                                           a.get("phone_number"), b.get("phone_number"),
                                           type_a=a.get("phone_type"), type_b=b.get("phone_type"))
        if website_result.confidence == "conflict":
            website_result = tiebreak_field(client, company_name, "website",
                                             a.get("website"), b.get("website"))

    rec.address = addr_result
    rec.phone = phone_result
    rec.website = website_result

    confidences = [addr_result.confidence, phone_result.confidence, website_result.confidence]
    if "conflict" in confidences or "conflict_unresolved" in confidences:
        rec.overall_confidence = "needs_review"
    elif all(c == "not_found" for c in confidences):
        rec.overall_confidence = "not_found"
    elif all(c in ("verified", "verified_multiple_numbers") for c in confidences):
        rec.overall_confidence = "verified"
    else:
        rec.overall_confidence = "partial"

    notes_bits = [f"{n}: {r.note}" for n, r in
                  (("address", addr_result), ("phone", phone_result), ("website", website_result)) if r.note]
    rec.notes = " | ".join(notes_bits)
    return rec


# ---------------------------------------------------------------------------
# CSV driving loop with resume support
# ---------------------------------------------------------------------------

def load_already_done(output_path: str) -> set:
    done = set()
    if os.path.exists(output_path):
        with open(output_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                done.add(row["company_name"])
    return done


def main():
    parser = argparse.ArgumentParser(description="Augment a CSV of company names with HQ address, phone, and website.")
    parser.add_argument("--input", required=True, help="Path to input CSV.")
    parser.add_argument("--output", required=True, help="Path to output CSV (created/appended).")
    parser.add_argument("--name-column", default="company_name", help="Column in the input CSV containing company names.")
    parser.add_argument("--delay", type=float, default=1.0, help="Seconds to wait between companies (rate limiting).")
    parser.add_argument("--no-conflict-resolution", action="store_true",
                         help="Skip the extra tiebreak call and just mark conflicts as needs_review.")
    parser.add_argument("--resume", action="store_true",
                         help="Skip companies already present in the output CSV.")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                         format="%(asctime)s %(levelname)s %(message)s")

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        sys.exit("ERROR: set the ANTHROPIC_API_KEY environment variable first.")
    client = anthropic.Anthropic(api_key=api_key)

    with open(args.input, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if args.name_column not in reader.fieldnames:
            sys.exit(f"ERROR: column '{args.name_column}' not found in input CSV. "
                      f"Available columns: {reader.fieldnames}")
        rows = list(reader)

    already_done = load_already_done(args.output) if args.resume else set()
    write_header = not (args.resume and os.path.exists(args.output))

    mode = "a" if (args.resume and os.path.exists(args.output)) else "w"
    with open(args.output, mode, newline="", encoding="utf-8") as out_f:
        writer = csv.DictWriter(out_f, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()

        total = len(rows)
        for i, row in enumerate(rows, start=1):
            company_name = (row.get(args.name_column) or "").strip()
            if not company_name:
                continue
            if company_name in already_done:
                logging.info("[%d/%d] skipping already-processed: %s", i, total, company_name)
                continue

            print(f"[{i}/{total}] researching: {company_name} ...", flush=True)

            try:
                rec = enrich_one_company(client, company_name,
                                          resolve_conflicts=not args.no_conflict_resolution)
            except Exception as e:
                logging.error("Failed on %s: %s", company_name, e)
                rec = CompanyRecord(company_name=company_name,
                                     overall_confidence="error", notes=f"Lookup failed: {e}")

            writer.writerow(record_to_row(rec))
            out_f.flush()
            time.sleep(args.delay)

    print(f"Done. Output written to {args.output}")


if __name__ == "__main__":
    main()
