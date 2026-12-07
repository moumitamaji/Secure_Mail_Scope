"""Collect public email-security DNS features for a reproducible domain sample.

The script uses StackScan's public CC BY 4.0 CSV as a domain/organisation
reference list, then performs fresh DNS-over-HTTPS TXT and MX lookups using
Google Public DNS. It does not send email, authenticate to domains, or modify DNS.

Example (small test run):
    python scripts/collect_dns.py --limit 25

Larger run after validating the test output:
    python scripts/collect_dns.py --limit 500
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
SOURCE_URL = (
    "https://huggingface.co/datasets/stackscan/email-authentication/"
    "resolve/main/Email-Authentication.csv"
)
DNS_URL = "https://dns.google/resolve"
USER_AGENT = "SecureMailScope-StudentResearch/1.0 (public DNS measurement)"

DNS_TYPE_TXT = 16
DNS_TYPE_MX = 15
RCODE_NAMES = {0: "NOERROR", 1: "FORMERR", 2: "SERVFAIL", 3: "NXDOMAIN", 4: "NOTIMP", 5: "REFUSED"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def download_source_csv(path: Path, force: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0 and not force:
        print(f"Using existing source file: {path}")
        return

    print("Downloading the public StackScan reference CSV...")
    try:
        response = requests.get(SOURCE_URL, timeout=60, headers={"User-Agent": USER_AGENT})
        response.raise_for_status()
        path.write_bytes(response.content)
    except requests.RequestException as exc:
        raise RuntimeError(f"Could not download source CSV: {exc}") from exc
    print(f"Saved source CSV ({path.stat().st_size:,} bytes): {path}")


def clean_domain(value: Any) -> str:
    """Return a lower-case hostname without scheme, path, or trailing dot."""
    if pd.isna(value):
        return ""
    domain = str(value).strip().lower()
    domain = re.sub(r"^https?://", "", domain)
    domain = domain.split("/", 1)[0].split(":", 1)[0].strip(".")
    if domain.startswith("www."):
        domain = domain[4:]
    return domain


def query_dns(session: requests.Session, name: str, rrtype: int, delay: float) -> dict[str, Any]:
    """Query one DNS record type; preserve DNS outcomes separately from failures."""
    params = {"name": name, "type": rrtype}
    last_error = None
    for attempt in range(3):
        try:
            response = session.get(DNS_URL, params=params, timeout=15)
            if response.status_code == 429 or response.status_code >= 500:
                last_error = f"HTTP {response.status_code}"
                time.sleep(1.0 * (attempt + 1))
                continue
            response.raise_for_status()
            payload = response.json()
            status = payload.get("Status")
            answers = payload.get("Answer", []) or []
            matching = [a for a in answers if a.get("type") == rrtype]
            data = [str(a.get("data", "")) for a in matching if a.get("data")]
            if status == 0:
                outcome = "answer" if data else "no_answer"
            elif status == 3:
                outcome = "nxdomain"
            else:
                outcome = "dns_error"
            time.sleep(delay)
            return {
                "query_name": name,
                "rrtype": rrtype,
                "outcome": outcome,
                "dns_status": status,
                "dns_status_text": RCODE_NAMES.get(status, f"RCODE_{status}"),
                "answers": data,
                "http_status": response.status_code,
            }
        except (requests.RequestException, ValueError) as exc:
            last_error = str(exc)
            time.sleep(1.0 * (attempt + 1))

    time.sleep(delay)
    return {
        "query_name": name,
        "rrtype": rrtype,
        "outcome": "query_error",
        "dns_status": None,
        "dns_status_text": "QUERY_ERROR",
        "answers": [],
        "http_status": None,
        "error": last_error or "Unknown query failure",
    }


def normalise_txt(txt: str) -> str:
    """Remove presentation quotes from DNS TXT RDATA without changing content."""
    value = str(txt).strip()
    # Adjacent quoted character strings in a TXT RDATA are concatenated.
    value = re.sub(r'"\s+"', "", value)
    return value.replace('"', "").strip()


def find_prefixed(records: list[str], prefix: str) -> list[str]:
    p = prefix.lower()
    return [normalise_txt(r) for r in records if normalise_txt(r).lower().startswith(p)]


def parse_spf(records: list[str]) -> dict[str, Any]:
    spf_records = find_prefixed(records, "v=spf1")
    result: dict[str, Any] = {
        "spf_record_count": len(spf_records),
        "spf_present": int(bool(spf_records)),
        "spf_multiple_records": int(len(spf_records) > 1),
        "spf_all_qualifier": "missing",
        "spf_include_count": 0,
        "spf_redirect_present": 0,
        "spf_a_count": 0,
        "spf_mx_count": 0,
        "spf_ip4_count": 0,
        "spf_ip6_count": 0,
        "spf_exists_count": 0,
        "spf_ptr_count": 0,
        "spf_dns_lookup_terms_direct": 0,
    }
    if not spf_records:
        return result

    # Multiple SPF records are retained in raw data; parse the first but flag the issue.
    tokens = spf_records[0].split()[1:]
    for token in tokens:
        lower = token.lower()
        if lower in {"-all", "~all", "?all", "+all", "all"}:
            result["spf_all_qualifier"] = "+all" if lower == "all" else lower
        elif lower.startswith("include:"):
            result["spf_include_count"] += 1
        elif lower.startswith("redirect="):
            result["spf_redirect_present"] = 1
        elif re.match(r"^[+?~-]?a(?::|/|$)", lower):
            result["spf_a_count"] += 1
        elif re.match(r"^[+?~-]?mx(?::|/|$)", lower):
            result["spf_mx_count"] += 1
        elif re.match(r"^[+?~-]?ip4:", lower):
            result["spf_ip4_count"] += 1
        elif re.match(r"^[+?~-]?ip6:", lower):
            result["spf_ip6_count"] += 1
        elif lower.startswith("exists:") or lower.startswith("+exists:") or lower.startswith("-exists:") or lower.startswith("~exists:") or lower.startswith("?exists:"):
            result["spf_exists_count"] += 1
        elif lower in {"ptr", "+ptr", "-ptr", "~ptr", "?ptr"} or lower.startswith(("ptr:", "+ptr:", "-ptr:", "~ptr:", "?ptr:")):
            result["spf_ptr_count"] += 1

    # This is a direct-mechanism count only; it does not recursively expand includes.
    result["spf_dns_lookup_terms_direct"] = (
        result["spf_include_count"] + result["spf_redirect_present"] +
        result["spf_a_count"] + result["spf_mx_count"] +
        result["spf_exists_count"] + result["spf_ptr_count"]
    )
    return result


def parse_tag_record(records: list[str], version_prefix: str) -> dict[str, str]:
    matches = find_prefixed(records, version_prefix)
    if not matches:
        return {}
    tags: dict[str, str] = {}
    for part in matches[0].split(";"):
        if "=" in part:
            key, value = part.split("=", 1)
            tags[key.strip().lower()] = value.strip()
    return tags


def parse_dmarc(records: list[str]) -> dict[str, Any]:
    matches = find_prefixed(records, "v=dmarc1")
    tags = parse_tag_record(records, "v=dmarc1")
    policy = tags.get("p", "unknown").lower()
    sub_policy = tags.get("sp", "not_set").lower()
    pct_raw = tags.get("pct")
    try:
        pct = int(pct_raw) if pct_raw is not None else 100  # DMARC default is 100.
        pct = max(0, min(100, pct))
    except ValueError:
        pct = -1
    return {
        "dmarc_present": int(bool(matches)),
        "dmarc_record_count": len(matches),
        "dmarc_policy": policy if matches else "missing",
        "dmarc_subdomain_policy": sub_policy if matches else "missing",
        "dmarc_pct": pct if matches else -1,
        "dmarc_pct_explicit": int(pct_raw is not None) if matches else 0,
        "dmarc_rua_present": int(bool(tags.get("rua"))) if matches else 0,
        "dmarc_ruf_present": int(bool(tags.get("ruf"))) if matches else 0,
        "dmarc_adkim": tags.get("adkim", "r").lower() if matches else "missing",
        "dmarc_aspf": tags.get("aspf", "r").lower() if matches else "missing",
        "dmarc_fo": tags.get("fo", "not_set").lower() if matches else "missing",
        "dmarc_multiple_records": int(len(matches) > 1),
    }


def collect_domain(session: requests.Session, row: pd.Series, delay: float) -> tuple[dict[str, Any], dict[str, Any]]:
    domain = clean_domain(row.get("Domain", ""))
    if not domain:
        raise ValueError("Encountered an empty domain in the source list")

    queries = {
        "root_txt": query_dns(session, domain, DNS_TYPE_TXT, delay),
        "dmarc_txt": query_dns(session, f"_dmarc.{domain}", DNS_TYPE_TXT, delay),
        "mta_sts_txt": query_dns(session, f"_mta-sts.{domain}", DNS_TYPE_TXT, delay),
        "tls_rpt_txt": query_dns(session, f"_smtp._tls.{domain}", DNS_TYPE_TXT, delay),
        "bimi_default_txt": query_dns(session, f"default._bimi.{domain}", DNS_TYPE_TXT, delay),
        "mx": query_dns(session, domain, DNS_TYPE_MX, delay),
    }

    root_txt = queries["root_txt"]["answers"]
    dmarc_txt = queries["dmarc_txt"]["answers"]
    mta_txt = queries["mta_sts_txt"]["answers"]
    tls_txt = queries["tls_rpt_txt"]["answers"]
    bimi_txt = queries["bimi_default_txt"]["answers"]

    spf = parse_spf(root_txt)
    dmarc = parse_dmarc(dmarc_txt)
    errors = sum(q["outcome"] == "query_error" for q in queries.values())

    # Keep reference metadata separate from freshly measured DNS features.
    metadata = {
        "domain": domain,
        "source_company_name": row.get("Company Name"),
        "source_industry": row.get("Industry"),
        "source_country": row.get("Country"),
        "source_company_size": row.get("Company Size"),
        "source_popularity_rank": row.get("Popularity Rank"),
        "source_year_founded": row.get("Year Founded"),
        "source_spf_snapshot_aug2026": row.get("SPF"),
        "source_dmarc_snapshot_aug2026": row.get("DMARC"),
        "source_bimi_snapshot_aug2026": row.get("BIMI"),
        "source_mta_sts_snapshot_aug2026": row.get("MTA-STS"),
        "source_posture_snapshot_aug2026": row.get("Posture"),
    }
    features = {
        **metadata,
        "scan_timestamp_utc": utc_now(),
        **spf,
        **dmarc,
        "mta_sts_dns_present": int(bool(find_prefixed(mta_txt, "v=stsv1"))),
        "tls_rpt_dns_present": int(bool(find_prefixed(tls_txt, "v=tlsrptv1"))),
        "bimi_default_dns_present": int(bool(find_prefixed(bimi_txt, "v=bimi1"))),
        "mx_present": int(queries["mx"]["outcome"] == "answer"),
        "dns_query_count": len(queries),
        "dns_query_error_count": errors,
    }
    raw = {"domain": domain, "scan_timestamp_utc": features["scan_timestamp_utc"], "queries": queries}
    return features, raw


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect public DNS email-security posture features.")
    parser.add_argument("--limit", type=int, default=25, help="Number of domains to scan (default: 25 test sample).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible sample order.")
    parser.add_argument("--delay", type=float, default=0.15, help="Pause between DNS requests in seconds (default: 0.15).")
    parser.add_argument("--source-csv", type=Path, default=RAW_DIR / "Email-Authentication.csv", help="Optional local source CSV path.")
    parser.add_argument("--no-resume", action="store_true", help="Rescan domains even if output already contains them.")
    args = parser.parse_args()

    if args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.delay < 0:
        parser.error("--delay cannot be negative")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    output_csv = PROCESSED_DIR / "domain_security_scan.csv"
    raw_jsonl = RAW_DIR / "dns_responses.jsonl"

    download_source_csv(args.source_csv)
    try:
        source = pd.read_csv(args.source_csv)
    except Exception as exc:
        raise RuntimeError(f"Could not read source CSV: {exc}") from exc

    if "Domain" not in source.columns:
        raise RuntimeError("Source CSV has no 'Domain' column. Check the downloaded file.")
    source["_clean_domain"] = source["Domain"].map(clean_domain)
    source = source[source["_clean_domain"].ne("")].drop_duplicates("_clean_domain")
    # Shuffling once with a fixed seed ensures a 25-domain test sample is the prefix
    # of the same 500-domain sample, so later runs can resume consistently.
    source = source.sample(frac=1, random_state=args.seed).reset_index(drop=True).head(args.limit)

    completed: set[str] = set()
    if output_csv.exists() and not args.no_resume:
        try:
            previous = pd.read_csv(output_csv, usecols=["domain"])
            completed = set(previous["domain"].dropna().astype(str))
        except Exception:
            print("Warning: existing output could not be read for resume; starting fresh.", file=sys.stderr)

    if args.no_resume:
        output_csv.unlink(missing_ok=True)
        raw_jsonl.unlink(missing_ok=True)
        completed.clear()

    pending = [row for _, row in source.iterrows() if row["_clean_domain"] not in completed]
    print(f"Source rows: {len(source)} | Already scanned: {len(source) - len(pending)} | Remaining: {len(pending)}")
    print("DNS collection is read-only. The script queries public DNS records only.")

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})
    for index, row in enumerate(pending, start=1):
        try:
            feature_row, raw_row = collect_domain(session, row, args.delay)
            write_header = not output_csv.exists()
            pd.DataFrame([feature_row]).to_csv(output_csv, mode="a", header=write_header, index=False, quoting=csv.QUOTE_MINIMAL)
            with raw_jsonl.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(raw_row, ensure_ascii=False) + "\n")
            print(f"[{index}/{len(pending)}] scanned {feature_row['domain']} | query errors: {feature_row['dns_query_error_count']}")
        except Exception as exc:
            print(f"Skipping {row['_clean_domain']}: {exc}", file=sys.stderr)

    if output_csv.exists():
        result = pd.read_csv(output_csv)
        print("\nCollection summary")
        print(f"Rows saved: {len(result)}")
        print(f"Unique domains: {result['domain'].nunique()}")
        print(f"Rows with DNS query errors: {(result['dns_query_error_count'] > 0).sum()}")
        print(f"Output: {output_csv}")
        print(f"Raw responses: {raw_jsonl}")
    else:
        print("No rows were collected. Check your network connection and source file.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nStopped by user. Completed rows are saved and can be resumed.", file=sys.stderr)
        raise SystemExit(130)
