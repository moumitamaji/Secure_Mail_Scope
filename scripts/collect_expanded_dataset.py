"""Build a reproducible expanded SecureMailScope DNS dataset.

Cohorts:
  1) StackScan: balanced sample across the 20 largest industry groups in its
     August 2026 large-organisation dataset.
  2) Tranco: reproducible seeded sample from ranks 10,001-1,000,000 of the
     current Tranco standard list. This cohort has no firmographic labels.

The script reuses the project's audited collect_dns.py DNS parsers and query
handling. It writes to NEW filenames and never overwrites the 25-domain pilot.

First test (100 domains):
  python scripts/collect_expanded_dataset.py --stackscan-limit 80 --tranco-limit 20

Then expand to 1,000 (resumes and skips already-scanned domains):
  python scripts/collect_expanded_dataset.py --stackscan-limit 800 --tranco-limit 200
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
import zipfile
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
SCRIPTS_DIR = ROOT / "scripts"

SOURCE_URL = (
    "https://huggingface.co/datasets/stackscan/email-authentication/"
    "resolve/main/Email-Authentication.csv"
)
TRANCO_URL = "https://tranco-list.eu/top-1m.csv.zip"
USER_AGENT = "SecureMailScope-StudentResearch/1.1 (public DNS posture measurement)"
ERROR_OUTCOMES = {"dns_error", "query_error"}

# Import the previously audited DNS collection implementation so parsing and
# treatment of DNS failures stay consistent with the pilot collector.
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
try:
    from collect_dns import clean_domain, collect_domain, download_source_csv
except ImportError as exc:  # pragma: no cover - gives a helpful local setup error
    raise SystemExit(
        "Could not import scripts/collect_dns.py. Keep this new script in the "
        "same scripts folder as the audited collect_dns.py."
    ) from exc


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def download_tranco_zip(path: Path, force: bool = False) -> tuple[str, str]:
    """Download the official daily Tranco list and retain its Last-Modified."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sidecar = path.with_suffix(path.suffix + ".last_modified.txt")
    if path.exists() and path.stat().st_size > 0 and not force:
        cached_value = sidecar.read_text(encoding="utf-8").strip() if sidecar.exists() else "not-recorded-for-cached-archive"
        print(f"Using existing Tranco archive: {path} (Last-Modified: {cached_value})")
        return str(path), cached_value

    print("Downloading the official Tranco top-1m list...")
    response = requests.get(
        TRANCO_URL,
        timeout=120,
        headers={"User-Agent": USER_AGENT},
    )
    response.raise_for_status()
    path.write_bytes(response.content)
    last_modified = response.headers.get("Last-Modified", "not-provided")
    sidecar.write_text(last_modified, encoding="utf-8")
    print(f"Saved Tranco archive ({path.stat().st_size:,} bytes). Last-Modified: {last_modified}")
    return str(path), last_modified


def load_tranco_domains(
    archive_path: Path,
    stackscan_domains: set[str],
    limit: int,
    seed: int,
    min_rank: int,
    max_rank: int,
) -> tuple[pd.DataFrame, str]:
    """Load and deterministically sample Tranco domains outside StackScan."""
    if limit == 0:
        return pd.DataFrame(columns=["Domain", "Tranco Rank"]), "not-used"

    _, last_modified = download_tranco_zip(archive_path)
    with zipfile.ZipFile(archive_path) as zf:
        csv_members = [name for name in zf.namelist() if name.lower().endswith(".csv")]
        if not csv_members:
            raise RuntimeError("The Tranco ZIP did not contain a CSV file.")
        with zf.open(csv_members[0]) as handle:
            # Standard Tranco files contain rank,domain and no header row.
            tranco = pd.read_csv(
                handle,
                header=None,
                names=["Tranco Rank", "Domain"],
                usecols=[0, 1],
                dtype={0: "Int64", 1: "string"},
            )

    tranco["_clean_domain"] = tranco["Domain"].map(clean_domain)
    tranco["Tranco Rank"] = pd.to_numeric(tranco["Tranco Rank"], errors="coerce")
    tranco = tranco.dropna(subset=["Tranco Rank"])
    tranco = tranco[tranco["Tranco Rank"].between(min_rank, max_rank)]
    tranco = tranco[tranco["_clean_domain"].ne("")]
    tranco = tranco.drop_duplicates("_clean_domain")
    tranco = tranco[~tranco["_clean_domain"].isin(stackscan_domains)]

    if len(tranco) < limit:
        raise RuntimeError(
            f"Only {len(tranco)} eligible Tranco domains remain in ranks "
            f"{min_rank:,}-{max_rank:,}; requested {limit}."
        )

    # Fixed seed makes a smaller test a prefix of the later larger sample.
    tranco = tranco.sample(frac=1, random_state=seed).head(limit).copy()
    tranco["Domain"] = tranco["_clean_domain"]
    tranco = tranco.drop(columns=["_clean_domain"]).reset_index(drop=True)
    return tranco, last_modified


def balanced_stackscan_sample(
    source_csv: Path,
    limit: int,
    industry_count: int,
    seed: int,
) -> pd.DataFrame:
    """Select a deterministic, round-robin sample from largest industries.

    Round-robin ordering means --limit 80 and --limit 800 produce compatible
    prefixes (four vs forty records per industry when there are 20 strata).
    """
    if limit == 0:
        return pd.DataFrame()

    source = pd.read_csv(source_csv, low_memory=False)
    required = {"Domain", "Industry"}
    missing = required.difference(source.columns)
    if missing:
        raise RuntimeError(f"StackScan source is missing required columns: {sorted(missing)}")

    source["_clean_domain"] = source["Domain"].map(clean_domain)
    source = source[source["_clean_domain"].ne("")].drop_duplicates("_clean_domain").copy()
    source["_industry_stratum"] = (
        source["Industry"].astype("string").str.strip().replace("", pd.NA).fillna("Unknown industry")
    )
    industry_sizes = source["_industry_stratum"].value_counts()
    industries = industry_sizes.head(industry_count).index.tolist()
    if len(industries) < industry_count:
        print(f"Warning: only {len(industries)} non-empty industry strata are available.")

    groups: list[tuple[str, list[dict[str, Any]]]] = []
    for i, industry in enumerate(industries):
        group = source[source["_industry_stratum"].eq(industry)].copy()
        group = group.sample(frac=1, random_state=seed + i)
        groups.append((str(industry), group.to_dict(orient="records")))

    available = sum(len(rows) for _, rows in groups)
    if available < limit:
        raise RuntimeError(f"Only {available} StackScan rows available; requested {limit}.")

    chosen: list[dict[str, Any]] = []
    positions = [0] * len(groups)
    while len(chosen) < limit:
        added_this_round = False
        for group_index, (industry, rows) in enumerate(groups):
            pos = positions[group_index]
            if pos < len(rows) and len(chosen) < limit:
                row = dict(rows[pos])
                row["_source_population"] = "StackScan large organisations (August 2026 snapshot)"
                row["_sample_stratum"] = industry
                row["_tranco_rank"] = pd.NA
                chosen.append(row)
                positions[group_index] += 1
                added_this_round = True
        if not added_this_round:
            break

    result = pd.DataFrame(chosen)
    result["Domain"] = result["_clean_domain"]
    return result.reset_index(drop=True)


def prepare_tranco_rows(tranco: pd.DataFrame) -> pd.DataFrame:
    """Shape Tranco records to the input columns expected by collect_domain."""
    if tranco.empty:
        return tranco
    rows = pd.DataFrame({"Domain": tranco["Domain"], "Tranco Rank": tranco["Tranco Rank"]})
    for column in [
        "Company Name", "Company Size", "Year Founded", "Industry", "Locality",
        "Country", "Popularity Rank", "SPF", "DMARC", "BIMI", "MTA-STS", "Posture",
    ]:
        rows[column] = pd.NA
    rows["_source_population"] = "Tranco general web-domain cohort"
    rows["_sample_stratum"] = "General web domains (no sector metadata)"
    rows["_tranco_rank"] = rows["Tranco Rank"]
    return rows


def build_manifest(
    stackscan_sample: pd.DataFrame,
    tranco_sample: pd.DataFrame,
    seed: int,
    tranco_last_modified: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for row in stackscan_sample.to_dict(orient="records"):
        rows.append({
            "domain": row.get("_clean_domain", row.get("Domain")),
            "source_population": row.get("_source_population"),
            "sample_stratum": row.get("_sample_stratum"),
            "source_industry": row.get("Industry"),
            "source_country": row.get("Country"),
            "stackscan_popularity_rank": row.get("Popularity Rank"),
            "tranco_rank": pd.NA,
            "sample_seed": seed,
            "tranco_last_modified": tranco_last_modified,
            "manifest_created_utc": utc_now(),
        })
    for row in tranco_sample.to_dict(orient="records"):
        rows.append({
            "domain": row.get("Domain"),
            "source_population": "Tranco general web-domain cohort",
            "sample_stratum": "General web domains (no sector metadata)",
            "source_industry": pd.NA,
            "source_country": pd.NA,
            "stackscan_popularity_rank": pd.NA,
            "tranco_rank": row.get("Tranco Rank"),
            "sample_seed": seed,
            "tranco_last_modified": tranco_last_modified,
            "manifest_created_utc": utc_now(),
        })
    manifest = pd.DataFrame(rows)
    if manifest.empty:
        raise RuntimeError("The requested sample is empty. Increase at least one cohort limit.")
    if manifest["domain"].duplicated().any():
        duplicates = manifest.loc[manifest["domain"].duplicated(), "domain"].tolist()
        raise RuntimeError(f"Duplicate domains found across cohorts: {duplicates[:10]}")
    manifest.insert(0, "sample_position", range(1, len(manifest) + 1))
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect an expanded, stratified SecureMailScope DNS dataset.")
    parser.add_argument("--stackscan-limit", type=int, default=80,
                        help="StackScan domains to collect (default: 80; full target: 800).")
    parser.add_argument("--tranco-limit", type=int, default=20,
                        help="Tranco domains to collect (default: 20; full target: 200).")
    parser.add_argument("--industry-count", type=int, default=20,
                        help="Number of largest StackScan industry groups to stratify across (default: 20).")
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic sampling seed.")
    parser.add_argument("--delay", type=float, default=0.25,
                        help="Pause after each DNS query in seconds (default: 0.25).")
    parser.add_argument("--tranco-min-rank", type=int, default=10001,
                        help="Minimum Tranco rank to sample (default: 10001).")
    parser.add_argument("--tranco-max-rank", type=int, default=1000000,
                        help="Maximum Tranco rank to sample (default: 1000000).")
    parser.add_argument("--source-csv", type=Path, default=RAW_DIR / "Email-Authentication.csv",
                        help="Local StackScan source CSV.")
    parser.add_argument("--tranco-zip", type=Path, default=RAW_DIR / "tranco-top-1m.csv.zip",
                        help="Local Tranco ZIP cache.")
    parser.add_argument("--no-resume", action="store_true",
                        help="Delete only expanded-dataset outputs and scan the selected sample from scratch.")
    args = parser.parse_args()

    if args.stackscan_limit < 0 or args.tranco_limit < 0:
        parser.error("Cohort limits cannot be negative.")
    if args.stackscan_limit + args.tranco_limit < 1:
        parser.error("At least one cohort limit must be greater than zero.")
    if args.industry_count < 1:
        parser.error("--industry-count must be at least 1.")
    if args.delay < 0:
        parser.error("--delay cannot be negative.")
    if args.tranco_min_rank < 1 or args.tranco_max_rank < args.tranco_min_rank:
        parser.error("Invalid Tranco rank interval.")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    source_csv = args.source_csv if args.source_csv.is_absolute() else ROOT / args.source_csv
    tranco_zip = args.tranco_zip if args.tranco_zip.is_absolute() else ROOT / args.tranco_zip

    # StackScan CSV is already present from the earlier pilot; download only if absent.
    download_source_csv(source_csv)
    stackscan_full = pd.read_csv(source_csv, low_memory=False)
    if "Domain" not in stackscan_full.columns:
        raise RuntimeError("StackScan source CSV must contain a 'Domain' column.")
    stackscan_domains = set(stackscan_full["Domain"].map(clean_domain).dropna().astype(str))

    stackscan_sample = balanced_stackscan_sample(
        source_csv, args.stackscan_limit, args.industry_count, args.seed
    )
    tranco_raw, tranco_last_modified = load_tranco_domains(
        tranco_zip,
        stackscan_domains,
        args.tranco_limit,
        args.seed,
        args.tranco_min_rank,
        args.tranco_max_rank,
    )
    tranco_sample = prepare_tranco_rows(tranco_raw)
    manifest = build_manifest(stackscan_sample, tranco_raw, args.seed, tranco_last_modified)

    output_csv = PROCESSED_DIR / "domain_security_scan_expanded.csv"
    raw_jsonl = RAW_DIR / "dns_responses_expanded.jsonl"
    manifest_csv = RAW_DIR / "domain_sample_manifest_expanded.csv"

    if args.no_resume:
        output_csv.unlink(missing_ok=True)
        raw_jsonl.unlink(missing_ok=True)

    manifest.to_csv(manifest_csv, index=False)
    completed: set[str] = set()
    if output_csv.exists():
        try:
            existing = pd.read_csv(output_csv, usecols=["domain"])
            completed = set(existing["domain"].dropna().astype(str))
        except Exception as exc:
            raise RuntimeError(f"Cannot resume: existing expanded CSV is unreadable: {exc}") from exc

    planned_rows: list[tuple[pd.Series, str, str, Any]] = []
    for _, row in stackscan_sample.iterrows():
        planned_rows.append((row, str(row.get("_source_population")), str(row.get("_sample_stratum")), pd.NA))
    for _, row in tranco_sample.iterrows():
        planned_rows.append((row, str(row.get("_source_population")), str(row.get("_sample_stratum")), row.get("Tranco Rank")))

    pending = [item for item in planned_rows if clean_domain(item[0].get("Domain", "")) not in completed]
    print("=== SECUREMAILSCOPE EXPANDED DNS COLLECTION ===")
    print(f"StackScan sample: {len(stackscan_sample)} across {stackscan_sample['_sample_stratum'].nunique() if not stackscan_sample.empty else 0} industry strata")
    print(f"Tranco sample: {len(tranco_sample)} (ranks {args.tranco_min_rank:,}-{args.tranco_max_rank:,}; no firmographic metadata)")
    print(f"Target domains: {len(planned_rows)} | Already scanned: {len(completed & {clean_domain(x[0].get('Domain', '')) for x in planned_rows})} | Remaining: {len(pending)}")
    print("Six public DNS record queries per domain; requests are sequential and rate-limited.")
    print("Existing 25-domain pilot files will not be overwritten.")

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})
    for index, (row, population, stratum, tranco_rank) in enumerate(pending, start=1):
        domain = clean_domain(row.get("Domain", ""))
        try:
            features, raw = collect_domain(session, row, args.delay)
            raw["source_population"] = population
            raw["sample_stratum"] = stratum
            if pd.notna(tranco_rank):
                features["tranco_rank"] = int(tranco_rank)
            else:
                features["tranco_rank"] = pd.NA
            features["source_population"] = population
            features["sample_stratum"] = stratum
            critical_keys = ("root_txt", "dmarc_txt")
            features["dns_critical_error_count"] = sum(
                raw["queries"][key]["outcome"] in ERROR_OUTCOMES for key in critical_keys
            )
            features["dns_optional_error_count"] = max(
                0, int(features.get("dns_query_error_count", 0)) - int(features["dns_critical_error_count"])
            )
            features["dns_critical_status"] = (
                "unknown" if features["dns_critical_error_count"] else "observed"
            )

            # Append raw JSON first, then structured row. Resume state is driven by CSV.
            with raw_jsonl.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(raw, ensure_ascii=False, default=str) + "\n")
            write_header = not output_csv.exists()
            pd.DataFrame([features]).to_csv(
                output_csv,
                mode="a",
                header=write_header,
                index=False,
                quoting=csv.QUOTE_MINIMAL,
            )
            err_count = int(features.get("dns_query_error_count", 0) or 0)
            critical_count = int(features.get("dns_critical_error_count", 0) or 0)
            print(
                f"[{index}/{len(pending)}] {domain} | DNS errors: {err_count} "
                f"(critical: {critical_count})"
            )
        except Exception as exc:
            print(f"[WARN] {domain} not collected: {exc}", file=sys.stderr)
        # Tiny extra pause between domains to avoid bursts on the public resolver.
        time.sleep(args.delay)

    if not output_csv.exists():
        print("No domains were collected. Check network access and source files.", file=sys.stderr)
        return 1

    result = pd.read_csv(output_csv)
    result = result.drop_duplicates("domain", keep="last")
    result.to_csv(output_csv, index=False)
    print("\nExpanded collection summary")
    print(f"Rows saved: {len(result)}")
    print(f"Unique domains: {result['domain'].nunique()}")
    print(f"Rows with any DNS query error: {(pd.to_numeric(result['dns_query_error_count'], errors='coerce').fillna(0) > 0).sum()}")
    print(f"Rows with critical DNS errors: {(pd.to_numeric(result['dns_critical_error_count'], errors='coerce').fillna(0) > 0).sum()}")
    if "source_population" in result.columns:
        print("\nRows by source population:")
        print(result["source_population"].value_counts(dropna=False).to_string())
    print(f"Expanded CSV: {output_csv}")
    print(f"Raw DNS responses: {raw_jsonl}")
    print(f"Sample manifest: {manifest_csv}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nStopped by user. Completed domains remain saved; rerun the same command to resume.", file=sys.stderr)
        raise SystemExit(130)
