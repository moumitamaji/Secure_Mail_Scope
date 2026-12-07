#!/usr/bin/env python3
"""Prepare the audited 1,000-domain SecureMailScope dataset for clustering.

What this script does:
- Verifies that the audited CSV, raw DNS JSONL, and sampling manifest agree.
- Derives SPF qualifier classes from raw TXT answers (fixes the 25-record
  omission in the old SPF qualifier chart and identifies multiple SPF records).
- Excludes only domains whose SPF-root TXT or DMARC TXT lookup returned
  a DNS error, because those are the core signals used by this model.
- Keeps optional DNS errors in metadata; optional MTA-STS/TLS-RPT/BIMI/MX
  observations are not used as primary clustering features.
- Creates a scaled, numeric feature matrix and saves the fitted transformer.
- Never overwrites the original dataset, raw DNS log, or pilot outputs.

Run from the SecureMailScope project root:
  python scripts/prepare_features_expanded.py
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

DEFAULT_INPUT = "data/processed/domain_security_scan_expanded_audited.csv"
DEFAULT_RAW = "data/raw/dns_responses_expanded.jsonl"
DEFAULT_MANIFEST = "data/raw/domain_sample_manifest_expanded.csv"
DEFAULT_OUTPUT = "reports/preprocessing_final"

# The core model focuses on SPF and DMARC. Optional DNS controls (MX,
# MTA-STS, TLS-RPT, BIMI) remain in metadata and can be studied separately.
COUNT_FEATURES = [
    "spf_include_count",
    "spf_a_count",
    "spf_mx_count",
    "spf_ip4_count",
    "spf_ip6_count",
    "spf_exists_count",
    "spf_ptr_count",
]
RATE_FEATURES = ["dmarc_pct"]
BINARY_FEATURES = [
    "dmarc_pct_explicit",
    "dmarc_rua_present",
    "dmarc_ruf_present",
]
CATEGORICAL_FEATURES = [
    "spf_qualifier_class",
    "dmarc_policy_effective",
    "dmarc_subdomain_policy_effective",
    "dmarc_adkim_effective",
    "dmarc_aspf_effective",
    "dmarc_fo_effective",
]

METADATA_COLUMNS = [
    "domain",
    "source_population",
    "sample_stratum",
    "source_company_name",
    "source_industry",
    "source_country",
    "source_company_size",
    "source_popularity_rank",
    "tranco_rank",
    "source_year_founded",
    "scan_timestamp_utc",
    "spf_present",
    "dmarc_present",
    "dmarc_policy",
    "spf_all_qualifier",
    "mx_present",
    "mta_sts_dns_present",
    "tls_rpt_dns_present",
    "bimi_default_dns_present",
    "dns_query_error_count",
    "dns_critical_error_count",
    "dns_optional_error_count",
    "dns_root_txt_outcome",
    "dns_dmarc_txt_outcome",
]

PLACEHOLDERS = {"", "nan", "null", "<na>", "missing"}


def read_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    malformed: list[int] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                malformed.append(line_no)
                continue
            domain = str(item.get("domain", "")).strip().lower()
            if not domain:
                malformed.append(line_no)
                continue
            if domain in records:
                raise ValueError(f"Duplicate domain in raw DNS JSONL: {domain}")
            records[domain] = item
    if malformed:
        raise ValueError(f"Malformed JSONL lines (first 10): {malformed[:10]}")
    return records


def query_for(raw: dict[str, Any], key: str) -> dict[str, Any]:
    queries = raw.get("queries") or {}
    result = queries.get(key) or {}
    if not isinstance(result, dict):
        return {}
    return result


def spf_records_from_raw(raw: dict[str, Any]) -> list[str]:
    q = query_for(raw, "root_txt")
    answers = q.get("answers") or []
    out = []
    for answer in answers:
        text = str(answer).strip()
        # Keep malformed v=spf1-prefixed strings too; they need an explicit
        # malformed/unparsed category, not silent omission.
        if text.lower().startswith("v=spf1"):
            out.append(text)
    return out


def classify_one_spf_record(record: str) -> tuple[str, str]:
    """Classify one raw SPF record's explicit all mechanism or lack thereof."""
    tokens = record.strip().split()
    if not tokens or tokens[0].lower() != "v=spf1":
        return "malformed_or_unparsed", "SPF text does not have a standalone v=spf1 version token"

    all_tokens = []
    for token in tokens[1:]:
        match = re.fullmatch(r"([+?~-]?all)", token, flags=re.IGNORECASE)
        if match:
            value = match.group(1).lower()
            if value == "all":
                value = "+all"  # SPF's default qualifier is '+'
            all_tokens.append(value)

    if len(all_tokens) == 1:
        return all_tokens[0], "One explicit all mechanism found"
    if len(all_tokens) > 1:
        return "malformed_or_unparsed", "Multiple all mechanisms found in one SPF record"

    # An all-like token glued to another token may be caused by malformed
    # syntax or TXT-string concatenation; do not guess its intended meaning.
    if any("all" in token.lower() for token in tokens[1:]):
        return "malformed_or_unparsed", "all-like text is not a standalone SPF mechanism"

    if any(token.lower().startswith("redirect=") for token in tokens[1:]):
        return "redirect_no_all", "A redirect modifier is present; no explicit all mechanism"

    return "no_all_or_redirect", "Valid version token; no explicit all mechanism or redirect found"


def classify_spf_domain(raw: dict[str, Any]) -> tuple[str, str, int]:
    q = query_for(raw, "root_txt")
    outcome = str(q.get("outcome", "unknown")).lower()
    records = spf_records_from_raw(raw)
    if outcome == "dns_error":
        return "unknown_dns_error", "Root TXT lookup returned DNS error", len(records)
    if outcome not in {"answer", "no_answer", "nxdomain"}:
        return "unknown_dns_outcome", f"Unrecognized root TXT outcome: {outcome}", len(records)
    if not records:
        return "not_applicable", "No SPF record observed in a successful DNS response", 0
    if len(records) > 1:
        return "multiple_spf_records", f"{len(records)} SPF records observed; do not collapse them into one qualifier", len(records)
    category, note = classify_one_spf_record(records[0])
    return category, note, 1


def norm_value(value: Any) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).strip().lower()
    if text in PLACEHOLDERS:
        return None
    return text


def make_dmarc_categories(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    present = pd.to_numeric(df["dmarc_present"], errors="coerce")

    def base_policy(col: str) -> pd.Series:
        vals = df[col].map(norm_value)
        vals = vals.mask(present.eq(0), "not_applicable")
        vals = vals.mask(present.eq(1) & vals.isna(), "unknown")
        return vals.fillna("unknown")

    out["dmarc_policy_effective"] = base_policy("dmarc_policy")

    sub = base_policy("dmarc_subdomain_policy")
    sub = sub.replace({"not_set": "inherit_parent_policy"})
    out["dmarc_subdomain_policy_effective"] = sub

    for source, target in [("dmarc_adkim", "dmarc_adkim_effective"), ("dmarc_aspf", "dmarc_aspf_effective")]:
        vals = base_policy(source)
        vals = vals.replace({"not_set": "relaxed", "r": "relaxed", "s": "strict"})
        out[target] = vals

    fo = base_policy("dmarc_fo")
    fo = fo.replace({"not_set": "0_default", "0": "0_default"})
    out["dmarc_fo_effective"] = fo
    return out


def safe_log1p(values: np.ndarray) -> np.ndarray:
    if np.any(values < 0):
        raise ValueError("SPF mechanism counts must be non-negative before log1p transform")
    return np.log1p(values)


def save_spf_qualifier_chart(counts: pd.Series, path: Path) -> None:
    labels = counts.index.astype(str).tolist()
    values = counts.values.tolist()
    height = max(4.8, 0.42 * len(labels) + 1.8)
    fig, ax = plt.subplots(figsize=(10, height))
    bars = ax.barh(labels[::-1], values[::-1])
    ax.set_title("SPF qualifier and record-status classes among observed SPF domains", weight="bold", pad=12)
    ax.set_xlabel("Number of domains")
    ax.set_ylabel("SPF classification")
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    for bar in bars:
        width = bar.get_width()
        ax.text(width + max(values or [1]) * 0.008, bar.get_y() + bar.get_height() / 2,
                f"{int(width)}", va="center", fontsize=9)
    ax.set_xlim(0, max(values or [1]) * 1.12)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_summary(path: Path, *, total: int, eligible: int, excluded: int,
                  source_counts: pd.Series, qualifier_counts: pd.Series,
                  selected_source: list[str], transformed_names: list[str],
                  raw_reconciled: bool, spf_count_checks: int,
                  dmarc_count_checks: int, optional_error_domains: int) -> None:
    lines = [
        "# SecureMailScope — Final 1,000-Domain Feature Preparation",
        "",
        "## Validation",
        f"- Audited CSV rows: **{total:,}**",
        f"- Domains eligible for primary SPF/DMARC clustering: **{eligible:,}**",
        f"- Domains excluded due to SPF-root or DMARC DNS errors: **{excluded:,}**",
        f"- CSV/raw DNS/manifest domain sets reconciled: **{'Yes' if raw_reconciled else 'No'}**",
        f"- SPF record-count checks passed: **{spf_count_checks:,}**",
        f"- DMARC record-count checks passed: **{dmarc_count_checks:,}**",
        f"- Domains with optional/MX DNS errors (retained; optional signals not modelled): **{optional_error_domains:,}**",
        "",
        "## Source cohorts (descriptive metadata; not model inputs)",
    ]
    for key, value in source_counts.items():
        lines.append(f"- {key}: **{int(value):,}**")
    lines += [
        "",
        "## Corrected SPF qualifier accounting",
        "The qualifier class is re-derived from the raw root-TXT answers. This resolves the previous chart's 25 observed SPF domains whose old parser value was `missing` and explicitly represents multiple SPF records.",
        "",
    ]
    for key, value in qualifier_counts.items():
        lines.append(f"- {key}: **{int(value):,}**")
    lines += [
        f"- Total observed SPF domains classified: **{int(qualifier_counts.sum()):,}**",
        "",
        "## Model feature design",
        "- Domain name and organisation metadata are excluded from X and retained in a separate metadata file.",
        "- Source population, industry, country, company size, rank, and scan timestamp are not clustering inputs.",
        "- The primary model uses SPF/DMARC configuration features only.",
        "- SPF count variables are transformed with `log1p` and standardized.",
        "- DMARC percentage is median-imputed and standardized; source sentinel `-1` is treated as missing/not applicable.",
        "- Categorical SPF/DMARC policy fields are one-hot encoded.",
        "- Binary DMARC reporting/percentage flags remain 0/1.",
        "- SPF presence and DMARC presence are represented by their policy/status categories to avoid duplicate weighting.",
        "- `spf_dns_lookup_terms_direct` is excluded because it is an aggregate overlapping SPF mechanism counts.",
        "- MX, MTA-STS, TLS-RPT, and BIMI are retained for descriptive/advanced analysis but not used in the primary SPF/DMARC clustering matrix.",
        "- Optional DNS failures do not exclude a domain from this core SPF/DMARC model; critical SPF-root or DMARC failures do.",
        "",
        "## Encoded model features",
    ]
    lines.extend(f"- `{name}`" for name in transformed_names)
    lines += [
        "",
        "## Candidate source features retained before encoding",
    ]
    lines.extend(f"- `{name}`" for name in selected_source)
    lines += [
        "",
        "## Interpretation cautions",
        "- Clusters have not been trained by this script.",
        "- The 800 StackScan organisation records are balanced at 40 records per industry; sector percentages are sample comparisons, not population prevalence estimates.",
        "- The 200 Tranco domains are a general-domain cohort, not verified organisations; do not assign them industry labels.",
        "- DNS observations are time-specific snapshots; use scan timestamps in reporting.",
        "- Record presence and parsed policy do not constitute full SPF/DMARC compliance validation.",
        "- The corrected SPF classification distinguishes explicit all qualifiers, redirect without all, no all/redirect, multiple SPF records, and unparsed/malformed syntax.",
        "",
        "## Files generated",
        "- `domain_feature_matrix.csv`",
        "- `domain_modeling_metadata.csv`",
        "- `excluded_dns_critical_error_domains.csv`",
        "- `spf_qualifier_audit.csv`",
        "- `spf_qualifier_corrected_counts.csv`",
        "- `spf_qualifier_distribution_corrected.png`",
        "- `feature_selection_audit.csv`",
        "- `feature_preprocessor.joblib`",
        "- `preprocessing_summary.md`",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare the audited expanded SecureMailScope dataset for clustering.")
    parser.add_argument("--input", default=DEFAULT_INPUT, help="Audited expanded CSV path")
    parser.add_argument("--raw", default=DEFAULT_RAW, help="Raw DNS JSONL path")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST, help="Expanded sampling manifest CSV path")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT, help="Output directory")
    args = parser.parse_args()

    root = Path.cwd()
    input_path = Path(args.input)
    raw_path = Path(args.raw)
    manifest_path = Path(args.manifest)
    output_dir = Path(args.output_dir)
    for p in (input_path, raw_path, manifest_path, output_dir):
        if not p.is_absolute():
            # Preserve the path object for assignment below; resolve relative to project root.
            pass
    if not input_path.is_absolute(): input_path = root / input_path
    if not raw_path.is_absolute(): raw_path = root / raw_path
    if not manifest_path.is_absolute(): manifest_path = root / manifest_path
    if not output_dir.is_absolute(): output_dir = root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    for p in (input_path, raw_path, manifest_path):
        if not p.exists():
            print(f"ERROR: Required file not found: {p}", file=sys.stderr)
            return 1

    df = pd.read_csv(input_path)
    manifest = pd.read_csv(manifest_path)
    if "domain" not in df.columns or "domain" not in manifest.columns:
        print("ERROR: CSV and manifest must both contain a domain column.", file=sys.stderr)
        return 1
    df["domain"] = df["domain"].astype(str).str.strip().str.lower()
    manifest["domain"] = manifest["domain"].astype(str).str.strip().str.lower()
    if df["domain"].duplicated().any():
        print("ERROR: Duplicate domains found in audited CSV.", file=sys.stderr)
        return 1
    if manifest["domain"].duplicated().any():
        print("ERROR: Duplicate domains found in sample manifest.", file=sys.stderr)
        return 1

    raw_map = read_jsonl(raw_path)
    csv_domains, raw_domains, manifest_domains = set(df.domain), set(raw_map), set(manifest.domain)
    if csv_domains != raw_domains or csv_domains != manifest_domains:
        print("ERROR: CSV, raw JSONL, and manifest domain sets do not match.", file=sys.stderr)
        print(f"CSV-only: {len(csv_domains - raw_domains)} raw-missing; raw-only: {len(raw_domains - csv_domains)}; manifest-only: {len(manifest_domains - csv_domains)}", file=sys.stderr)
        return 1
    if len(df) != 1000 or len(raw_map) != 1000 or len(manifest) != 1000:
        print(f"ERROR: Expected 1,000 rows in all inputs; got CSV={len(df)}, raw={len(raw_map)}, manifest={len(manifest)}", file=sys.stderr)
        return 1

    # Verify source cohort allocation and source labels before modelling.
    if "source_population" not in df.columns or "source_population" not in manifest.columns:
        print("ERROR: source_population is required in both CSV and manifest.", file=sys.stderr)
        return 1
    merged_source = df[["domain", "source_population"]].merge(
        manifest[["domain", "source_population"]], on="domain", suffixes=("_csv", "_manifest"), validate="one_to_one"
    )
    if not merged_source["source_population_csv"].equals(merged_source["source_population_manifest"]):
        print("ERROR: source_population differs between CSV and manifest.", file=sys.stderr)
        return 1

    # Check all six raw DNS queries exist, then derive critical error domains
    # from the two query types used by the primary model.
    raw_info: dict[str, dict[str, Any]] = {}
    spf_audit_rows: list[dict[str, Any]] = []
    root_outcomes, dmarc_outcomes = {}, {}
    raw_spf_count_checks = 0
    raw_dmarc_count_checks = 0
    for domain, raw in raw_map.items():
        if not all(k in (raw.get("queries") or {}) for k in ["root_txt", "dmarc_txt", "mta_sts_txt", "tls_rpt_txt", "bimi_default_txt", "mx"]):
            print(f"ERROR: One or more expected DNS queries are missing for {domain}.", file=sys.stderr)
            return 1
        root_q = query_for(raw, "root_txt")
        dmarc_q = query_for(raw, "dmarc_txt")
        ro = str(root_q.get("outcome", "unknown")).lower()
        do = str(dmarc_q.get("outcome", "unknown")).lower()
        root_outcomes[domain] = ro
        dmarc_outcomes[domain] = do
        spf_recs = spf_records_from_raw(raw)
        dmarc_recs = [str(a).strip() for a in (dmarc_q.get("answers") or []) if str(a).strip().lower().startswith("v=dmarc1")]

        row = df.loc[df.domain.eq(domain)].iloc[0]
        if ro != "dns_error":
            observed_count = pd.to_numeric(pd.Series([row.get("spf_record_count")]), errors="coerce").iloc[0]
            if pd.isna(observed_count) or int(observed_count) != len(spf_recs):
                print(f"ERROR: SPF record-count mismatch for {domain}: CSV={observed_count}, raw={len(spf_recs)}", file=sys.stderr)
                return 1
            raw_spf_count_checks += 1
        if do != "dns_error":
            observed_count = pd.to_numeric(pd.Series([row.get("dmarc_record_count")]), errors="coerce").iloc[0]
            if pd.isna(observed_count) or int(observed_count) != len(dmarc_recs):
                print(f"ERROR: DMARC record-count mismatch for {domain}: CSV={observed_count}, raw={len(dmarc_recs)}", file=sys.stderr)
                return 1
            raw_dmarc_count_checks += 1

        if ro == "dns_error":
            qualifier, note = "unknown_dns_error", "Root TXT lookup returned DNS error"
        elif len(spf_recs) == 0:
            qualifier, note = "not_applicable", "No SPF record observed in successful root TXT response"
        elif len(spf_recs) > 1:
            qualifier, note = "multiple_spf_records", f"{len(spf_recs)} SPF records observed"
        else:
            qualifier, note = classify_one_spf_record(spf_recs[0])

        spf_audit_rows.append({
            "domain": domain,
            "root_txt_outcome": ro,
            "spf_record_count_raw": len(spf_recs),
            "spf_present_csv": row.get("spf_present"),
            "spf_all_qualifier_old_parser": row.get("spf_all_qualifier"),
            "spf_qualifier_class_corrected": qualifier,
            "classification_note": note,
            "critical_dns_error": bool(ro == "dns_error" or do == "dns_error"),
        })
        raw_info[domain] = {"root_outcome": ro, "dmarc_outcome": do, "spf_records": spf_recs, "dmarc_records": dmarc_recs}

    spf_audit = pd.DataFrame(spf_audit_rows)
    spf_audit_path = output_dir / "spf_qualifier_audit.csv"
    spf_audit.to_csv(spf_audit_path, index=False)

    # Create and export the corrected qualifier distribution across SPF-present
    # domains. No-SPF and DNS-error rows are reported separately, not as qualifiers.
    qualifier_counts = (
        spf_audit.loc[~spf_audit.spf_qualifier_class_corrected.isin(["not_applicable", "unknown_dns_error", "unknown_dns_outcome"]),
                      "spf_qualifier_class_corrected"]
        .value_counts()
        .sort_values(ascending=False)
    )
    observed_spf_domains = int((pd.to_numeric(df["spf_present"], errors="coerce") == 1).sum())
    if int(qualifier_counts.sum()) != observed_spf_domains:
        print(f"ERROR: Corrected SPF qualifier classes total {int(qualifier_counts.sum())}, but CSV reports {observed_spf_domains} SPF domains.", file=sys.stderr)
        return 1
    qualifier_counts.rename_axis("spf_qualifier_class").to_frame("domain_count").to_csv(
        output_dir / "spf_qualifier_corrected_counts.csv"
    )
    save_spf_qualifier_chart(qualifier_counts, output_dir / "spf_qualifier_distribution_corrected.png")

    # Build core exclusion mask from raw outcomes, not the flawed old total
    # query-error counter. Optional DNS errors do not invalidate core SPF/DMARC.
    critical_mask = df.domain.map(lambda d: raw_info[d]["root_outcome"] == "dns_error" or raw_info[d]["dmarc_outcome"] == "dns_error")
    eligible = df.loc[~critical_mask].copy().reset_index(drop=True)
    excluded = df.loc[critical_mask].copy().reset_index(drop=True)
    excluded["exclusion_reason"] = excluded.domain.map(
        lambda d: ";".join([name for name, out in [("root_txt_dns_error", raw_info[d]["root_outcome"]), ("dmarc_txt_dns_error", raw_info[d]["dmarc_outcome"])] if out == "dns_error"])
    )
    if len(excluded) != 8 or len(eligible) != 992:
        print(f"WARNING: Expected 8 critical DNS-error exclusions and 992 eligible domains; got excluded={len(excluded)}, eligible={len(eligible)}")

    # Attach raw-derived SPF classifications to the eligible records.
    qualifier_map = spf_audit.set_index("domain")["spf_qualifier_class_corrected"]
    eligible["spf_qualifier_class"] = eligible.domain.map(qualifier_map)
    if eligible["spf_qualifier_class"].isna().any():
        raise ValueError("Missing raw-derived SPF qualifier class for one or more eligible domains")

    # Validate CSV presence indicators against raw records for all eligible rows.
    for _, row in eligible.iterrows():
        domain = row.domain
        raw_spf_present = int(len(raw_info[domain]["spf_records"]) > 0)
        raw_dmarc_present = int(len(raw_info[domain]["dmarc_records"]) > 0)
        csv_spf_present = int(pd.to_numeric(pd.Series([row.spf_present]), errors="coerce").iloc[0])
        csv_dmarc_present = int(pd.to_numeric(pd.Series([row.dmarc_present]), errors="coerce").iloc[0])
        if raw_spf_present != csv_spf_present:
            raise ValueError(f"SPF presence mismatch for {domain}: raw={raw_spf_present}, CSV={csv_spf_present}")
        if raw_dmarc_present != csv_dmarc_present:
            raise ValueError(f"DMARC presence mismatch for {domain}: raw={raw_dmarc_present}, CSV={csv_dmarc_present}")

    # Numeric conversion and sentinel treatment.
    for col in COUNT_FEATURES + RATE_FEATURES + BINARY_FEATURES:
        if col not in eligible.columns:
            raise ValueError(f"Required feature column missing from input: {col}")
        eligible[col] = pd.to_numeric(eligible[col], errors="coerce")
    for col in COUNT_FEATURES:
        if (eligible[col].dropna() < 0).any():
            raise ValueError(f"Negative value found in count feature {col}")
    # dmarc_pct=-1 is a sentinel for unavailable/not-applicable, not a real percentage.
    eligible.loc[eligible["dmarc_pct"].eq(-1), "dmarc_pct"] = np.nan
    eligible.loc[pd.to_numeric(eligible["dmarc_present"], errors="coerce").eq(0), "dmarc_pct"] = np.nan
    if ((eligible["dmarc_pct"].dropna() < 0) | (eligible["dmarc_pct"].dropna() > 100)).any():
        raise ValueError("DMARC pct outside 0..100 after sentinel conversion")

    # Normalize DMARC categorical fields and their protocol defaults.
    dmarc_cats = make_dmarc_categories(eligible)
    for col in dmarc_cats.columns:
        eligible[col] = dmarc_cats[col]

    # Candidate features and explicit source-feature audit.
    candidate_source_features = COUNT_FEATURES + RATE_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES
    missing_cols = [c for c in candidate_source_features if c not in eligible.columns]
    if missing_cols:
        raise ValueError(f"Candidate feature columns missing: {missing_cols}")

    # Drop constant/all-missing source features after the valid-row filter.
    retained: list[str] = []
    dropped: dict[str, str] = {}
    for col in candidate_source_features:
        nunique = eligible[col].dropna().nunique()
        if nunique <= 1:
            dropped[col] = "constant or all missing in the 992-row eligible cohort"
        else:
            retained.append(col)

    numeric_counts = [c for c in COUNT_FEATURES if c in retained]
    numeric_rates = [c for c in RATE_FEATURES if c in retained]
    binaries = [c for c in BINARY_FEATURES if c in retained]
    categoricals = [c for c in CATEGORICAL_FEATURES if c in retained]
    if not (numeric_counts or numeric_rates or binaries or categoricals):
        raise ValueError("No varying core security features remain")

    transformers = []
    if numeric_counts:
        count_pipe = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("log1p", FunctionTransformer(safe_log1p, feature_names_out="one-to-one")),
            ("scaler", StandardScaler()),
        ])
        transformers.append(("spf_counts", count_pipe, numeric_counts))
    if numeric_rates:
        rate_pipe = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        transformers.append(("dmarc_rates", rate_pipe, numeric_rates))
    if binaries:
        binary_pipe = SimpleImputer(strategy="most_frequent")
        transformers.append(("binary", binary_pipe, binaries))
    if categoricals:
        categorical_pipe = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        transformers.append(("categorical", categorical_pipe, categoricals))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=True,
        sparse_threshold=0.0,
    )
    X_array = preprocessor.fit_transform(eligible)
    transformed_names = [str(x) for x in preprocessor.get_feature_names_out()]
    X = pd.DataFrame(X_array, columns=transformed_names)

    # Remove exact duplicate encoded columns if a duplicated representation was
    # inadvertently created, and document every removal.
    duplicate_cols = X.columns[X.T.duplicated()].tolist()
    if duplicate_cols:
        X = X.drop(columns=duplicate_cols)
        transformed_names = [c for c in transformed_names if c not in duplicate_cols]

    if X.isna().any().any():
        raise ValueError("NaN values remain in the encoded feature matrix")
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Non-finite values found in the encoded feature matrix")

    # Exports: identifiers/metadata are never part of X.
    matrix = pd.concat([eligible[["domain"]].reset_index(drop=True), X.reset_index(drop=True)], axis=1)
    matrix.to_csv(output_dir / "domain_feature_matrix.csv", index=False)

    metadata_cols = [c for c in METADATA_COLUMNS if c in eligible.columns]
    metadata = eligible[metadata_cols].copy()
    metadata["spf_qualifier_class_corrected"] = eligible["spf_qualifier_class"].values
    metadata.to_csv(output_dir / "domain_modeling_metadata.csv", index=False)
    excluded.to_csv(output_dir / "excluded_dns_critical_error_domains.csv", index=False)

    # Feature selection audit includes source columns, transformations, and rationale.
    audit_rows = []
    group_map = {
        **{c: ("numeric_count", "log1p + median imputation + StandardScaler") for c in COUNT_FEATURES},
        **{c: ("numeric_rate", "-1/absent sentinel -> missing; median imputation + StandardScaler") for c in RATE_FEATURES},
        **{c: ("binary", "most-frequent imputation; retained 0/1") for c in BINARY_FEATURES},
        **{c: ("categorical", "normalized policy/status category; OneHotEncoder") for c in CATEGORICAL_FEATURES},
    }
    for col in candidate_source_features:
        group, transformation = group_map[col]
        if col in dropped:
            audit_rows.append({"source_feature": col, "feature_group": group, "selected": False, "reason": dropped[col], "transformation": "not applied"})
        else:
            audit_rows.append({"source_feature": col, "feature_group": group, "selected": True, "reason": "varies in eligible cohort and retained for core SPF/DMARC posture", "transformation": transformation})
    excluded_reasons = {
        "domain": "identifier only; kept in metadata, never model input",
        "source_industry/source_country/source_population": "post-clustering interpretation only; prevent metadata-driven clusters",
        "source_company_name/source_company_size/source_popularity_rank/tranco_rank/source_year_founded": "organisation or ranking metadata; not primary security posture features",
        "spf_present": "represented by SPF policy class including not_applicable; avoid duplicate presence weighting",
        "spf_record_count": "multiple SPF records represented by explicit multiple_spf_records class",
        "spf_multiple_records": "represented by multiple_spf_records qualifier class; avoid duplicate weighting",
        "spf_all_qualifier": "replaced by raw-DNS-derived spf_qualifier_class to correct 25 missing classifications",
        "spf_redirect_present": "redirect_no_all is represented by raw-DNS-derived SPF qualifier class",
        "spf_dns_lookup_terms_direct": "aggregate overlaps mechanism counts; avoid double-counting SPF DNS terms",
        "dmarc_present": "represented by DMARC policy not_applicable category; avoid duplicate presence weighting",
        "dmarc_record_count": "duplicate of DMARC presence for this sample",
        "dmarc_multiple_records": "constant/unsupported in this sample; no variation",
        "mx_present": "ancillary mail-routing signal, not part of primary SPF/DMARC feature definition",
        "mta_sts_dns_present/tls_rpt_dns_present/bimi_default_dns_present": "optional security controls retained for separate analysis; not part of core SPF/DMARC model",
        "dns_query_error_count/dns_critical_error_count/dns_optional_error_count/dns_critical_status": "data-quality diagnostics, never model inputs",
        "scan_timestamp_utc": "scan metadata, not a posture feature",
        "source_*_snapshot_aug2026": "historical reference snapshots, kept separate from live DNS-derived features",
    }
    for key, reason in excluded_reasons.items():
        audit_rows.append({"source_feature": key, "feature_group": "metadata_or_diagnostic", "selected": False, "reason": reason, "transformation": "not applied"})
    for col in duplicate_cols:
        audit_rows.append({"source_feature": col, "feature_group": "encoded_output", "selected": False, "reason": "exact duplicate encoded column", "transformation": "dropped after encoding"})
    pd.DataFrame(audit_rows).to_csv(output_dir / "feature_selection_audit.csv", index=False)

    joblib.dump(preprocessor, output_dir / "feature_preprocessor.joblib")

    source_counts = df["source_population"].value_counts()
    qualifier_counts = qualifier_counts.sort_values(ascending=False)
    any_optional_error = df.get("dns_optional_error_count", pd.Series(0, index=df.index)).fillna(0).gt(0) | df.get("dns_query_error_count", pd.Series(0, index=df.index)).fillna(0).gt(0)
    optional_error_domains = int((any_optional_error & ~critical_mask).sum())
    write_summary(
        output_dir / "preprocessing_summary.md",
        total=len(df), eligible=len(eligible), excluded=len(excluded),
        source_counts=source_counts, qualifier_counts=qualifier_counts,
        selected_source=retained, transformed_names=list(X.columns),
        raw_reconciled=True, spf_count_checks=raw_spf_count_checks,
        dmarc_count_checks=raw_dmarc_count_checks,
        optional_error_domains=optional_error_domains,
    )

    print("=== SECUREMAILSCOPE FINAL FEATURE PREPARATION ===")
    print(f"Audited CSV rows: {len(df)} | Unique domains: {df.domain.nunique()}")
    print(f"Raw DNS records: {len(raw_map)} | Manifest rows: {len(manifest)} | Domain sets reconciled: yes")
    print(f"SPF record-count checks: {raw_spf_count_checks} | DMARC record-count checks: {raw_dmarc_count_checks}")
    print(f"SPF-present domains classified from raw DNS: {int(qualifier_counts.sum())}")
    print("Corrected SPF qualifier classes:")
    for key, value in qualifier_counts.items():
        print(f"  {key}: {int(value)}")
    print(f"Critical DNS-error domains excluded: {len(excluded)}")
    print(f"Eligible domains prepared: {len(eligible)}")
    print(f"Source features retained: {len(retained)} | Encoded model features: {X.shape[1]}")
    print(f"Feature matrix: {output_dir / 'domain_feature_matrix.csv'}")
    print(f"Summary: {output_dir / 'preprocessing_summary.md'}")
    print("NOTE: Features are prepared and scaled; no clustering algorithm has been trained.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
