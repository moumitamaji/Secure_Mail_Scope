"""Prepare an auditable, scaled feature matrix for SecureMailScope clustering.

This script DOES NOT fit a clustering model. It prepares the feature matrix only.
It excludes rows with DNS lookup errors from model fitting while preserving them
in a separate CSV. Source data is never overwritten.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_CANDIDATES = [
    # SPF structure / complexity
    "spf_include_count",
    "spf_a_count",
    "spf_mx_count",
    "spf_ip4_count",
    "spf_ip6_count",
    "spf_exists_count",
    "spf_ptr_count",
    "spf_dns_lookup_terms_direct",
    # DMARC percentage; -1 is a source sentinel and is converted to NaN.
    "dmarc_pct",
]

BINARY_CANDIDATES = [
    "spf_present",
    "spf_multiple_records",
    "spf_redirect_present",
    "dmarc_present",
    "dmarc_multiple_records",
    "dmarc_pct_explicit",
    "dmarc_rua_present",
    "dmarc_ruf_present",
    "mta_sts_dns_present",
    "tls_rpt_dns_present",
    "bimi_default_dns_present",
    "mx_present",
]

CATEGORICAL_CANDIDATES = [
    "spf_all_qualifier",
    "dmarc_policy",
    "dmarc_subdomain_policy",
    "dmarc_adkim",
    "dmarc_aspf",
    "dmarc_fo",
]

METADATA_COLUMNS = [
    "domain",
    "source_company_name",
    "source_industry",
    "source_country",
    "source_company_size",
    "source_popularity_rank",
    "source_year_founded",
    "scan_timestamp_utc",
]

DNS_OUTCOME_COLUMNS = [
    "dns_root_txt_outcome",
    "dns_dmarc_txt_outcome",
    "dns_mta_sts_txt_outcome",
    "dns_tls_rpt_txt_outcome",
    "dns_bimi_default_txt_outcome",
    "dns_mx_outcome",
]

PLACEHOLDERS = {"", "nan", "none", "null", "<na>"}


def normalise_category(series: pd.Series) -> pd.Series:
    values = series.astype("string").str.strip().str.lower()
    return values.mask(values.isin(PLACEHOLDERS), pd.NA)


def detect_dns_error_rows(df: pd.DataFrame) -> pd.Series:
    bad = pd.Series(False, index=df.index)
    if "dns_query_error_count" in df.columns:
        errors = pd.to_numeric(df["dns_query_error_count"], errors="coerce").fillna(0)
        bad |= errors.gt(0)
    for col in DNS_OUTCOME_COLUMNS:
        if col in df.columns:
            bad |= normalise_category(df[col]).eq("dns_error").fillna(False)
    return bad


def unique_non_missing_count(series: pd.Series) -> int:
    return int(series.dropna().nunique())


def safe_name(name: str) -> str:
    return name.replace("__", "_").replace(" ", "_")


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare SecureMailScope ML features.")
    parser.add_argument(
        "--input",
        default="data/processed/domain_security_scan_audited.csv",
        help="Input audited CSV (relative to project root unless absolute).",
    )
    parser.add_argument(
        "--output-dir",
        default="reports/preprocessing",
        help="Directory for preprocessing reports and feature files.",
    )
    args = parser.parse_args()

    project_root = Path.cwd()
    input_path = Path(args.input)
    if not input_path.is_absolute():
        input_path = project_root / input_path
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = project_root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        print(f"ERROR: Input file not found: {input_path}", file=sys.stderr)
        print("Check that you are running this command from the SecureMailScope project root.", file=sys.stderr)
        return 1

    df = pd.read_csv(input_path)
    if "domain" not in df.columns:
        print("ERROR: Input CSV must contain a 'domain' column.", file=sys.stderr)
        return 1
    if df["domain"].duplicated().any():
        duplicates = df.loc[df["domain"].duplicated(keep=False), "domain"].astype(str).tolist()
        print(f"ERROR: Duplicate domain rows found: {duplicates[:10]}", file=sys.stderr)
        print("Resolve duplicate scans before creating the clustering matrix.", file=sys.stderr)
        return 1

    # Handle the source's explicit sentinel. -1 is not a valid DMARC pct value.
    if "dmarc_pct" in df.columns:
        df["dmarc_pct"] = pd.to_numeric(df["dmarc_pct"], errors="coerce")
        sentinel_count = int(df["dmarc_pct"].eq(-1).sum())
        df.loc[df["dmarc_pct"].eq(-1), "dmarc_pct"] = np.nan
    else:
        sentinel_count = 0

    # For absent records, policy values like "missing" mean not applicable.
    # If a record is present but the parser value is blank/"missing", retain an
    # explicit unknown category instead of pretending the policy is absent.
    if "spf_present" in df.columns and "spf_all_qualifier" in df.columns:
        spf_present = pd.to_numeric(df["spf_present"], errors="coerce")
        q = normalise_category(df["spf_all_qualifier"])
        q = q.mask(spf_present.eq(0), "not_applicable")
        q = q.mask(spf_present.eq(1) & q.isna(), "unknown")
        q = q.mask(q.eq("missing"), "unknown")
        df["spf_all_qualifier"] = q.fillna("unknown")

    dmarc_policy_cols = [
        "dmarc_policy",
        "dmarc_subdomain_policy",
        "dmarc_adkim",
        "dmarc_aspf",
        "dmarc_fo",
    ]
    if "dmarc_present" in df.columns:
        dmarc_present = pd.to_numeric(df["dmarc_present"], errors="coerce")
        for col in dmarc_policy_cols:
            if col not in df.columns:
                continue
            values = normalise_category(df[col])
            values = values.mask(dmarc_present.eq(0), "not_applicable")
            values = values.mask(dmarc_present.eq(1) & (values.isna() | values.eq("missing")), "unknown")
            df[col] = values.fillna("unknown")

    # Rows with any DNS lookup error cannot safely be interpreted as records
    # being absent. Preserve them separately and exclude them from this fit set.
    dns_error_mask = detect_dns_error_rows(df)
    excluded = df.loc[dns_error_mask].copy()
    eligible = df.loc[~dns_error_mask].copy()
    excluded_path = output_dir / "excluded_dns_error_domains.csv"
    excluded.to_csv(excluded_path, index=False)

    if len(eligible) < 3:
        print(f"ERROR: Only {len(eligible)} DNS-complete rows remain; need at least 3 for preparation.", file=sys.stderr)
        return 1

    candidate_cols = [
        c for c in NUMERIC_CANDIDATES + BINARY_CANDIDATES + CATEGORICAL_CANDIDATES
        if c in eligible.columns
    ]
    missing_candidate_cols = [
        c for c in NUMERIC_CANDIDATES + BINARY_CANDIDATES + CATEGORICAL_CANDIDATES
        if c not in eligible.columns
    ]

    # Convert candidate numeric and binary columns safely.
    for col in NUMERIC_CANDIDATES + BINARY_CANDIDATES:
        if col in eligible.columns:
            eligible[col] = pd.to_numeric(eligible[col], errors="coerce")

    # Drop features that have no variation in the DNS-complete fit cohort.
    retained: list[str] = []
    dropped_constant: list[str] = []
    for col in candidate_cols:
        if unique_non_missing_count(eligible[col]) <= 1:
            dropped_constant.append(col)
        else:
            retained.append(col)

    numeric_features = [
        c for c in retained if c in NUMERIC_CANDIDATES or c in BINARY_CANDIDATES
    ]
    categorical_features = [c for c in retained if c in CATEGORICAL_CANDIDATES]

    if not numeric_features and not categorical_features:
        print("ERROR: No varying candidate security features remain.", file=sys.stderr)
        return 1

    transformers = []
    if numeric_features:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric_pipeline, numeric_features))
    if categorical_features:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("categorical", categorical_pipeline, categorical_features))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop", verbose_feature_names_out=True)
    X_array = preprocessor.fit_transform(eligible)
    feature_names = preprocessor.get_feature_names_out()
    X = pd.DataFrame(X_array, columns=[safe_name(x) for x in feature_names], index=eligible.index)

    # Remove any exact duplicate encoded columns (rare, but protects against
    # accidental duplicate weighting after one-hot encoding/imputation).
    duplicate_mask = X.T.duplicated(keep="first")
    dropped_duplicate_encoded = X.columns[duplicate_mask].tolist()
    X = X.loc[:, ~duplicate_mask]

    matrix = pd.concat([eligible[["domain"]], X], axis=1)
    matrix_path = output_dir / "domain_feature_matrix.csv"
    matrix.to_csv(matrix_path, index=False)

    metadata_cols = [c for c in METADATA_COLUMNS if c in eligible.columns]
    metadata = eligible[metadata_cols].copy()
    metadata_path = output_dir / "domain_modeling_metadata.csv"
    metadata.to_csv(metadata_path, index=False)

    all_feature_rows = []
    for col in candidate_cols:
        all_feature_rows.append({
            "feature": col,
            "role": "numeric_or_binary" if col in NUMERIC_CANDIDATES + BINARY_CANDIDATES else "categorical",
            "retained": col in retained,
            "non_missing_unique_values_in_eligible_rows": unique_non_missing_count(eligible[col]),
            "reason_if_dropped": "constant_or_all_missing_in_current_fit_sample" if col in dropped_constant else "",
        })
    feature_audit_path = output_dir / "feature_selection_audit.csv"
    pd.DataFrame(all_feature_rows).to_csv(feature_audit_path, index=False)

    summary_lines = [
        "# SecureMailScope preprocessing summary",
        "",
        f"- Input file: `{input_path}`",
        f"- Original rows: {len(df)}",
        f"- DNS-error rows excluded from model preparation: {len(excluded)}",
        f"- DNS-complete rows prepared: {len(eligible)}",
        f"- DMARC `pct=-1` sentinels converted to missing: {sentinel_count}",
        f"- Candidate features present in input: {len(candidate_cols)}",
        f"- Candidate features retained before encoding: {len(retained)}",
        f"- Constant/all-missing features dropped: {len(dropped_constant)}",
        f"- Encoded features produced: {X.shape[1]}",
        "",
        "## Retained source features",
        *[f"- `{c}`" for c in retained],
        "",
        "## Dropped constant/all-missing features",
        *([f"- `{c}`" for c in dropped_constant] or ["- None"]),
        "",
        "## Input columns not found",
        *([f"- `{c}`" for c in missing_candidate_cols] or ["- None"]),
        "",
        "## Output files",
        f"- Feature matrix: `{matrix_path}`",
        f"- Metadata kept separate: `{metadata_path}`",
        f"- Excluded DNS-error rows: `{excluded_path}`",
        f"- Feature selection audit: `{feature_audit_path}`",
        "",
        "## Important interpretation notes",
        "- Domain names and organisation metadata are not model input features.",
        "- DNS-error rows are excluded, not converted to confirmed absence.",
        "- `dmarc_pct=-1` is treated as a missing-value sentinel.",
        "- Numeric features are median-imputed and standardized.",
        "- Categorical features are one-hot encoded; unseen future categories are ignored by the encoder.",
        "- Constant features are detected from the current DNS-complete sample and dropped automatically.",
        "- This is a pilot preprocessing output, not evidence of final clusters or model performance.",
    ]
    summary_path = output_dir / "preprocessing_summary.md"
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print("=== SECUREMAILSCOPE FEATURE PREPARATION ===")
    print(f"Input rows: {len(df)}")
    print(f"DNS-error rows excluded: {len(excluded)}")
    print(f"DNS-complete rows prepared: {len(eligible)}")
    print(f"DMARC pct=-1 sentinels converted to NaN: {sentinel_count}")
    print(f"Retained source features: {len(retained)}")
    print(f"Dropped constant/all-missing features: {len(dropped_constant)}")
    print(f"Encoded ML features: {X.shape[1]}")
    print(f"Feature matrix: {matrix_path}")
    print(f"Summary: {summary_path}")
    print("NOTE: This script prepares features only; it does not train clustering models.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
