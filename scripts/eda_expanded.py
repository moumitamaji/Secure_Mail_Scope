"""Generate final EDA reports for the SecureMailScope expanded DNS dataset.

Expected input:
    data/processed/domain_security_scan_expanded_audited.csv

Outputs:
    reports/eda_final/  (charts, CSV summaries, and Markdown report)

This script performs descriptive analysis only. It does not train clustering models.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STACKSCAN_LABEL = "StackScan large organisations (August 2026 snapshot)"
TRANCO_LABEL = "Tranco general web-domain cohort"
POSTURE_ORDER = ["SPF + DMARC", "SPF only", "DMARC only", "Neither", "Unknown (critical DNS error)"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run final SecureMailScope EDA on the audited expanded dataset.")
    parser.add_argument(
        "--input",
        default="data/processed/domain_security_scan_expanded_audited.csv",
        help="Path to the audited expanded CSV, relative to project root unless absolute.",
    )
    parser.add_argument(
        "--output-dir",
        default="reports/eda_final",
        help="Output folder, relative to project root unless absolute.",
    )
    parser.add_argument(
        "--spf-audit",
        default="reports/preprocessing_final/spf_qualifier_audit.csv",
        help="Raw-DNS-derived SPF qualifier audit created by prepare_features_expanded.py.",
    )
    return parser.parse_args()


def resolve_path(project_root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def display_path(project_root: Path, path: Path) -> str:
    """Prefer portable project-relative paths in generated reports."""
    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return path.name


def require_columns(df: pd.DataFrame, required: list[str]) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(
            "The input CSV is missing required columns: " + ", ".join(missing)
            + ". Make sure you selected domain_security_scan_expanded_audited.csv."
        )


def save_bar(series: pd.Series, title: str, xlabel: str, ylabel: str, path: Path,
             horizontal: bool = False, figsize: tuple[float, float] = (10, 6),
             rotate: int = 0) -> None:
    fig, ax = plt.subplots(figsize=figsize)
    series = series.sort_values(ascending=horizontal)
    if horizontal:
        series.plot(kind="barh", ax=ax)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
    else:
        series.plot(kind="bar", ax=ax)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if rotate:
            ax.tick_params(axis="x", labelrotation=rotate)
    ax.set_title(title, pad=12, weight="bold")
    ax.grid(axis="x" if horizontal else "y", alpha=0.25)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
    input_path = resolve_path(project_root, args.input)
    output_dir = resolve_path(project_root, args.output_dir)
    spf_audit_path = resolve_path(project_root, args.spf_audit)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Could not find input CSV: {input_path}\n"
            "Place domain_security_scan_expanded_audited.csv in data/processed/ "
            "or pass --input with its path."
        )
    if not spf_audit_path.exists():
        raise FileNotFoundError(
            f"Could not find corrected SPF audit: {spf_audit_path}\n"
            "Run scripts/prepare_features_expanded.py first. The final SPF qualifier "
            "chart must use raw-DNS-derived classifications, not the legacy parser column."
        )

    df = pd.read_csv(input_path, low_memory=False)
    spf_audit = pd.read_csv(spf_audit_path, low_memory=False)
    required = [
        "domain", "source_population", "source_industry", "source_country",
        "spf_present", "dmarc_present", "dmarc_policy", "spf_all_qualifier",
        "dns_critical_error_count", "dns_query_error_count",
        "dns_root_txt_outcome", "dns_dmarc_txt_outcome",
    ]
    require_columns(df, required)
    require_columns(
        spf_audit,
        ["domain", "root_txt_outcome", "spf_record_count_raw", "spf_qualifier_class_corrected"],
    )

    # Normalize a few fields without modifying the source CSV.
    df["domain"] = df["domain"].astype("string").str.strip().str.lower()
    spf_audit["domain"] = spf_audit["domain"].astype("string").str.strip().str.lower()
    if df["domain"].duplicated().any() or spf_audit["domain"].duplicated().any():
        raise ValueError("The audited scan and SPF qualifier audit must have unique domain keys.")
    if set(df["domain"]) != set(spf_audit["domain"]):
        missing_audit = sorted(set(df["domain"]) - set(spf_audit["domain"]))[:10]
        extra_audit = sorted(set(spf_audit["domain"]) - set(df["domain"]))[:10]
        raise ValueError(
            "The audited scan and SPF qualifier audit do not contain the same domains. "
            f"Missing from SPF audit: {missing_audit}; extra in SPF audit: {extra_audit}."
        )
    spf_audit["root_txt_outcome"] = spf_audit["root_txt_outcome"].astype("string").str.strip().str.lower()
    df["dns_root_txt_outcome"] = df["dns_root_txt_outcome"].astype("string").str.strip().str.lower()
    audit_join = df[["domain", "dns_root_txt_outcome"]].merge(
        spf_audit[["domain", "root_txt_outcome", "spf_record_count_raw", "spf_qualifier_class_corrected"]],
        on="domain", how="left", validate="one_to_one",
    )
    if not audit_join["dns_root_txt_outcome"].fillna("<NA>").eq(
        audit_join["root_txt_outcome"].fillna("<NA>")
    ).all():
        raise ValueError("The SPF audit root-TXT outcomes do not match the audited scan CSV.")
    raw_spf_counts = pd.to_numeric(audit_join["spf_record_count_raw"], errors="coerce")
    root_query_ok = audit_join["root_txt_outcome"].ne("dns_error")
    raw_spf_observed = root_query_ok & raw_spf_counts.gt(0)
    csv_spf_observed = root_query_ok & pd.to_numeric(df["spf_present"], errors="coerce").eq(1)
    if not raw_spf_observed.equals(csv_spf_observed.reset_index(drop=True)):
        mismatch = audit_join.loc[raw_spf_observed.ne(csv_spf_observed.to_numpy()), "domain"].head(10).tolist()
        raise ValueError(f"Raw-DNS SPF record counts disagree with the audited CSV for domains: {mismatch}")
    if audit_join.loc[csv_spf_observed, "spf_qualifier_class_corrected"].isna().any():
        raise ValueError("The corrected SPF audit has missing classes for one or more observed SPF records.")
    df["spf_qualifier_class_corrected"] = audit_join["spf_qualifier_class_corrected"].to_numpy()

    df["source_population"] = df["source_population"].astype("string").fillna("Unknown source")
    for col in ["source_industry", "source_country", "dmarc_policy", "spf_all_qualifier"]:
        df[col] = df[col].astype("string").str.strip()

    # A critical DNS failure means SPF/DMARC posture is unknown, not absent.
    critical_errors = pd.to_numeric(df["dns_critical_error_count"], errors="coerce").fillna(0).gt(0)
    spf = pd.to_numeric(df["spf_present"], errors="coerce")
    dmarc = pd.to_numeric(df["dmarc_present"], errors="coerce")

    def posture_at(i: int) -> str:
        if bool(critical_errors.iloc[i]) or pd.isna(spf.iloc[i]) or pd.isna(dmarc.iloc[i]):
            return "Unknown (critical DNS error)"
        s, d = int(spf.iloc[i]), int(dmarc.iloc[i])
        if s == 1 and d == 1:
            return "SPF + DMARC"
        if s == 1 and d == 0:
            return "SPF only"
        if s == 0 and d == 1:
            return "DMARC only"
        return "Neither"

    df["live_posture_eda"] = [posture_at(i) for i in range(len(df))]

    # General data-integrity summaries.
    n_rows = len(df)
    unique_domains = int(df["domain"].nunique(dropna=True))
    duplicate_domains = int(df["domain"].duplicated(keep=False).sum())
    population_counts = df["source_population"].value_counts(dropna=False)
    posture_counts = df["live_posture_eda"].value_counts().reindex(POSTURE_ORDER, fill_value=0)
    critical_domain_count = int(critical_errors.sum())
    any_error_count = int(pd.to_numeric(df["dns_query_error_count"], errors="coerce").fillna(0).gt(0).sum())

    # Cohort distribution.
    population_counts.to_csv(output_dir / "cohort_distribution.csv", header=["domain_count"])
    save_bar(population_counts, "Dataset composition by source", "Domain count", "Source population",
             output_dir / "cohort_distribution.png", horizontal=True, figsize=(10, 4))

    # Overall live security posture.
    posture_counts.to_csv(output_dir / "live_posture_counts.csv", header=["domain_count"])
    save_bar(posture_counts, "Live SPF / DMARC posture across all domains", "Posture group", "Domain count",
             output_dir / "live_posture_overall.png", horizontal=True, figsize=(11, 5))

    # Cohort-specific normalized posture: keeps StackScan and Tranco populations distinguishable.
    cohort_posture = pd.crosstab(df["source_population"], df["live_posture_eda"])
    cohort_posture = cohort_posture.reindex(columns=POSTURE_ORDER, fill_value=0)
    cohort_posture.to_csv(output_dir / "cohort_posture_counts.csv")
    cohort_pct = cohort_posture.div(cohort_posture.sum(axis=1).replace(0, np.nan), axis=0).fillna(0) * 100
    cohort_pct.to_csv(output_dir / "cohort_posture_percent.csv")
    fig, ax = plt.subplots(figsize=(12, 5))
    cohort_pct.plot(kind="barh", stacked=True, ax=ax, width=0.65)
    ax.set_title("Security posture by source cohort (100% stacked)", weight="bold", pad=12)
    ax.set_xlabel("Domains (%)")
    ax.set_ylabel("Source population")
    ax.set_xlim(0, 100)
    ax.legend(title="Live posture", bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "cohort_posture_100pct.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Industry analysis applies only to StackScan records with industry metadata.
    org = df[df["source_population"].eq(STACKSCAN_LABEL)].copy()
    org = org[org["source_industry"].notna() & org["source_industry"].ne("")]
    industry_counts = org["source_industry"].value_counts().sort_values(ascending=False)
    industry_counts.to_csv(output_dir / "industry_distribution.csv", header=["domain_count"])
    save_bar(industry_counts, "Organisation sample by industry (StackScan cohort)", "Domain count", "Industry",
             output_dir / "industry_distribution.png", horizontal=True, figsize=(13, 10))

    industry_posture_counts = pd.crosstab(org["source_industry"], org["live_posture_eda"])
    industry_posture_counts = industry_posture_counts.reindex(columns=POSTURE_ORDER, fill_value=0)
    industry_posture_counts = industry_posture_counts.loc[industry_counts.index]
    industry_posture_counts.to_csv(output_dir / "industry_posture_counts.csv")
    industry_posture_pct = industry_posture_counts.div(industry_posture_counts.sum(axis=1).replace(0, np.nan), axis=0).fillna(0) * 100
    industry_posture_pct.to_csv(output_dir / "industry_posture_percent.csv")
    fig, ax = plt.subplots(figsize=(14, 11))
    industry_posture_pct.plot(kind="barh", stacked=True, ax=ax, width=0.78)
    ax.set_title("Email security posture by industry (100% stacked)", weight="bold", pad=12)
    ax.set_xlabel("Domains within industry (%)")
    ax.set_ylabel("Industry")
    ax.set_xlim(0, 100)
    ax.legend(title="Live posture", bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "industry_security_posture_100pct.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Country-level view, limited to the organisation cohort.
    country_counts = org["source_country"].dropna()
    country_counts = country_counts[country_counts.ne("")].value_counts().head(20)
    country_counts.to_csv(output_dir / "top_countries.csv", header=["domain_count"])
    save_bar(country_counts, "Top countries in the StackScan organisation sample", "Domain count", "Country",
             output_dir / "top_countries.png", horizontal=True, figsize=(11, 8))

    # Record-specific summaries use that record type's own query outcome.
    # A root TXT/SPF failure should not invalidate a successful DMARC lookup, and vice versa.
    dmarc_query_ok = df["dns_dmarc_txt_outcome"].astype("string").ne("dns_error")
    dmarc_ok = dmarc_query_ok & dmarc.eq(1)
    dmarc_policy = df.loc[dmarc_ok, "dmarc_policy"].dropna()
    dmarc_policy = dmarc_policy[~dmarc_policy.str.lower().isin(["", "missing", "nan", "none_set"])]
    dmarc_policy_counts = dmarc_policy.value_counts()
    dmarc_policy_counts.to_csv(output_dir / "dmarc_policy_counts.csv", header=["domain_count"])
    save_bar(dmarc_policy_counts, "DMARC policy among observed DMARC records", "Domain count", "DMARC policy",
             output_dir / "dmarc_policy_distribution.png", horizontal=True, figsize=(9, 5))

    # SPF qualifier summaries must use the corrected classes derived from raw DNS.
    # The SPF-specific denominator requires a successful root TXT query and >=1 SPF record;
    # it does not require a successful DMARC query. This is 893/1,000 in this snapshot.
    spf_query_ok = df["dns_root_txt_outcome"].astype("string").ne("dns_error")
    spf_ok = spf_query_ok & spf.eq(1)
    spf_class_order = [
        "~all", "-all", "redirect_no_all", "?all", "multiple_spf_records",
        "malformed_or_unparsed", "no_all_or_redirect",
    ]
    corrected_spf_qualifiers = df.loc[spf_ok, "spf_qualifier_class_corrected"]
    if int(corrected_spf_qualifiers.notna().sum()) != int(spf_ok.sum()):
        raise ValueError("Corrected SPF classes do not cover every SPF-observed domain.")
    spf_qualifier_counts = corrected_spf_qualifiers.value_counts().reindex(spf_class_order, fill_value=0)
    spf_qualifier_counts = spf_qualifier_counts[spf_qualifier_counts.gt(0)]
    if int(spf_qualifier_counts.sum()) != int(spf_ok.sum()):
        raise ValueError(
            f"Corrected SPF qualifier counts total {int(spf_qualifier_counts.sum())}, "
            f"but the root-TXT-observed SPF denominator is {int(spf_ok.sum())}."
        )
    corrected_spf_table = spf_qualifier_counts.rename_axis("spf_qualifier_class").to_frame("domain_count")
    corrected_spf_table.to_csv(output_dir / "spf_qualifier_counts.csv")
    corrected_spf_table.to_csv(output_dir / "spf_qualifier_corrected_counts.csv")
    save_bar(spf_qualifier_counts,
             f"Corrected SPF qualifier classes among observed SPF records (n={int(spf_qualifier_counts.sum()):,})",
             "Domain count", "Corrected SPF qualifier class",
             output_dir / "spf_qualifier_distribution.png", horizontal=True, figsize=(10, 5))

    # Retain the prior parser's 868-row summary as a clearly named legacy audit artifact.
    # It is not the current SPF qualifier result and must not be used for the main chart.
    legacy_spf_qualifier = df.loc[spf_ok, "spf_all_qualifier"].dropna()
    legacy_spf_qualifier = legacy_spf_qualifier[
        ~legacy_spf_qualifier.str.lower().isin(["", "missing", "nan"])
    ]
    legacy_spf_counts = legacy_spf_qualifier.value_counts()
    legacy_spf_counts.to_csv(
        output_dir / "spf_qualifier_counts_legacy_old_parser.csv",
        header=["domain_count"],
    )
    save_bar(legacy_spf_counts, "Legacy SPF qualifier counts (original parser; incomplete)",
             "Domain count", "Legacy SPF qualifier",
             output_dir / "spf_qualifier_distribution_legacy_old_parser.png",
             horizontal=True, figsize=(9, 5))
    if int(legacy_spf_counts.sum()) != 868:
        print(
            "WARNING: Legacy SPF parser total differs from the archived 868 count; "
            f"the current audited data gives {int(legacy_spf_counts.sum())}.",
            file=sys.stderr,
        )

    # DNS outcome profile: explicit DNS protocol outcomes, not the old generic query-error counter.
    outcome_cols = [
        "dns_root_txt_outcome", "dns_dmarc_txt_outcome", "dns_mta_sts_txt_outcome",
        "dns_tls_rpt_txt_outcome", "dns_bimi_default_txt_outcome", "dns_mx_outcome",
    ]
    outcome_rows = []
    for col in outcome_cols:
        if col in df.columns:
            vc = df[col].fillna("missing").value_counts()
            for outcome, count in vc.items():
                outcome_rows.append({"dns_query": col, "outcome": outcome, "domain_count": int(count)})
    outcome_long = pd.DataFrame(outcome_rows)
    outcome_long.to_csv(output_dir / "dns_outcome_counts.csv", index=False)
    if not outcome_long.empty:
        pivot = outcome_long.pivot(index="dns_query", columns="outcome", values="domain_count").fillna(0)
        fig, ax = plt.subplots(figsize=(13, 6))
        pivot.plot(kind="barh", stacked=True, ax=ax, width=0.7)
        ax.set_title("DNS response outcomes by record type", weight="bold", pad=12)
        ax.set_xlabel("Domain count")
        ax.set_ylabel("DNS query")
        ax.legend(title="DNS outcome", bbox_to_anchor=(1.02, 1), loc="upper left")
        ax.grid(axis="x", alpha=0.2)
        fig.tight_layout()
        fig.savefig(output_dir / "dns_outcome_distribution.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

    # Missingness report across the full CSV; annotate that metadata blanks are expected for Tranco.
    missing = df.isna().sum().rename("missing_count").to_frame()
    missing["missing_percent"] = (missing["missing_count"] / max(n_rows, 1) * 100).round(2)
    missing = missing.sort_values(["missing_percent", "missing_count"], ascending=False)
    missing.to_csv(output_dir / "feature_missingness.csv")
    top_missing = missing[missing["missing_count"].gt(0)].head(20).sort_values("missing_percent")
    if not top_missing.empty:
        save_bar(top_missing["missing_percent"], "Columns with the most missing values", "Missing values (%)", "Column",
                 output_dir / "missingness_top20.png", horizontal=True, figsize=(12, 8))

    # Quality review extract to make failed critical lookups easy to inspect.
    quality_cols = [c for c in [
        "domain", "source_population", "source_industry", "source_country",
        "dns_query_error_count", "dns_critical_error_count", "dns_optional_error_count",
        "dns_critical_status", "dns_root_txt_outcome", "dns_dmarc_txt_outcome",
        "spf_present", "dmarc_present",
    ] if c in df.columns]
    error_review = df.loc[
        pd.to_numeric(df["dns_query_error_count"], errors="coerce").fillna(0).gt(0)
        | critical_errors,
        quality_cols,
    ]
    error_review.to_csv(output_dir / "dns_error_review.csv", index=False)

    # Machine-readable tables for cohort and sector interpretation.
    cohort_summary = pd.DataFrame({"domain_count": population_counts})
    cohort_summary["percent_of_dataset"] = (cohort_summary["domain_count"] / max(n_rows, 1) * 100).round(2)
    cohort_summary.to_csv(output_dir / "cohort_summary.csv")

    # Markdown report.
    industry_n = int(org["source_industry"].nunique())
    industry_min = int(industry_counts.min()) if not industry_counts.empty else 0
    industry_max = int(industry_counts.max()) if not industry_counts.empty else 0
    dmarc_total = int(dmarc_ok.sum())
    spf_total = int(spf_ok.sum())
    analysis_population = ~critical_errors
    analysis_rows = int(analysis_population.sum())
    dmarc_analysis_total = int((dmarc_ok & analysis_population).sum())
    spf_analysis_total = int((spf_ok & analysis_population).sum())
    lines = [
        "# SecureMailScope — Final Expanded EDA",
        "",
        f"- Input: `{display_path(project_root, input_path)}`",
        f"- Raw-DNS SPF audit: `{display_path(project_root, spf_audit_path)}`",
        f"- Total rows: **{n_rows:,}**",
        f"- Unique domains: **{unique_domains:,}**",
        f"- Duplicate-domain rows (all rows participating in duplication): **{duplicate_domains:,}**",
        f"- Domains with at least one DNS query error: **{any_error_count:,}**",
        f"- Domains with critical SPF/DMARC DNS errors: **{critical_domain_count:,}**",
        "",
        "## Source cohorts",
    ]
    for label, count in population_counts.items():
        lines.append(f"- {label}: **{int(count):,}** ({count / max(n_rows, 1) * 100:.1f}%)")
    lines += [
        "",
        "## Live posture (critical DNS failures remain unknown)",
    ]
    for label, count in posture_counts.items():
        lines.append(f"- {label}: **{int(count):,}**")
    lines += [
        "",
        "## Organisation / industry cohort",
        f"- StackScan organisation records with industry metadata: **{len(org):,}**",
        f"- Distinct industries: **{industry_n}**",
        f"- Per-industry sample size range: **{industry_min}–{industry_max}**",
        "- Industry comparisons exclude Tranco records because the Tranco cohort has no firmographic labels.",
        "- The StackScan industry sample is deliberately balanced; it should not be interpreted as population-proportional sector prevalence.",
        "",
        "## Record-specific distributions and denominators",
        f"- Domains with an observed DMARC record after a successful `_dmarc` TXT lookup: **{dmarc_total:,} of {n_rows:,}**.",
        f"- Domains with an observed SPF record after a successful root TXT lookup: **{spf_total:,} of {n_rows:,}**.",
        f"- Within the **{analysis_rows:,}-domain primary analysis population**, observed DMARC records: **{dmarc_analysis_total:,}**; observed SPF records: **{spf_analysis_total:,}**.",
        "- SPF qualifier classes are derived from the raw DNS audit (`spf_qualifier_audit.csv`), not the legacy parser field.",
        f"- The corrected SPF qualifier table has **{int(spf_qualifier_counts.sum()):,}** records; the old parser table is retained separately and totals **{int(legacy_spf_counts.sum()):,}**.",
        "- A domain can contribute to an SPF-only or DMARC-only record summary even if the other critical lookup failed and the domain is excluded from the joint 992-domain modelling population.",
        "",
        "## Interpretation cautions",
        "- A successful DNS query with no record is different from `SERVFAIL` or another DNS error.",
        "- Domains with critical DNS errors are labelled `Unknown (critical DNS error)` for combined SPF/DMARC posture.",
        "- Tranco records are general web domains, not verified organisations; do not assign them an industry.",
        "- This EDA is descriptive. It does not create ML clusters or demonstrate exposure causality.",
        "- Historical August 2026 source snapshots are kept separate from the live DNS scan in this analysis.",
        "",
        "## Generated outputs",
        "- `cohort_distribution.png` and `cohort_distribution.csv`",
        "- `live_posture_overall.png` and `live_posture_counts.csv`",
        "- `cohort_posture_100pct.png`, `cohort_posture_counts.csv`, `cohort_posture_percent.csv`",
        "- `industry_distribution.png` and `industry_distribution.csv`",
        "- `industry_security_posture_100pct.png`, `industry_posture_counts.csv`, `industry_posture_percent.csv`",
        "- `top_countries.png` and `top_countries.csv`",
        "- `dmarc_policy_distribution.png` and `dmarc_policy_counts.csv`",
        "- `spf_qualifier_distribution.png` and `spf_qualifier_counts.csv` (raw-DNS corrected classes)",
        "- `spf_qualifier_corrected_counts.csv` (same corrected counts; explicit filename for downstream use)",
        "- `spf_qualifier_counts_legacy_old_parser.csv` and `spf_qualifier_distribution_legacy_old_parser.png` (historical incomplete parser output only)",
        "- `dns_outcome_distribution.png` and `dns_outcome_counts.csv`",
        "- `missingness_top20.png` and `feature_missingness.csv`",
        "- `dns_error_review.csv` and `cohort_summary.csv`",
    ]
    (output_dir / "eda_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("=== SECUREMAILSCOPE FINAL EXPANDED EDA ===")
    print(f"Rows: {n_rows} | Unique domains: {unique_domains} | Duplicate rows: {duplicate_domains}")
    print(f"Domains with any DNS query errors: {any_error_count}")
    print(f"Domains with critical DNS errors: {critical_domain_count}")
    print("\nSource populations:")
    print(population_counts.to_string())
    print("\nLive SPF/DMARC posture:")
    print(posture_counts.to_string())
    print(f"\nStackScan organisation rows: {len(org)} | Industries: {industry_n} | Per-industry range: {industry_min}-{industry_max}")
    print(f"SPF observed: {spf_total}/{n_rows} overall; {spf_analysis_total}/{analysis_rows} in analysis population")
    print(f"DMARC observed: {dmarc_total}/{n_rows} overall; {dmarc_analysis_total}/{analysis_rows} in analysis population")
    print(f"Corrected SPF qualifier classes: {int(spf_qualifier_counts.sum())}; legacy parser: {int(legacy_spf_counts.sum())}")
    print(f"\nEDA outputs saved to: {output_dir}")
    print("Reminder: descriptive EDA only; no clustering models were trained.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
