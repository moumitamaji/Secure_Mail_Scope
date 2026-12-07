#!/usr/bin/env python3
"""Create SecureMailScope's single rule-based compliance-score quantile baseline.

This is a transparent project-specific posture heuristic, not a certification,
legal compliance determination, or calibrated security-risk probability.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, kruskal


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "domain_security_scan_expanded_audited.csv"
SPF_AUDIT_PATH = ROOT / "reports" / "preprocessing_final" / "spf_qualifier_audit.csv"
KMEANS_PATH = ROOT / "reports" / "clustering_kmeans" / "assignments_standard_preprocessed.csv"
WARD_PATH = ROOT / "reports" / "final_validation" / "refitted_Ward_standard_k8_assignments.csv"
DBSCAN_PATH = ROOT / "reports" / "clustering_dbscan" / "dbscan_candidate_assignments.csv"
OUT_DIR = ROOT / "reports" / "compliance_baseline"

# Explicit, inspectable scoring rubric. Component maxima sum to 100.
SCORE_WEIGHTS = {
    "SPF record present": 15,
    "Single SPF record": 5,
    "SPF qualifier strength": 20,
    "Single DMARC record": 5,
    "DMARC policy": 25,
    "DMARC subdomain policy": 10,
    "DMARC policy coverage (pct)": 10,
    "DMARC aggregate reporting (rua)": 5,
    "DKIM/SPF alignment strictness": 5,
}
SPF_QUALIFIER_POINTS = {
    "-all": 20.0,
    "~all": 12.0,
    "?all": 6.0,
    "redirect_no_all": 8.0,
    "no_all_or_redirect": 4.0,
    "multiple_spf_records": 0.0,
    "malformed_or_unparsed": 0.0,
    "not_applicable": 0.0,
}
DMARC_POLICY_POINTS = {"reject": 25.0, "quarantine": 18.0, "none": 7.0}
DMARC_SUBDOMAIN_POINTS = {"reject": 10.0, "quarantine": 7.0, "none": 3.0}


def require_columns(df: pd.DataFrame, columns: Iterable[str], label: str) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{label} is missing required columns: {', '.join(missing)}")


def as_binary(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(0).clip(0, 1)


def build_score(df: pd.DataFrame, spf_audit: pd.DataFrame) -> pd.DataFrame:
    require_columns(
        df,
        [
            "domain", "dns_critical_status", "spf_present", "spf_record_count",
            "dmarc_present", "dmarc_record_count", "dmarc_policy",
            "dmarc_subdomain_policy", "dmarc_pct", "dmarc_rua_present",
            "dmarc_adkim", "dmarc_aspf", "dmarc_multiple_records",
            "source_population", "source_industry", "source_country", "scan_timestamp_utc",
        ],
        "Audited expanded dataset",
    )
    require_columns(spf_audit, ["domain", "spf_qualifier_class_corrected"], "SPF qualifier audit")

    # DNS-critical errors are excluded; absence is scored only when DNS was observable.
    eligible = df.loc[df["dns_critical_status"].astype(str).str.lower().eq("observed")].copy()
    if eligible["domain"].duplicated().any():
        raise ValueError("Eligible audited dataset contains duplicate domains.")

    spf_lookup = spf_audit[["domain", "spf_qualifier_class_corrected"]].drop_duplicates("domain")
    eligible = eligible.merge(spf_lookup, on="domain", how="left", validate="one_to_one")
    eligible["spf_qualifier_class_corrected"] = (
        eligible["spf_qualifier_class_corrected"].fillna("not_applicable").astype(str).str.strip().str.lower()
    )

    spf_present = as_binary(eligible["spf_present"])
    dmarc_present = as_binary(eligible["dmarc_present"])
    spf_count = pd.to_numeric(eligible["spf_record_count"], errors="coerce")
    dmarc_count = pd.to_numeric(eligible["dmarc_record_count"], errors="coerce")
    dmarc_policy = eligible["dmarc_policy"].fillna("missing").astype(str).str.strip().str.lower()
    sub_policy = eligible["dmarc_subdomain_policy"].fillna("missing").astype(str).str.strip().str.lower()

    # SPF: presence, one-record check, then corrected qualifier class.
    eligible["score_spf_presence"] = spf_present * 15.0
    eligible["score_spf_single_record"] = (
        (spf_present.eq(1) & spf_count.eq(1)).astype(float) * 5.0
    )
    eligible["score_spf_qualifier"] = eligible["spf_qualifier_class_corrected"].map(SPF_QUALIFIER_POINTS).fillna(0.0)
    eligible.loc[spf_present.eq(0), "score_spf_qualifier"] = 0.0

    # DMARC: duplicate-record check and graduated p= policy points.
    eligible["score_dmarc_single_record"] = (
        (dmarc_present.eq(1) & dmarc_count.eq(1) & pd.to_numeric(eligible["dmarc_multiple_records"], errors="coerce").fillna(0).eq(0)).astype(float) * 5.0
    )
    eligible["score_dmarc_policy"] = dmarc_policy.map(DMARC_POLICY_POINTS).fillna(0.0)
    eligible.loc[dmarc_present.eq(0), "score_dmarc_policy"] = 0.0

    # An unset subdomain policy inherits the main DMARC policy in this rubric.
    inherited_sub = sub_policy.eq("not_set")
    sub_points = sub_policy.map(DMARC_SUBDOMAIN_POINTS)
    inherited_points = dmarc_policy.map(DMARC_SUBDOMAIN_POINTS)
    sub_points = sub_points.where(~inherited_sub, inherited_points)
    eligible["score_dmarc_subdomain_policy"] = sub_points.fillna(0.0)
    eligible.loc[dmarc_present.eq(0), "score_dmarc_subdomain_policy"] = 0.0

    # pct is the DMARC policy rollout percentage in the parsed record. -1/missing
    # is treated as unknown/not applicable, not as a successful 100% value.
    pct = pd.to_numeric(eligible["dmarc_pct"], errors="coerce")
    valid_pct = dmarc_present.eq(1) & pct.between(0, 100, inclusive="both")
    eligible["score_dmarc_pct"] = 0.0
    eligible.loc[valid_pct, "score_dmarc_pct"] = pct.loc[valid_pct] / 10.0

    eligible["score_dmarc_rua"] = (dmarc_present.eq(1) & as_binary(eligible["dmarc_rua_present"]).eq(1)).astype(float) * 5.0

    # Strict alignment receives the full component points; relaxed alignment
    # receives partial points. Missing/not-applicable settings receive zero.
    def alignment_points(value: object) -> float:
        value = str(value).strip().lower()
        if value in {"s", "strict"}:
            return 2.5
        if value in {"r", "relaxed"}:
            return 1.5
        return 0.0

    eligible["score_alignment"] = 0.0
    eligible.loc[dmarc_present.eq(1), "score_alignment"] = (
        eligible.loc[dmarc_present.eq(1), "dmarc_adkim"].map(alignment_points)
        + eligible.loc[dmarc_present.eq(1), "dmarc_aspf"].map(alignment_points)
    )

    score_components = [
        "score_spf_presence", "score_spf_single_record", "score_spf_qualifier",
        "score_dmarc_single_record", "score_dmarc_policy", "score_dmarc_subdomain_policy",
        "score_dmarc_pct", "score_dmarc_rua", "score_alignment",
    ]
    eligible["baseline_compliance_score"] = eligible[score_components].sum(axis=1).clip(0, 100).round(2)

    # Tie-preserving quantile thresholds: equal scores are never split across bands.
    q25, q50, q75 = eligible["baseline_compliance_score"].quantile([0.25, 0.50, 0.75]).tolist()
    thresholds = {"q25": float(q25), "q50": float(q50), "q75": float(q75)}
    score = eligible["baseline_compliance_score"]
    eligible["score_quantile_band"] = np.select(
        [score.le(q25), score.le(q50), score.le(q75)],
        ["Q1 - lowest score", "Q2 - lower-middle", "Q3 - upper-middle"],
        default="Q4 - highest score",
    )
    eligible["score_percentile_rank"] = score.rank(method="average", pct=True).mul(100).round(2)

    return eligible, thresholds


def load_assignment(path: Path, candidate_name: str) -> pd.DataFrame | None:
    if not path.exists():
        print(f"[WARNING] Optional assignment file not found: {path}")
        return None
    a = pd.read_csv(path)
    require_columns(a, ["domain", "cluster"], candidate_name)
    a = a[["domain", "cluster"]].drop_duplicates("domain")
    a["cluster"] = a["cluster"].astype(str)
    if candidate_name == "DBSCAN" and "-1" in set(a["cluster"]):
        a["cluster"] = a["cluster"].replace({"-1": "Noise (-1)"})
    a = a.rename(columns={"cluster": "group"})
    a["candidate"] = candidate_name
    return a


def load_dbscan_assignment(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        print(f"[WARNING] Optional DBSCAN assignment file not found: {path}")
        return None
    d = pd.read_csv(path)
    required = ["feature_variant", "min_samples", "eps", "domain", "cluster"]
    require_columns(d, required, "DBSCAN candidate assignments")
    mask = (
        d["feature_variant"].astype(str).eq("standard_preprocessed")
        & pd.to_numeric(d["min_samples"], errors="coerce").eq(10)
        & np.isclose(pd.to_numeric(d["eps"], errors="coerce"), 1.8376, atol=0.0002)
    )
    chosen = d.loc[mask, ["domain", "cluster"]].drop_duplicates("domain").copy()
    if chosen.empty:
        print("[WARNING] Expected DBSCAN standard candidate (min_samples=10, eps≈1.8376) not found.")
        return None
    chosen["group"] = chosen["cluster"].astype(str).replace({"-1": "Noise (-1)"})
    chosen["candidate"] = "DBSCAN standard"
    return chosen[["domain", "group", "candidate"]]


def cramers_v(table: pd.DataFrame) -> tuple[float, float]:
    if table.empty or min(table.shape) < 2:
        return float("nan"), float("nan")
    chi2, p, _, _ = chi2_contingency(table, correction=False)
    n = table.to_numpy().sum()
    denom = n * max(1, min(table.shape) - 1)
    return (math.sqrt(chi2 / denom) if denom else float("nan")), float(p)


def summarize_clusters(scored: pd.DataFrame, assignments: list[pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    group_rows: list[dict] = []
    separation_rows: list[dict] = []
    crosstabs: list[pd.DataFrame] = []

    for assignment in assignments:
        merged = scored[["domain", "baseline_compliance_score", "score_quantile_band"]].merge(
            assignment, on="domain", how="inner", validate="one_to_one"
        )
        if merged.empty:
            continue
        grouped_values = []
        for group, g in merged.groupby("group", sort=True):
            vals = g["baseline_compliance_score"].astype(float)
            grouped_values.append(vals.to_numpy())
            group_rows.append({
                "candidate": assignment["candidate"].iloc[0],
                "group": group,
                "domain_count": int(len(g)),
                "mean_score": round(float(vals.mean()), 2),
                "median_score": round(float(vals.median()), 2),
                "std_score": round(float(vals.std(ddof=1)) if len(g) > 1 else 0.0, 2),
                "q25_score": round(float(vals.quantile(0.25)), 2),
                "q75_score": round(float(vals.quantile(0.75)), 2),
                "min_score": round(float(vals.min()), 2),
                "max_score": round(float(vals.max()), 2),
            })
        medians = merged.groupby("group")["baseline_compliance_score"].median()
        # Descriptive between-group variance share (eta-squared).
        overall = merged["baseline_compliance_score"].mean()
        ss_total = float(((merged["baseline_compliance_score"] - overall) ** 2).sum())
        ss_between = 0.0
        for _, g in merged.groupby("group"):
            ss_between += len(g) * float((g["baseline_compliance_score"].mean() - overall) ** 2)
        eta_sq = ss_between / ss_total if ss_total > 0 else 0.0
        h_stat, h_p = (float("nan"), float("nan"))
        if len(grouped_values) >= 2 and all(len(v) > 0 for v in grouped_values):
            try:
                h, p = kruskal(*grouped_values, nan_policy="omit")
                h_stat, h_p = float(h), float(p)
            except ValueError:
                pass
        xtab = pd.crosstab(merged["group"], merged["score_quantile_band"])
        cv, chi_p = cramers_v(xtab)
        candidate = str(assignment["candidate"].iloc[0])
        separation_rows.append({
            "candidate": candidate,
            "domains_compared": int(len(merged)),
            "groups_including_noise_if_any": int(merged["group"].nunique()),
            "median_score_range": round(float(medians.max() - medians.min()), 2),
            "between_group_eta_squared": round(float(eta_sq), 4),
            "kruskal_wallis_H": round(h_stat, 4) if np.isfinite(h_stat) else np.nan,
            "kruskal_wallis_p_value": h_p,
            "quantile_vs_group_cramers_v": round(cv, 4) if np.isfinite(cv) else np.nan,
            "quantile_vs_group_chi_square_p_value": chi_p,
            "note": "Exploratory separation of the custom baseline score; not independent ground-truth validation.",
        })
        xtab = xtab.reset_index().rename(columns={"group": "group"})
        xtab.insert(0, "candidate", candidate)
        crosstabs.append(xtab)

    groups_df = pd.DataFrame(group_rows)
    separation_df = pd.DataFrame(separation_rows)
    crosstab_df = pd.concat(crosstabs, ignore_index=True) if crosstabs else pd.DataFrame()
    return groups_df, separation_df, crosstab_df


def write_charts(scored: pd.DataFrame, group_profiles: pd.DataFrame, out_dir: Path) -> None:
    # Overall distribution and score quantile bands.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].hist(scored["baseline_compliance_score"], bins=20, edgecolor="black", alpha=0.8)
    axes[0].set_title("Single baseline score distribution")
    axes[0].set_xlabel("Rule-based posture score (0–100)")
    axes[0].set_ylabel("Domain count")
    bands = scored["score_quantile_band"].value_counts().reindex(
        ["Q1 - lowest score", "Q2 - lower-middle", "Q3 - upper-middle", "Q4 - highest score"], fill_value=0
    )
    axes[1].bar(["Q1", "Q2", "Q3", "Q4"], bands.values)
    axes[1].set_title("Tie-preserving score quantile bands")
    axes[1].set_xlabel("Score band")
    axes[1].set_ylabel("Domain count")
    fig.tight_layout()
    fig.savefig(out_dir / "baseline_score_distribution.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    if not group_profiles.empty:
        candidates = list(group_profiles["candidate"].unique())
        for candidate in candidates:
            g = group_profiles.loc[group_profiles["candidate"].eq(candidate)].copy()
            g = g.sort_values("median_score")
            fig, ax = plt.subplots(figsize=(max(8, len(g) * 0.9), 4.8))
            ax.bar(g["group"], g["median_score"], yerr=None, alpha=0.85)
            ax.set_title(f"Baseline score by {candidate} groups")
            ax.set_xlabel("Cluster / group")
            ax.set_ylabel("Median baseline score (0–100)")
            ax.tick_params(axis="x", rotation=35)
            fig.tight_layout()
            safe = candidate.lower().replace(" ", "_")
            fig.savefig(out_dir / f"score_by_{safe}.png", dpi=180, bbox_inches="tight")
            plt.close(fig)


def write_report(
    out_dir: Path,
    scored: pd.DataFrame,
    thresholds: dict[str, float],
    group_profiles: pd.DataFrame,
    separation: pd.DataFrame,
    sector_profile: pd.DataFrame,
    assignment_names: list[str],
) -> None:
    bands = scored["score_quantile_band"].value_counts().reindex(
        ["Q1 - lowest score", "Q2 - lower-middle", "Q3 - upper-middle", "Q4 - highest score"], fill_value=0
    )
    component_columns = [
        c for c in scored.columns
        if c.startswith("score_")
        and c != "score_percentile_rank"
        and pd.api.types.is_numeric_dtype(scored[c])
    ]
    component_maxima = {
        "score_spf_presence": 15, "score_spf_single_record": 5, "score_spf_qualifier": 20,
        "score_dmarc_single_record": 5, "score_dmarc_policy": 25,
        "score_dmarc_subdomain_policy": 10, "score_dmarc_pct": 10,
        "score_dmarc_rua": 5, "score_alignment": 5,
    }
    mean_components = scored[component_columns].mean().round(2)

    lines = [
        "# SecureMailScope — Single Compliance-Score Quantile Baseline",
        "",
        "## Scope and data eligibility",
        f"- Audited source rows: **{len(scored) + int((scored.attrs.get('excluded_count', 0)))}**",
        f"- Domains with observed critical SPF/DMARC DNS outcomes scored: **{len(scored)}**",
        "- Rows with critical DNS uncertainty are excluded, not assigned a zero score.",
        "- Source cohort, industry, country, company name, domain text, and cluster labels are not score inputs.",
        "",
        "## Score definition",
        "The mandatory single baseline is a project-specific, rule-based **0–100 posture score**. It is a transparent comparison baseline, not an externally certified compliance standard, legal determination, or calibrated probability of security.",
        "",
        "| Component | Maximum points | Rule summary |",
        "|---|---:|---|",
        "| SPF record present | 15 | 15 when SPF is observed present; otherwise 0 |",
        "| Single SPF record | 5 | 5 when exactly one SPF record is observed; otherwise 0 |",
        "| SPF qualifier strength | 20 | -all 20; ~all 12; ?all 6; redirect without all 8; no all/redirect 4; multiple/malformed 0 |",
        "| Single DMARC record | 5 | 5 when one DMARC record is observed; otherwise 0 |",
        "| DMARC policy | 25 | reject 25; quarantine 18; none 7; absent/unknown 0 |",
        "| DMARC subdomain policy | 10 | reject 10; quarantine 7; none 3; not_set inherits main policy; absent/unknown 0 |",
        "| DMARC pct coverage | 10 | 0.1 point per configured percentage point (0–100); missing/not applicable 0 |",
        "| DMARC aggregate reporting (rua) | 5 | 5 when an RUA destination is observed; otherwise 0 |",
        "| DKIM/SPF alignment strictness | 5 | Each strict alignment 2.5; each relaxed alignment 1.5; missing 0 |",
        "| **Total** | **100** | Components are summed and bounded to 0–100 |",
        "",
        "The SPF qualifier class is taken from the corrected raw-DNS-derived audit file, not the older parser column. The DMARC subdomain value `not_set` is treated as inheritance from the main DMARC policy for this baseline.",
        "",
        "## Single-score quantile baseline",
        f"- 25th percentile threshold: **{thresholds['q25']:.2f}**",
        f"- 50th percentile threshold (median): **{thresholds['q50']:.2f}**",
        f"- 75th percentile threshold: **{thresholds['q75']:.2f}**",
        "- Ties are kept together; quantile bands may therefore not contain exactly 25% each.",
        "",
        "| Band | Interpretation | Domains | Share |",
        "|---|---|---:|---:|",
    ]
    labels = [
        ("Q1 - lowest score", "Lowest baseline-score band"),
        ("Q2 - lower-middle", "Lower-middle baseline-score band"),
        ("Q3 - upper-middle", "Upper-middle baseline-score band"),
        ("Q4 - highest score", "Highest baseline-score band"),
    ]
    for key, label in labels:
        count = int(bands.get(key, 0))
        lines.append(f"| {key.split(' ')[0]} | {label} | {count} | {count / len(scored) * 100:.1f}% |")

    lines += [
        "",
        "## Average score-component contribution",
        "| Component | Mean points awarded |",
        "|---|---:|",
    ]
    pretty = {
        "score_spf_presence": "SPF record present", "score_spf_single_record": "Single SPF record",
        "score_spf_qualifier": "SPF qualifier strength", "score_dmarc_single_record": "Single DMARC record",
        "score_dmarc_policy": "DMARC policy", "score_dmarc_subdomain_policy": "DMARC subdomain policy",
        "score_dmarc_pct": "DMARC pct coverage", "score_dmarc_rua": "DMARC aggregate reporting (rua)",
        "score_alignment": "DKIM/SPF alignment strictness",
    }
    for c in component_columns:
        lines.append(f"| {pretty.get(c, c)} | {mean_components[c]:.2f} |")

    lines += [
        "",
        "## Exposure-score separation between existing groups",
        "The baseline score is compared post hoc against the saved K-Means, Ward, and DBSCAN assignments. Scores are not model inputs in these clustering runs. These are descriptive comparisons, not independent validation against a ground-truth exposure label.",
        "",
        "| Candidate | Groups | Median score range | Between-group eta-squared | Kruskal p-value | Quantile/group Cramér's V |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    if separation.empty:
        lines.append("| No cluster assignment files found | — | — | — | — | — |")
    else:
        for _, r in separation.iterrows():
            pval = "n/a" if pd.isna(r["kruskal_wallis_p_value"]) else f"{r['kruskal_wallis_p_value']:.3g}"
            cv = "n/a" if pd.isna(r["quantile_vs_group_cramers_v"]) else f"{r['quantile_vs_group_cramers_v']:.3f}"
            lines.append(
                f"| {r['candidate']} | {int(r['groups_including_noise_if_any'])} | {r['median_score_range']:.2f} | {r['between_group_eta_squared']:.3f} | {pval} | {cv} |"
            )
    lines += [
        "",
        "### How to read separation statistics",
        "- Median score range is the difference between the highest and lowest group median.",
        "- Between-group eta-squared is the share of score variance associated with group membership in this dataset.",
        "- Kruskal–Wallis tests whether group score distributions differ; a small p-value does not establish practical importance or causation.",
        "- Cramér's V describes association between cluster membership and score-quantile band.",
        "- For DBSCAN, noise (-1) is retained as a separate descriptive group, not as a malicious/insecure class.",
        "",
        "## Sector / organisation-type summary",
        "Industry summaries are generated only for the StackScan organisation cohort. The source sample was deliberately stratified at 40 organisations per industry, so these numbers are sample comparisons, not population prevalence estimates. Tranco entries are not verified organisations and are excluded from sector statistics.",
        "",
        "| Industry | Domains | Mean score | Median score | Q1 lowest-score share | Q4 highest-score share |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    if sector_profile.empty:
        lines.append("| Industry profile unavailable | — | — | — | — | — |")
    else:
        for _, r in sector_profile.sort_values("industry").iterrows():
            lines.append(
                f"| {r['industry']} | {int(r['domain_count'])} | {r['mean_score']:.2f} | {r['median_score']:.2f} | {r['q1_share_pct']:.1f}% | {r['q4_share_pct']:.1f}% |"
            )

    lines += [
        "",
        "## Limitations and responsible interpretation",
        "- This weighted score is a project-defined baseline. The weights are explicit design choices, not an official SPF/DMARC compliance formula.",
        "- A higher score means a stronger configuration under this rubric only; it does not prove a domain is secure, compliant, trustworthy, or free from spoofing.",
        "- SPF and DMARC are only part of email security. The score does not validate record syntax end-to-end, DNS propagation, sending-source inventories, DKIM signing, TLS policy retrieval, or operational enforcement.",
        "- RUA reporting receives points for monitoring visibility; reporting presence is not itself an enforcement policy.",
        "- The score is based on a time-specific DNS snapshot; results can change as DNS records change.",
        "- Cluster/industry comparisons are post-hoc descriptions. Industry and source cohort are not included in the score.",
        "- The score should not be presented as a malicious-domain probability or a legal/compliance certification.",
        "",
        "## Generated files",
        "- `domain_compliance_score.csv`: one score and score breakdown per eligible domain, with quantile band.",
        "- `score_quantile_summary.csv`: score cut points and band counts.",
        "- `score_by_cluster.csv`: score distributions within K-Means, Ward, and DBSCAN groups.",
        "- `exposure_separation_statistics.csv`: between-group score separation statistics.",
        "- `cluster_score_quantile_crosstab.csv`: cluster-by-score-band counts.",
        "- `score_by_industry.csv`: descriptive organisation-sector score profile for StackScan only.",
        "- `baseline_score_distribution.png`: overall score distribution and quantile counts.",
        "- `score_by_*.png`: median baseline score by saved cluster candidate.",
        "",
        "## Input assignments used",
    ]
    if assignment_names:
        lines.extend([f"- {name}" for name in assignment_names])
    else:
        lines.append("- No cluster assignment files were available; only the single-score baseline was generated.")

    (out_dir / "compliance_baseline_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the CA-1 single compliance-score quantile baseline.")
    parser.add_argument("--data", type=Path, default=DATA_PATH, help="Audited expanded CSV")
    parser.add_argument("--spf-audit", type=Path, default=SPF_AUDIT_PATH, help="Corrected SPF qualifier audit CSV")
    parser.add_argument("--out", type=Path, default=OUT_DIR, help="Output directory")
    parser.add_argument("--kmeans", type=Path, default=KMEANS_PATH, help="K-Means standard assignments CSV")
    parser.add_argument("--ward", type=Path, default=WARD_PATH, help="Ward standard k=8 assignments CSV")
    parser.add_argument("--dbscan", type=Path, default=DBSCAN_PATH, help="DBSCAN candidate assignments CSV")
    args = parser.parse_args()

    if not args.data.exists():
        raise FileNotFoundError(f"Audited dataset not found: {args.data}")
    if not args.spf_audit.exists():
        raise FileNotFoundError(
            f"Corrected SPF audit not found: {args.spf_audit}\n"
            "Run scripts/prepare_features_expanded.py first so spf_qualifier_audit.csv exists."
        )

    args.out.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(args.data, low_memory=False)
    spf_audit = pd.read_csv(args.spf_audit, low_memory=False)
    excluded_count = int((~raw["dns_critical_status"].astype(str).str.lower().eq("observed")).sum())
    scored, thresholds = build_score(raw, spf_audit)
    scored.attrs["excluded_count"] = excluded_count

    # Preserve identifiers and useful post-hoc metadata, alongside score components.
    score_columns = [
        "domain", "baseline_compliance_score", "score_percentile_rank", "score_quantile_band",
        "score_spf_presence", "score_spf_single_record", "score_spf_qualifier",
        "score_dmarc_single_record", "score_dmarc_policy", "score_dmarc_subdomain_policy",
        "score_dmarc_pct", "score_dmarc_rua", "score_alignment",
        "spf_qualifier_class_corrected", "spf_present", "spf_record_count", "dmarc_present",
        "dmarc_policy", "dmarc_subdomain_policy", "dmarc_pct", "dmarc_rua_present",
        "dmarc_adkim", "dmarc_aspf", "source_population", "source_industry",
        "source_country", "scan_timestamp_utc",
    ]
    scored[score_columns].to_csv(args.out / "domain_compliance_score.csv", index=False)

    band_rows = []
    for label in ["Q1 - lowest score", "Q2 - lower-middle", "Q3 - upper-middle", "Q4 - highest score"]:
        subset = scored.loc[scored["score_quantile_band"].eq(label), "baseline_compliance_score"]
        band_rows.append({
            "quantile_band": label,
            "domain_count": int(len(subset)),
            "share_pct": round(len(subset) / len(scored) * 100, 2),
            "score_min": round(float(subset.min()), 2) if len(subset) else np.nan,
            "score_max": round(float(subset.max()), 2) if len(subset) else np.nan,
            "threshold_q25": thresholds["q25"],
            "threshold_q50": thresholds["q50"],
            "threshold_q75": thresholds["q75"],
        })
    pd.DataFrame(band_rows).to_csv(args.out / "score_quantile_summary.csv", index=False)

    assignments: list[pd.DataFrame] = []
    loaded_names: list[str] = []
    for path, name in [(args.kmeans, "K-Means standard k=8"), (args.ward, "Ward standard k=8")]:
        a = load_assignment(path, name)
        if a is not None:
            assignments.append(a)
            loaded_names.append(str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path))
    db = load_dbscan_assignment(args.dbscan)
    if db is not None:
        assignments.append(db)
        loaded_names.append(str(args.dbscan.relative_to(ROOT)) if args.dbscan.is_relative_to(ROOT) else str(args.dbscan))

    group_profiles, separation, crosstab = summarize_clusters(scored, assignments)
    group_profiles.to_csv(args.out / "score_by_cluster.csv", index=False)
    separation.to_csv(args.out / "exposure_separation_statistics.csv", index=False)
    crosstab.to_csv(args.out / "cluster_score_quantile_crosstab.csv", index=False)

    # Sector summary is descriptive and restricted to verified StackScan organisations.
    sector = scored.loc[
        scored["source_population"].astype(str).str.contains("StackScan", case=False, na=False)
        & scored["source_industry"].notna()
    ].copy()
    sector_rows = []
    for industry, g in sector.groupby("source_industry", sort=True):
        sector_rows.append({
            "industry": industry,
            "domain_count": int(len(g)),
            "mean_score": round(float(g["baseline_compliance_score"].mean()), 2),
            "median_score": round(float(g["baseline_compliance_score"].median()), 2),
            "q1_share_pct": round(float(g["score_quantile_band"].eq("Q1 - lowest score").mean() * 100), 2),
            "q4_share_pct": round(float(g["score_quantile_band"].eq("Q4 - highest score").mean() * 100), 2),
        })
    sector_profile = pd.DataFrame(sector_rows)
    sector_profile.to_csv(args.out / "score_by_industry.csv", index=False)

    write_charts(scored, group_profiles, args.out)
    write_report(args.out, scored, thresholds, group_profiles, separation, sector_profile, loaded_names)

    print(f"Audited rows: {len(raw)}")
    print(f"Eligible domains scored: {len(scored)}")
    print(f"Critical DNS rows excluded: {excluded_count}")
    print(f"Unique domains scored: {scored['domain'].nunique()}")
    print(f"Single baseline score range: {scored['baseline_compliance_score'].min():.2f}–{scored['baseline_compliance_score'].max():.2f}")
    print(f"Quantile thresholds: Q25={thresholds['q25']:.2f}, Q50={thresholds['q50']:.2f}, Q75={thresholds['q75']:.2f}")
    print(f"Cluster candidates profiled: {len(assignments)}")
    print(f"Outputs saved to: {args.out}")
    print("Reminder: this is a project-defined posture baseline, not an official compliance certification or risk probability.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
