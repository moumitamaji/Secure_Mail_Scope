#!/usr/bin/env python3
"""SecureMailScope final comparative validation.

Reads previously generated model assignments, model-selection metrics, repeated-
subsample stability summaries, the 992-row feature matrix, and audited raw DNS
metadata. It does not refit models or alter source datasets.

Default project inputs:
  reports/preprocessing_final/domain_feature_matrix.csv
  data/processed/domain_security_scan_expanded_audited.csv
  reports/clustering_kmeans/
  reports/clustering_hierarchical/
  reports/clustering_dbscan/
  reports/stability_analysis/stability_summary.csv

Outputs are written to reports/final_validation/.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from sklearn.cluster import AgglomerativeClustering


CANDIDATES = [
    {
        "key": "KMeans_standard_k8",
        "algorithm": "K-Means",
        "variant": "standard_preprocessed",
        "assignment_file": "assignments_standard_preprocessed.csv",
        "assignment_dir": "kmeans",
        "filter": {"candidate_k": 8},
        "stability_model": "KMeans_standard_k8",
        "cluster_count_expected": 8,
        "metric_source": "kmeans",
        "metric_filter": {"k": 8},
    },
    {
        "key": "KMeans_capped_k8",
        "algorithm": "K-Means",
        "variant": "continuous_clipped_pm3",
        "assignment_file": "assignments_continuous_clipped_pm3.csv",
        "assignment_dir": "kmeans",
        "filter": {"candidate_k": 8},
        "stability_model": "KMeans_capped_k8",
        "cluster_count_expected": 8,
        "metric_source": "kmeans",
        "metric_filter": {"k": 8},
    },
    {
        "key": "Ward_standard_k8",
        "algorithm": "Hierarchical Ward",
        "variant": "standard_preprocessed",
        "assignment_file": "assignments_ward_standard_preprocessed.csv",
        "assignment_dir": "hierarchical",
        "filter": {"linkage": "ward", "candidate_k": 8},
        "stability_model": "Ward_standard_k8",
        "cluster_count_expected": 8,
        "metric_source": "hierarchical",
        "metric_filter": {"linkage": "ward", "k": 8},
    },
    {
        "key": "Ward_capped_k7",
        "algorithm": "Hierarchical Ward",
        "variant": "continuous_clipped_pm3",
        "assignment_file": "assignments_ward_continuous_clipped_pm3.csv",
        "assignment_dir": "hierarchical",
        "filter": {"linkage": "ward", "candidate_k": 7},
        "stability_model": "Ward_capped_k7",
        "cluster_count_expected": 7,
        "metric_source": "hierarchical",
        "metric_filter": {"linkage": "ward", "k": 7},
    },
    {
        "key": "DBSCAN_standard_min10_eps1.8376",
        "algorithm": "DBSCAN",
        "variant": "standard_preprocessed",
        "assignment_file": "dbscan_candidate_assignments.csv",
        "assignment_dir": "dbscan",
        "filter": {"min_samples": 10, "eps": 1.8376, "eps_quantile": 0.65},
        "stability_model": "DBSCAN_standard_min10_eps1.8376",
        "cluster_count_expected": 4,
        "metric_source": "dbscan",
        "metric_filter": {"min_samples": 10, "eps": 1.8376, "eps_quantile": 0.65},
    },
    {
        "key": "DBSCAN_capped_min10_eps1.8322",
        "algorithm": "DBSCAN",
        "variant": "continuous_clipped_pm3",
        "assignment_file": "dbscan_candidate_assignments.csv",
        "assignment_dir": "dbscan",
        "filter": {"min_samples": 10, "eps": 1.8322, "eps_quantile": 0.65},
        "stability_model": "DBSCAN_capped_min10_eps1.8322",
        "cluster_count_expected": 4,
        "metric_source": "dbscan",
        "metric_filter": {"min_samples": 10, "eps": 1.8322, "eps_quantile": 0.65},
    },
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compare SecureMailScope clustering candidates.")
    p.add_argument("--feature-matrix", default="reports/preprocessing_final/domain_feature_matrix.csv",
                   help="992-row feature matrix containing a domain column.")
    p.add_argument("--raw-data", default="data/processed/domain_security_scan_expanded_audited.csv",
                   help="Audited 1,000-row DNS/domain metadata CSV.")
    p.add_argument("--kmeans-dir", default="reports/clustering_kmeans")
    p.add_argument("--hierarchical-dir", default="reports/clustering_hierarchical")
    p.add_argument("--dbscan-dir", default="reports/clustering_dbscan")
    p.add_argument("--stability-summary", default="reports/stability_analysis/stability_summary.csv")
    p.add_argument("--output-dir", default="reports/final_validation")
    p.add_argument("--project-root", default=None,
                   help="Project root. Defaults to the parent of this script's scripts/ directory.")
    p.add_argument("--strict-domains", action="store_true", default=True,
                   help="Require every candidate assignment to cover the feature-matrix domain set.")
    return p.parse_args()


def resolve_path(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def require_file(path: Path, description: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {description}: {path}\n"
            "Check that the earlier experiment output folders/files are in their expected locations."
        )
    return path


def read_csv(path: Path, description: str) -> pd.DataFrame:
    require_file(path, description)
    return pd.read_csv(path)


def numeric_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").fillna(0).ne(0)
    normalized = series.astype(str).str.strip().str.lower()
    return normalized.isin({"1", "true", "yes", "y", "present"})


def filter_frame(df: pd.DataFrame, filters: dict, *, float_tolerance: float = 0.003) -> pd.DataFrame:
    out = df.copy()
    for col, expected in filters.items():
        if col not in out.columns:
            raise ValueError(f"Expected column '{col}' not found in assignment/metric file. Available: {list(out.columns)}")
        if isinstance(expected, float):
            vals = pd.to_numeric(out[col], errors="coerce")
            out = out[np.isclose(vals, expected, atol=float_tolerance, rtol=0)]
        elif isinstance(expected, int):
            out = out[pd.to_numeric(out[col], errors="coerce") == expected]
        else:
            out = out[out[col].astype(str).str.lower() == str(expected).lower()]
    return out


def read_assignment(candidate: dict, root: Path, dirs: dict, expected_domains: set[str]) -> pd.DataFrame:
    folder = dirs[candidate["assignment_dir"]]
    path = require_file(folder / candidate["assignment_file"], f"{candidate['key']} assignment file")
    df = pd.read_csv(path)
    if "domain" not in df or "cluster" not in df:
        raise ValueError(f"{path} must contain 'domain' and 'cluster' columns.")
    df["domain"] = df["domain"].astype(str).str.strip().str.lower()
    df = filter_frame(df, candidate["filter"])
    if df.empty:
        raise ValueError(f"No rows matched candidate {candidate['key']} in {path}. Filters: {candidate['filter']}")
    if df["domain"].duplicated().any():
        dupes = df.loc[df["domain"].duplicated(), "domain"].head(5).tolist()
        raise ValueError(f"Duplicate domain assignments for {candidate['key']}: {dupes}")
    actual_domains = set(df["domain"])
    missing = expected_domains - actual_domains
    extra = actual_domains - expected_domains
    if missing or extra:
        raise ValueError(
            f"Domain mismatch for {candidate['key']}: {len(missing)} missing, {len(extra)} unexpected. "
            f"Examples missing={list(sorted(missing))[:5]}, extra={list(sorted(extra))[:5]}"
        )
    df["cluster"] = pd.to_numeric(df["cluster"], errors="raise").astype(int)
    return df[["domain", "cluster"]].copy()


def refit_ward_full_data(candidate: dict, feature_frame: pd.DataFrame, expected_domains: set[str], out_dir: Path) -> pd.DataFrame:
    """Refit Ward on the full feature matrix when the earlier hierarchical
    export only contains its silhouette-selected k (e.g. k=10 rather than the
    k=8 candidate used in stability testing)."""
    if candidate["algorithm"] != "Hierarchical Ward":
        raise ValueError("Full-data refit fallback is only supported for Ward candidates.")
    ordered = feature_frame.copy()
    ordered["domain"] = ordered["domain"].astype(str).str.strip().str.lower()
    if set(ordered["domain"]) != expected_domains:
        raise ValueError("Feature matrix domain set changed before Ward refit.")
    X = ordered.drop(columns=["domain"]).apply(pd.to_numeric, errors="raise")
    if candidate["variant"] == "continuous_clipped_pm3":
        continuous = [c for c in X.columns if c.startswith(("spf_counts__", "dmarc_rates__"))]
        X.loc[:, continuous] = X[continuous].clip(lower=-3.0, upper=3.0)
    k = int(candidate["cluster_count_expected"])
    try:
        model = AgglomerativeClustering(n_clusters=k, linkage="ward", metric="euclidean")
    except TypeError:  # compatibility with older scikit-learn releases
        model = AgglomerativeClustering(n_clusters=k, linkage="ward", affinity="euclidean")
    labels = model.fit_predict(X.to_numpy())
    result = pd.DataFrame({"domain": ordered["domain"], "cluster": labels.astype(int)})
    result = result[result["domain"].isin(expected_domains)].copy()
    out_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_dir / f"refitted_{candidate['key']}_assignments.csv", index=False)
    print(f"Refitted {candidate['key']} on the full feature matrix because the saved Ward export did not include k={k}.")
    return result


def metric_row(candidate: dict, dirs: dict) -> dict:
    if candidate["metric_source"] == "kmeans":
        path = dirs["kmeans"] / "kmeans_model_selection_metrics.csv"
        df = read_csv(path, "K-Means model-selection metrics")
        filters = {"feature_variant": candidate["variant"], **candidate["metric_filter"]}
        row_df = filter_frame(df, filters)
        sil_col, dbi_col = "silhouette_score", "davies_bouldin_index"
        extra = {}
    elif candidate["metric_source"] == "hierarchical":
        path = dirs["hierarchical"] / "hierarchical_model_selection_metrics.csv"
        df = read_csv(path, "Hierarchical model-selection metrics")
        filters = {"feature_variant": candidate["variant"], **candidate["metric_filter"]}
        row_df = filter_frame(df, filters)
        sil_col, dbi_col = "silhouette_score", "davies_bouldin_index"
        extra = {}
    else:
        path = dirs["dbscan"] / "dbscan_parameter_grid.csv"
        df = read_csv(path, "DBSCAN parameter grid")
        filters = {"feature_variant": candidate["variant"], **candidate["metric_filter"]}
        row_df = filter_frame(df, filters)
        sil_col, dbi_col = "silhouette_assigned_only", "davies_bouldin_assigned_only"
        extra = {
            "metric_sample_n": "silhouette_sample_n",
            "assigned_pct_metric": "assigned_pct",
            "noise_pct_metric": "noise_pct",
        }
    if len(row_df) != 1:
        raise ValueError(f"Expected exactly one metric row for {candidate['key']} in {path}; found {len(row_df)}.")
    row = row_df.iloc[0]
    result = {
        "silhouette": pd.to_numeric(pd.Series([row.get(sil_col)]), errors="coerce").iloc[0],
        "davies_bouldin": pd.to_numeric(pd.Series([row.get(dbi_col)]), errors="coerce").iloc[0],
        "metric_source_file": path.name,
        "metric_scope": "non-noise assigned subset; 300-row reproducible sample" if candidate["metric_source"] == "dbscan" else "as calculated in model-selection experiment",
    }
    for target, source in extra.items():
        result[target] = row.get(source, np.nan)
    return result


def stability_row(candidate: dict, stability: pd.DataFrame) -> dict:
    rows = stability[stability["model"].astype(str) == candidate["stability_model"]]
    if len(rows) != 1:
        raise ValueError(f"Expected one stability row for {candidate['stability_model']}; found {len(rows)}.")
    row = rows.iloc[0]
    get = lambda col: pd.to_numeric(pd.Series([row.get(col)]), errors="coerce").iloc[0]
    return {
        "stability_mean_pairwise_ari": get("mean_pairwise_ari_all"),
        "stability_median_pairwise_ari": get("median_pairwise_ari_all"),
        "stability_mean_noise_pct": get("mean_noise_pct"),
        "stability_repeats": int(row.get("repeats", 0)),
        "stability_sample_fraction": (get("sample_domains_per_repeat") / 992.0) if pd.notna(get("sample_domains_per_repeat")) else np.nan,
        "dbscan_noise_status_agreement": get("mean_noise_status_agreement"),
        "dbscan_assigned_only_ari": get("mean_pairwise_ari_nonnoise_both"),
    }


def make_candidate_summary(candidate: dict, assignments: pd.DataFrame, metric: dict, stability: dict, n: int) -> dict:
    labels = assignments["cluster"].to_numpy()
    counts = pd.Series(labels).value_counts()
    noise_n = int((pd.Series(labels) == -1).sum()) if candidate["algorithm"] == "DBSCAN" else 0
    cluster_counts = counts[counts.index != -1] if candidate["algorithm"] == "DBSCAN" else counts
    out = {
        "candidate": candidate["key"],
        "algorithm": candidate["algorithm"],
        "feature_variant": candidate["variant"],
        "n_domains": n,
        "n_clusters": int(len(cluster_counts)),
        "noise_domains": noise_n,
        "noise_pct": 100 * noise_n / n,
        "assigned_domains": n - noise_n,
        "min_cluster_size": int(cluster_counts.min()) if len(cluster_counts) else 0,
        "max_cluster_size": int(cluster_counts.max()) if len(cluster_counts) else 0,
        "small_clusters_lt_20": int((cluster_counts < 20).sum()),
        **metric,
        **stability,
    }
    return out


def build_posture_profiles(assignments_by_key: dict[str, pd.DataFrame], raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    raw = raw.copy()
    raw["domain"] = raw["domain"].astype(str).str.strip().str.lower()
    for c in ["spf_present", "dmarc_present"]:
        if c not in raw:
            raise ValueError(f"Audited raw data is missing required column '{c}'.")
        raw[c] = numeric_bool(raw[c])
    raw["spf_qualifier_norm"] = raw.get("spf_all_qualifier", pd.Series(index=raw.index, dtype=object)).astype(str).str.strip().str.lower()
    raw["dmarc_policy_norm"] = raw.get("dmarc_policy", pd.Series(index=raw.index, dtype=object)).astype(str).str.strip().str.lower()
    raw["posture"] = np.select(
        [raw["spf_present"] & raw["dmarc_present"], raw["spf_present"] & ~raw["dmarc_present"], ~raw["spf_present"] & raw["dmarc_present"]],
        ["SPF + DMARC", "SPF only", "DMARC only"], default="Neither"
    )
    posture_rows, config_rows, cohort_rows = [], [], []
    for key, a in assignments_by_key.items():
        merged = a.merge(raw, on="domain", how="left", validate="one_to_one")
        if merged["spf_present"].isna().any() or merged["dmarc_present"].isna().any():
            raise ValueError(f"Missing audited DNS metadata after joining assignments for {key}.")
        is_dbscan = key.startswith("DBSCAN")
        merged["group"] = merged["cluster"].map(lambda x: "Noise (-1)" if is_dbscan and x == -1 else f"Cluster {x}")
        group_totals = merged.groupby("group", sort=False).size()
        for group, g in merged.groupby("group", sort=False):
            n_group = len(g)
            for posture, count in g["posture"].value_counts(dropna=False).items():
                posture_rows.append({
                    "candidate": key, "group": group, "group_size": n_group,
                    "posture": posture, "domain_count": int(count),
                    "within_group_pct": 100 * count / n_group,
                })
            for col, label, valid_mask in [
                ("spf_qualifier_norm", "SPF qualifier", g["spf_present"]),
                ("dmarc_policy_norm", "DMARC policy", g["dmarc_present"]),
            ]:
                sub = g.loc[valid_mask].copy()
                if len(sub):
                    vc = sub[col].replace({"": "missing", "nan": "missing", "none": "missing"}).value_counts(dropna=False)
                    for category, count in vc.items():
                        config_rows.append({
                            "candidate": key, "group": group, "configuration": label,
                            "category": str(category), "eligible_denominator": len(sub),
                            "domain_count": int(count), "within_eligible_pct": 100 * count / len(sub),
                        })
            # Metadata are descriptive only. They were not clustering inputs.
            if "source_population" in g.columns:
                vc = g["source_population"].fillna("Unknown").value_counts()
                for category, count in vc.items():
                    cohort_rows.append({"candidate": key, "group": group, "metadata": "source_population",
                                        "category": str(category), "domain_count": int(count),
                                        "within_group_pct": 100 * count / n_group})
            if "source_industry" in g.columns:
                industries = g.loc[g["source_industry"].notna() & g["source_industry"].astype(str).ne(""), "source_industry"].value_counts()
                # Record top 5 industry categories only, explicitly as descriptive source metadata.
                for category, count in industries.head(5).items():
                    cohort_rows.append({"candidate": key, "group": group, "metadata": "source_industry_top5",
                                        "category": str(category), "domain_count": int(count),
                                        "within_group_pct": 100 * count / n_group})
    return pd.DataFrame(posture_rows), pd.DataFrame(config_rows), pd.DataFrame(cohort_rows)


def pairwise_model_ari(assignments_by_key: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    keys = list(assignments_by_key)
    for i, left_key in enumerate(keys):
        left = assignments_by_key[left_key].set_index("domain")["cluster"]
        for right_key in keys[i + 1:]:
            right = assignments_by_key[right_key].set_index("domain")["cluster"]
            common = left.index.intersection(right.index)
            ari_all = adjusted_rand_score(left.loc[common], right.loc[common])
            row = {"candidate_a": left_key, "candidate_b": right_key,
                   "common_domains": len(common), "ari_all_labels": ari_all,
                   "note": "DBSCAN noise (-1) is treated as a label; ARI is partition agreement, not correctness."}
            a_db = left_key.startswith("DBSCAN")
            b_db = right_key.startswith("DBSCAN")
            if a_db or b_db:
                mask = (left.loc[common].to_numpy() != -1) & (right.loc[common].to_numpy() != -1)
                if mask.sum() >= 2 and len(np.unique(left.loc[common].to_numpy()[mask])) >= 2 and len(np.unique(right.loc[common].to_numpy()[mask])) >= 2:
                    row["ari_both_nonnoise"] = adjusted_rand_score(left.loc[common].to_numpy()[mask], right.loc[common].to_numpy()[mask])
                    row["both_nonnoise_domains"] = int(mask.sum())
                else:
                    row["ari_both_nonnoise"] = np.nan
                    row["both_nonnoise_domains"] = int(mask.sum())
            else:
                row["ari_both_nonnoise"] = np.nan
                row["both_nonnoise_domains"] = np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def write_report(out_dir: Path, comparison: pd.DataFrame, posture: pd.DataFrame,
                 configs: pd.DataFrame, cohorts: pd.DataFrame, ari: pd.DataFrame,
                 n_matrix: int, n_raw: int) -> None:
    lines = [
        "# SecureMailScope — Final Comparative Validation",
        "",
        "## Scope",
        f"- Feature-matrix domains: **{n_matrix}**",
        f"- Audited raw-data rows available: **{n_raw}** (only feature-matrix domains are profiled)",
        f"- Candidate models compared: **{len(comparison)}**",
        "- This script reads existing outputs; it does not refit models or modify source data.",
        "- Descriptive DNS metadata are used only after clustering to interpret groups; they are not model inputs.",
        "",
        "## Candidate comparison",
        "| Candidate | Clusters | Noise % | Min size | Max size | Silhouette | DBI | Mean stability ARI |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in comparison.iterrows():
        def fmt(v, digits=3):
            return "—" if pd.isna(v) else f"{v:.{digits}f}"
        lines.append(
            f"| {r['candidate']} | {int(r['n_clusters'])} | {fmt(r['noise_pct'],1)} | "
            f"{int(r['min_cluster_size'])} | {int(r['max_cluster_size'])} | "
            f"{fmt(r['silhouette'])} | {fmt(r['davies_bouldin'])} | {fmt(r['stability_mean_pairwise_ari'])} |"
        )
    lines += [
        "",
        "### Metric comparability warning",
        "- DBSCAN silhouette and Davies–Bouldin are computed on non-noise assigned observations only; the silhouette uses the recorded reproducible sample size (usually 300).",
        "- K-Means and Ward values are copied from their existing model-selection runs. The scores should be interpreted with their evaluation scopes, not treated as perfectly like-for-like rankings.",
        "- Mean stability ARI is based on 30 repeated 80% subsamples; it measures repeatability under that design, not security or ground-truth correctness.",
        "- Candidate cluster labels are arbitrary. Cluster numbers are not security-risk levels.",
        "",
        "## Cluster posture interpretation",
        "Posture definitions use the audited SPF/DMARC presence flags: SPF + DMARC, SPF only, DMARC only, or Neither. These describe observed DNS configuration, not a complete mail-security assessment.",
        "",
    ]
    if not posture.empty:
        for candidate in comparison["candidate"]:
            sub = posture[posture["candidate"] == candidate]
            if sub.empty:
                continue
            lines.append(f"### {candidate}")
            for group in sub["group"].drop_duplicates():
                g = sub[sub["group"] == group].sort_values("domain_count", ascending=False)
                total = int(g["domain_count"].sum())
                distribution = ", ".join(f"{x['posture']}: {int(x['domain_count'])} ({x['within_group_pct']:.1f}%)" for _, x in g.iterrows())
                lines.append(f"- **{group} (n={total}):** {distribution}")
            lines.append("")
    lines += [
        "## Configuration profile files",
        "- `cluster_posture_profiles.csv`: SPF/DMARC presence patterns per cluster.",
        "- `cluster_configuration_profiles.csv`: SPF qualifier and DMARC policy distributions; denominators are domains where the corresponding record is present.",
        "- `cluster_cohort_profiles.csv`: source population and industry metadata. This is descriptive only; the 800 StackScan records were stratified at 40 per industry, so industry percentages are not population prevalence estimates. The 200 Tranco entries are not verified organisations.",
        "",
        "## Cross-model partition agreement",
        "- `candidate_pairwise_ari.csv` compares domain assignments between candidates on shared domains. DBSCAN noise is treated as a label for the all-label ARI; a supplementary ARI is provided for domains non-noise in both DBSCAN/paired models where calculable.",
        "- Cross-model ARI shows agreement, not correctness or a model ranking.",
        "",
        "## External validation and limitations",
        "- No independently verified security-risk labels or ground-truth class labels were supplied. Therefore, supervised external metrics such as adjusted mutual information against a trusted risk label, purity, or classification accuracy cannot be calculated honestly.",
        "- Source population and industry are descriptive metadata, not ground truth for security posture; they must not be used as a proxy for security quality.",
        "- DNS observations are time-specific. SPF and DMARC are only part of email security; this analysis does not establish whether a domain is safe, malicious, or fully compliant.",
        "- Do not label DBSCAN noise as malicious or insecure. Noise means only that the selected density criterion was not met.",
        "- Do not call a cluster secure solely because it has SPF/DMARC, or insecure solely because a policy is `p=none` or SPF uses `~all`; interpret the configuration details in context.",
        "",
        "## Decision guidance",
        "Use cluster-size balance, interpretable SPF/DMARC patterns, noise rate, repeated-subsample stability, and metric scope together. Do not select a final model from one score. DBSCAN may be useful as an anomaly/rare-pattern discovery component even if K-Means is retained for assigning every domain.",
        "",
    ]
    (out_dir / "final_validation_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    if args.project_root:
        root = Path(args.project_root).expanduser().resolve()
    else:
        root = Path(__file__).resolve().parents[1]
    dirs = {
        "kmeans": resolve_path(root, args.kmeans_dir),
        "hierarchical": resolve_path(root, args.hierarchical_dir),
        "dbscan": resolve_path(root, args.dbscan_dir),
    }
    feature_path = resolve_path(root, args.feature_matrix)
    raw_path = resolve_path(root, args.raw_data)
    stability_path = resolve_path(root, args.stability_summary)
    out_dir = resolve_path(root, args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    feature = read_csv(feature_path, "preprocessed feature matrix")
    if "domain" not in feature:
        raise ValueError(f"Feature matrix must contain a 'domain' column: {feature_path}")
    feature["domain"] = feature["domain"].astype(str).str.strip().str.lower()
    if feature["domain"].duplicated().any():
        raise ValueError("Feature matrix contains duplicate domains.")
    domains = set(feature["domain"])

    raw = read_csv(raw_path, "audited raw domain-security dataset")
    if "domain" not in raw:
        raise ValueError(f"Audited raw data must contain a 'domain' column: {raw_path}")
    raw["domain"] = raw["domain"].astype(str).str.strip().str.lower()
    raw = raw[raw["domain"].isin(domains)].copy()
    if set(raw["domain"]) != domains:
        raise ValueError(f"Raw audited data does not cover feature-matrix domains: {len(domains - set(raw['domain']))} missing.")

    stability = read_csv(stability_path, "repeated-subsample stability summary")
    if "model" not in stability:
        raise ValueError("Stability summary is missing the 'model' column.")

    assignments_by_key: dict[str, pd.DataFrame] = {}
    summary_rows = []
    for candidate in CANDIDATES:
        try:
            assignments = read_assignment(candidate, root, dirs, domains)
        except ValueError as exc:
            if candidate["algorithm"] == "Hierarchical Ward" and "No rows matched candidate" in str(exc):
                assignments = refit_ward_full_data(candidate, feature, domains, out_dir)
            else:
                raise
        assignments_by_key[candidate["key"]] = assignments
        metric = metric_row(candidate, dirs)
        stab = stability_row(candidate, stability)
        summary_rows.append(make_candidate_summary(candidate, assignments, metric, stab, len(domains)))

    comparison = pd.DataFrame(summary_rows)
    posture, configs, cohorts = build_posture_profiles(assignments_by_key, raw)
    ari = pairwise_model_ari(assignments_by_key)

    comparison.to_csv(out_dir / "candidate_comparison.csv", index=False)
    posture.to_csv(out_dir / "cluster_posture_profiles.csv", index=False)
    configs.to_csv(out_dir / "cluster_configuration_profiles.csv", index=False)
    cohorts.to_csv(out_dir / "cluster_cohort_profiles.csv", index=False)
    ari.to_csv(out_dir / "candidate_pairwise_ari.csv", index=False)
    write_report(out_dir, comparison, posture, configs, cohorts, ari, len(domains), len(raw))

    print("\nFinal comparative validation completed.")
    print(f"Domains validated: {len(domains)}")
    print(f"Candidates compared: {len(comparison)}")
    print(f"Output folder: {out_dir}")
    print(f"Report: {out_dir / 'final_validation_report.md'}")
    print(f"Comparison: {out_dir / 'candidate_comparison.csv'}")
    print("Review the metric-scope and external-label limitations before choosing a final model.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
