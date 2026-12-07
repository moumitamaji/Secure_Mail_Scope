#!/usr/bin/env python3
"""SecureMailScope — Isolation Forest and Local Outlier Factor comparison.

Uses the existing audited, scaled/encoded feature matrix. Domain identifiers and
post-clustering metadata are never used as model inputs. Anomaly flags are
relative review indicators, not maliciousness or security-risk labels.

Run from the project root:
    python scripts/anomaly_detection.py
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
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

RANDOM_STATE = 42
DEFAULT_THRESHOLDS = (5, 10, 15)
PROFILE_COLUMNS = (
    "spf_present",
    "spf_all_qualifier",
    "dmarc_present",
    "dmarc_policy",
    "mx_present",
    "mta_sts_dns_present",
    "tls_rpt_dns_present",
    "bimi_default_dns_present",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare Isolation Forest and LOF on SecureMailScope's prepared features."
    )
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1],
        help="SecureMailScope project root (defaults to the parent of scripts/).",
    )
    parser.add_argument(
        "--thresholds", type=int, nargs="+", default=list(DEFAULT_THRESHOLDS),
        help="Top-percentile review thresholds to compare (default: 5 10 15).",
    )
    parser.add_argument("--n-estimators", type=int, default=400)
    parser.add_argument("--lof-neighbors", type=int, default=100,
                        help="LOF neighbours. Automatically raised above the largest exact-duplicate feature group.")
    parser.add_argument("--top-n", type=int, default=50)
    return parser.parse_args()


def require_file(path: Path, label: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {label}: {path}\n"
            "Check that the file exists in your SecureMailScope project."
        )
    return path


def load_inputs(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    feature_path = require_file(
        root / "reports" / "preprocessing_final" / "domain_feature_matrix.csv",
        "preprocessed feature matrix",
    )
    metadata_path = require_file(
        root / "reports" / "preprocessing_final" / "domain_modeling_metadata.csv",
        "domain modelling metadata",
    )

    features = pd.read_csv(feature_path)
    metadata = pd.read_csv(metadata_path)

    if "domain" not in features.columns or "domain" not in metadata.columns:
        raise ValueError("Both feature matrix and metadata must contain a 'domain' column.")
    if features["domain"].isna().any() or metadata["domain"].isna().any():
        raise ValueError("The domain key contains missing values.")
    if features["domain"].duplicated().any():
        duplicates = int(features["domain"].duplicated().sum())
        raise ValueError(f"Feature matrix contains {duplicates} duplicate domain rows.")
    if metadata["domain"].duplicated().any():
        raise ValueError("Domain modelling metadata contains duplicate domain rows.")

    feature_domains = set(features["domain"].astype(str))
    metadata_domains = set(metadata["domain"].astype(str))
    if feature_domains != metadata_domains:
        only_features = len(feature_domains - metadata_domains)
        only_metadata = len(metadata_domains - feature_domains)
        raise ValueError(
            "Feature/metadata domain sets do not match: "
            f"{only_features} feature-only, {only_metadata} metadata-only domains."
        )

    metadata = metadata.set_index("domain").loc[features["domain"].astype(str)].reset_index()
    return features, metadata, feature_path


def numeric_matrix(features: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    feature_columns = [c for c in features.columns if c != "domain"]
    if not feature_columns:
        raise ValueError("No model feature columns found after excluding domain identifier.")

    try:
        numeric = features[feature_columns].apply(pd.to_numeric, errors="raise")
    except Exception as exc:
        raise ValueError(f"A model input feature is not numeric: {exc}") from exc

    values = numeric.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        bad = np.argwhere(~np.isfinite(values))[:5].tolist()
        raise ValueError(f"Feature matrix contains NaN or infinite values; examples: {bad}")
    if values.shape[0] < 50:
        raise ValueError(f"Only {values.shape[0]} rows found; at least 50 are expected.")
    return values, feature_columns


def top_fraction_flags(scores: np.ndarray, threshold_pct: int) -> np.ndarray:
    """Flag exactly ceil(n * pct) highest anomaly scores (ties resolved stably)."""
    n = len(scores)
    count = max(1, int(math.ceil(n * threshold_pct / 100.0)))
    order = np.argsort(-scores, kind="mergesort")
    flags = np.zeros(n, dtype=np.int8)
    flags[order[:count]] = 1
    return flags


def optional_assignment(root: Path, kind: str, domains: pd.Series) -> pd.DataFrame | None:
    """Load the previously selected standard K-Means k=8 / DBSCAN candidate labels."""
    if kind == "kmeans":
        path = root / "reports" / "clustering_kmeans" / "assignments_standard_preprocessed.csv"
        if not path.is_file():
            return None
        df = pd.read_csv(path)
        if "domain" not in df or "cluster" not in df:
            return None
        if "candidate_k" in df.columns:
            df = df[pd.to_numeric(df["candidate_k"], errors="coerce") == 8]
        elif "cluster" in df.columns and df["cluster"].nunique() != 8:
            return None
        if df["domain"].duplicated().any():
            return None
        return df[["domain", "cluster"]].rename(columns={"cluster": "kmeans_cluster"})

    path = root / "reports" / "clustering_dbscan" / "dbscan_candidate_assignments.csv"
    if not path.is_file():
        return None
    df = pd.read_csv(path)
    needed = {"domain", "cluster", "feature_variant", "min_samples", "eps"}
    if not needed.issubset(df.columns):
        return None
    mask = (
        df["feature_variant"].astype(str).eq("standard_preprocessed")
        & pd.to_numeric(df["min_samples"], errors="coerce").eq(10)
        & np.isclose(pd.to_numeric(df["eps"], errors="coerce"), 1.8376, atol=1e-3)
    )
    df = df.loc[mask]
    if df.empty or df["domain"].duplicated().any():
        return None
    return df[["domain", "cluster"]].rename(columns={"cluster": "dbscan_cluster"})


def write_score_plot(result: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].hist(result["isolation_forest_anomaly_score"], bins=35)
    axes[0].set_title("Isolation Forest anomaly scores")
    axes[0].set_xlabel("Anomaly score (higher = more unusual)")
    axes[0].set_ylabel("Number of domains")
    axes[1].hist(result["lof_anomaly_score"], bins=35)
    axes[1].set_title("Local Outlier Factor anomaly scores")
    axes[1].set_xlabel("Anomaly score (higher = more unusual)")
    axes[1].set_ylabel("Number of domains")
    fig.suptitle("SecureMailScope — anomaly score distributions", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_overlap_plot(overlap: pd.DataFrame, out_path: Path) -> None:
    chosen = overlap[overlap["threshold_pct"] == 10]
    if chosen.empty:
        return
    row = chosen.iloc[0]
    categories = ["Both flag", "Isolation Forest only", "LOF only", "Neither flags"]
    values = [row["intersection_count"], row["if_only_count"], row["lof_only_count"], row["neither_count"]]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    bars = ax.bar(categories, values)
    ax.set_ylabel("Number of domains")
    ax.set_title("Isolation Forest vs LOF overlap (top 10% threshold)")
    ax.tick_params(axis="x", rotation=15)
    ax.bar_label(bars, padding=3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def build_profiles(result: pd.DataFrame, metadata: pd.DataFrame, thresholds: Iterable[int]) -> pd.DataFrame:
    merged = result[["domain"]].merge(metadata, on="domain", how="left", validate="one_to_one")
    rows: list[dict] = []
    for model, flag_prefix in (("Isolation Forest", "if"), ("LOF", "lof")):
        for threshold in thresholds:
            flag_col = f"{flag_prefix}_top_{threshold}pct"
            selected = result.loc[result[flag_col] == 1, ["domain"]].merge(
                merged, on="domain", how="left", validate="one_to_one"
            )
            for col in PROFILE_COLUMNS:
                if col not in selected.columns:
                    continue
                counts = selected[col].fillna("missing").astype(str).value_counts(dropna=False)
                denom = len(selected)
                for value, count in counts.items():
                    rows.append({
                        "model": model,
                        "threshold_pct": threshold,
                        "profile_field": col,
                        "category": value,
                        "domain_count": int(count),
                        "share_of_flagged_domains_pct": round(float(count / denom * 100), 3) if denom else 0.0,
                    })
    return pd.DataFrame(rows)


def build_cluster_profiles(result: pd.DataFrame, thresholds: Iterable[int]) -> pd.DataFrame:
    rows: list[dict] = []
    for cluster_col, cluster_name in (("kmeans_cluster", "K-Means"), ("dbscan_cluster", "DBSCAN")):
        if cluster_col not in result.columns:
            continue
        for model, flag_prefix in (("Isolation Forest", "if"), ("LOF", "lof")):
            for threshold in thresholds:
                flag_col = f"{flag_prefix}_top_{threshold}pct"
                grouped = result.groupby(cluster_col, dropna=False)[flag_col].agg(["count", "sum", "mean"]).reset_index()
                for _, row in grouped.iterrows():
                    rows.append({
                        "anomaly_model": model,
                        "threshold_pct": threshold,
                        "cluster_algorithm": cluster_name,
                        "cluster_label": row[cluster_col],
                        "domains_in_cluster": int(row["count"]),
                        "flagged_domains": int(row["sum"]),
                        "flagged_share_pct": round(float(row["mean"] * 100), 3),
                    })
    return pd.DataFrame(rows)


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    out_dir = root / "reports" / "anomaly_detection"
    out_dir.mkdir(parents=True, exist_ok=True)

    thresholds = sorted(set(args.thresholds))
    if not thresholds or any(t <= 0 or t >= 50 for t in thresholds):
        raise ValueError("Thresholds must be integers between 1 and 49 (for example: 5 10 15).")
    if args.n_estimators < 100:
        raise ValueError("Use at least 100 Isolation Forest estimators for this experiment.")

    features, metadata, feature_path = load_inputs(root)
    X, feature_columns = numeric_matrix(features)
    n_rows, n_features = X.shape
    domains = features["domain"].astype(str).reset_index(drop=True)

    print(f"Feature matrix: {feature_path}")
    print(f"Eligible domains: {n_rows:,}")
    print(f"Numeric model input features: {n_features}")
    print("Fitting Isolation Forest...")
    if_model = IsolationForest(
        n_estimators=args.n_estimators,
        max_samples="auto",
        contamination="auto",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    if_model.fit(X)
    if_scores = -if_model.score_samples(X)

    # This representation contains repeated feature vectors for different domains.
    # LOF can produce degenerate reachability-density values when k is smaller
    # than a large exact-duplicate group. Raise k above that group size so the
    # nearest-neighbour radius is not zero for an entire duplicate group.
    pattern_counts = pd.DataFrame(X).value_counts(dropna=False)
    unique_feature_patterns = int(len(pattern_counts))
    max_duplicate_multiplicity = int(pattern_counts.max())
    lof_neighbors = min(max(args.lof_neighbors, max_duplicate_multiplicity + 1), n_rows - 1)
    print(
        f"Unique feature patterns: {unique_feature_patterns:,} | "
        f"largest duplicate group: {max_duplicate_multiplicity} | "
        f"LOF n_neighbors: {lof_neighbors}"
    )
    print(f"Fitting Local Outlier Factor (n_neighbors={lof_neighbors})...")
    lof_model = LocalOutlierFactor(
        n_neighbors=lof_neighbors,
        metric="euclidean",
        contamination="auto",
        novelty=False,
        n_jobs=-1,
    )
    lof_model.fit(X)
    lof_scores = -lof_model.negative_outlier_factor_

    result = pd.DataFrame({
        "domain": domains,
        "isolation_forest_anomaly_score": if_scores,
        "lof_anomaly_score": lof_scores,
        "isolation_forest_score_percentile": pd.Series(if_scores).rank(pct=True).to_numpy(),
        "lof_score_percentile": pd.Series(lof_scores).rank(pct=True).to_numpy(),
    })

    # Optional existing cluster labels are added only for post-hoc interpretation.
    for kind in ("kmeans", "dbscan"):
        assignments = optional_assignment(root, kind, domains)
        if assignments is not None:
            result = result.merge(assignments, on="domain", how="left", validate="one_to_one")

    threshold_rows: list[dict] = []
    overlap_rows: list[dict] = []
    for threshold in thresholds:
        if_flag = top_fraction_flags(if_scores, threshold)
        lof_flag = top_fraction_flags(lof_scores, threshold)
        result[f"if_top_{threshold}pct"] = if_flag
        result[f"lof_top_{threshold}pct"] = lof_flag

        if_set = set(np.flatnonzero(if_flag == 1).tolist())
        lof_set = set(np.flatnonzero(lof_flag == 1).tolist())
        intersection = len(if_set & lof_set)
        union = len(if_set | lof_set)
        if_only = len(if_set - lof_set)
        lof_only = len(lof_set - if_set)
        neither = n_rows - union
        overlap_rows.append({
            "threshold_pct": threshold,
            "intersection_count": intersection,
            "union_count": union,
            "jaccard_overlap": round(intersection / union, 5) if union else 0.0,
            "if_only_count": if_only,
            "lof_only_count": lof_only,
            "neither_count": neither,
            "flag_agreement_pct": round(float(np.mean(if_flag == lof_flag) * 100), 3),
        })

        for model_name, prefix, scores, flags in (
            ("Isolation Forest", "if", if_scores, if_flag),
            ("Local Outlier Factor", "lof", lof_scores, lof_flag),
        ):
            chosen_scores = scores[flags == 1]
            threshold_rows.append({
                "model": model_name,
                "threshold_pct": threshold,
                "flagged_domains": int(flags.sum()),
                "normal_domains": int(n_rows - flags.sum()),
                "actual_flagged_pct": round(float(flags.mean() * 100), 3),
                "minimum_flagged_anomaly_score": float(np.min(chosen_scores)),
                "mean_flagged_anomaly_score": float(np.mean(chosen_scores)),
                "maximum_anomaly_score": float(np.max(scores)),
            })

    # Score correlation is descriptive only; different model score scales are not comparable.
    spearman = result["isolation_forest_anomaly_score"].corr(
        result["lof_anomaly_score"], method="spearman"
    )

    # Add post-hoc configuration metadata, never used to fit either detector.
    keep_metadata = ["domain"] + [c for c in PROFILE_COLUMNS if c in metadata.columns]
    result = result.merge(metadata[keep_metadata], on="domain", how="left", validate="one_to_one")
    result.to_csv(out_dir / "anomaly_domain_scores.csv", index=False)

    threshold_summary = pd.DataFrame(threshold_rows)
    threshold_summary.to_csv(out_dir / "anomaly_threshold_summary.csv", index=False)
    overlap = pd.DataFrame(overlap_rows)
    overlap.to_csv(out_dir / "anomaly_model_overlap.csv", index=False)

    for model, prefix, percentile_col in (
        ("Isolation Forest", "if", "isolation_forest_score_percentile"),
        ("LOF", "lof", "lof_score_percentile"),
    ):
        top = result.sort_values(percentile_col, ascending=False).head(args.top_n)
        top.to_csv(out_dir / f"top_{prefix}_anomalies.csv", index=False)

    profiles = build_profiles(result, metadata, thresholds)
    profiles.to_csv(out_dir / "anomaly_configuration_profiles.csv", index=False)
    cluster_profiles = build_cluster_profiles(result, thresholds)
    if not cluster_profiles.empty:
        cluster_profiles.to_csv(out_dir / "anomaly_cluster_profiles.csv", index=False)

    write_score_plot(result, out_dir / "anomaly_score_distributions.png")
    write_overlap_plot(overlap, out_dir / "anomaly_overlap_top10pct.png")

    # The primary comparison is a 10% review queue if present; otherwise use first threshold.
    main_threshold = 10 if 10 in thresholds else thresholds[0]
    main_overlap = overlap.loc[overlap["threshold_pct"] == main_threshold].iloc[0]
    main_summary = threshold_summary[threshold_summary["threshold_pct"] == main_threshold]
    if_count = int(main_summary.loc[main_summary["model"] == "Isolation Forest", "flagged_domains"].iloc[0])
    lof_count = int(main_summary.loc[main_summary["model"] == "Local Outlier Factor", "flagged_domains"].iloc[0])

    report_lines = [
        "# SecureMailScope — Anomaly Detection Results",
        "",
        "## Run configuration",
        f"- Eligible domains: **{n_rows:,}**",
        f"- Numeric model input features: **{n_features}**",
        f"- Input feature matrix: `{feature_path.relative_to(root) if feature_path.is_relative_to(root) else feature_path}`",
        f"- Isolation Forest estimators: **{args.n_estimators}**",
        f"- Isolation Forest max_samples: **auto** (up to 256 per tree for this dataset size)",
        f"- LOF neighbours: **{lof_neighbors}**",
        f"- Exact unique feature patterns: **{unique_feature_patterns:,}**",
        f"- Largest identical-feature group: **{max_duplicate_multiplicity} domains**",
        "- LOF k was raised above the largest exact-duplicate group to avoid zero-radius duplicate-neighbour artefacts.",
        "- LOF metric: **Euclidean**",
        f"- Random seed: **{RANDOM_STATE}**",
        f"- Review thresholds: **{', '.join(str(x) + '%' for x in thresholds)}**",
        "- Feature matrix was already scaled/encoded; no additional scaling was applied.",
        "- Domain identifier and descriptive metadata were not used as model inputs.",
        "",
        "## Algorithm comparison",
        "- Isolation Forest isolates unusual observations through random feature/value partitions.",
        "- Local Outlier Factor compares each observation's local density with the density of its neighbours.",
        "- Higher reported anomaly scores mean more unusual relative to the fitted dataset for that detector.",
        f"- Spearman correlation between the two raw anomaly-score rankings: **{spearman:.4f}**.",
        "- Raw score scales differ between algorithms; compare rankings and flagged-set overlap, not raw magnitudes.",
        "",
        "## Threshold summary",
        "| Model | Review threshold | Flagged domains | Actual share |",
        "|---|---:|---:|---:|",
    ]
    for _, row in threshold_summary.iterrows():
        report_lines.append(
            f"| {row['model']} | {int(row['threshold_pct'])}% | "
            f"{int(row['flagged_domains'])} | {row['actual_flagged_pct']:.1f}% |"
        )
    report_lines += [
        "",
        f"## Model overlap at {main_threshold}% review threshold",
        f"- Isolation Forest flagged: **{if_count}** domains.",
        f"- LOF flagged: **{lof_count}** domains.",
        f"- Flagged by both: **{int(main_overlap['intersection_count'])}** domains.",
        f"- Jaccard overlap: **{main_overlap['jaccard_overlap']:.4f}**.",
        f"- Same flag decision across all domains: **{main_overlap['flag_agreement_pct']:.2f}%**.",
        "",
        "## Interpretation and safety guidance",
        "- An anomaly means an observation is unusual relative to the dataset and detector settings; it does not mean malicious, compromised, unsafe, or non-compliant.",
        "- Isolation Forest and LOF detect different kinds of unusualness, so disagreement between their flags is expected and should be reviewed.",
        "- The 5%, 10%, and 15% thresholds are analyst-review volumes for sensitivity comparison, not ground-truth contamination rates or calibrated risk probabilities.",
        "- DNS/security metadata are joined only after scoring to describe flagged domains; they are not model inputs.",
        "- Source cohort, industry, country, company name, domain text and existing cluster labels are excluded from detector fitting.",
        "- No verified malicious/safe labels were provided; precision, recall, accuracy or malicious-domain detection rates cannot be calculated.",
        "- DNS observations are time-specific, and SPF/DMARC do not cover every aspect of email security.",
        "",
        "## Generated files",
        "- `anomaly_domain_scores.csv`: score, percentile rank, threshold flags and post-hoc DNS metadata for every domain.",
        "- `anomaly_threshold_summary.csv`: flagged counts at each review threshold.",
        "- `anomaly_model_overlap.csv`: overlap and agreement between Isolation Forest and LOF flags.",
        "- `top_if_anomalies.csv`, `top_lof_anomalies.csv`: highest-ranked unusual domains for review.",
        "- `anomaly_configuration_profiles.csv`: SPF/DMARC/MX profile summaries among flagged domains.",
        "- `anomaly_cluster_profiles.csv`: anomaly-flag rates across existing K-Means/DBSCAN groups, when assignments are present.",
        "- `anomaly_score_distributions.png`, `anomaly_overlap_top10pct.png`: diagnostic plots.",
        "",
        "## Reproducibility note",
        "The models are fitted once on the full eligible feature matrix using a fixed random seed. The percentage thresholds are applied to each model's ranked scores after fitting, which allows review-volume comparisons without interpreting either detector's score as a probability.",
    ]
    (out_dir / "anomaly_detection_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print("\nAnomaly detection completed.")
    print(f"Output folder: {out_dir}")
    print(f"Domains: {n_rows:,} | Numeric model inputs: {n_features}")
    print(f"10% review threshold: Isolation Forest={if_count}, LOF={lof_count}")
    print(f"10% flagged-set Jaccard overlap: {main_overlap['jaccard_overlap']:.4f}")
    print("No existing data or clustering outputs were modified.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
