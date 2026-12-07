"""
SecureMailScope: DBSCAN clustering analysis
============================================

Runs a controlled DBSCAN parameter search on the final SPF/DMARC feature matrix.
It compares:
  * standard preprocessed features; and
  * a sensitivity version with continuous count/rate features clipped to +/-3.

The eps grid is derived from each min_samples k-nearest-neighbour distance
curve. Noise points (label -1) are reported separately and excluded from
silhouette / Davies-Bouldin calculations. Those scores are therefore
conditional on the points DBSCAN assigned to clusters and must be interpreted
alongside noise percentage, cluster count and cluster sizes.

Run from the SecureMailScope project root:
    python scripts/dbscan_analysis.py

Optional path overrides:
    python scripts/dbscan_analysis.py --input reports/preprocessing_final/domain_feature_matrix.csv
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.neighbors import NearestNeighbors

CONTINUOUS_PREFIXES = ("spf_counts__", "dmarc_rates__")
DEFAULT_QUANTILES = (0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)
DEFAULT_MIN_SAMPLES = (5, 10, 15, 20)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DBSCAN parameter analysis for SecureMailScope.")
    parser.add_argument(
        "--input", default="reports/preprocessing_final/domain_feature_matrix.csv",
        help="Final preprocessed feature matrix CSV (must include a unique domain column).",
    )
    parser.add_argument(
        "--metadata", default="reports/preprocessing_final/domain_modeling_metadata.csv",
        help="Optional descriptive metadata CSV; never used as clustering input.",
    )
    parser.add_argument(
        "--output-dir", default="reports/clustering_dbscan",
        help="Directory for DBSCAN metrics, assignments, profiles and plots.",
    )
    parser.add_argument(
        "--min-samples", nargs="+", type=int, default=list(DEFAULT_MIN_SAMPLES),
        help="DBSCAN min_samples values to test (default: 5 10 15 20).",
    )
    parser.add_argument(
        "--eps-quantiles", nargs="+", type=float, default=list(DEFAULT_QUANTILES),
        help="Quantiles of each min_samples k-distance distribution used as eps candidates.",
    )
    parser.add_argument("--clip-value", type=float, default=3.0)
    parser.add_argument(
        "--min-cluster-size", type=int, default=10,
        help="Minimum cluster size for the diagnostic shortlist; does not filter the full metric grid.",
    )
    parser.add_argument(
        "--max-noise-pct", type=float, default=35.0,
        help="Maximum noise percentage for the diagnostic shortlist.",
    )
    parser.add_argument(
        "--max-largest-cluster-share", type=float, default=0.90,
        help="Maximum largest-cluster share among assigned (non-noise) points for shortlist.",
    )
    parser.add_argument(
        "--silhouette-sample-size", type=int, default=300,
        help="Maximum number of assigned points sampled for silhouette; 0 means use all assigned points.",
    )
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def load_matrix(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not path.exists():
        raise FileNotFoundError(
            f"Feature matrix not found: {path}\n"
            "Run the final preprocessing script first. Expected default path: "
            "reports/preprocessing_final/domain_feature_matrix.csv."
        )
    df = pd.read_csv(path)
    if "domain" not in df.columns:
        raise ValueError("Expected a 'domain' identifier column in the feature matrix.")
    if df["domain"].isna().any() or df["domain"].duplicated().any():
        raise ValueError("Domain identifiers must be present and unique in the feature matrix.")
    X = df.drop(columns=["domain"]).copy()
    if X.empty:
        raise ValueError("No model features remain after removing the domain column.")
    non_numeric = X.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric:
        raise TypeError(f"Non-numeric model features found: {non_numeric}")
    values = X.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Feature matrix contains NaN or infinite values.")
    constant_cols = X.columns[X.nunique(dropna=False) <= 1].tolist()
    if constant_cols:
        raise ValueError(f"Constant features remain in the matrix: {constant_cols}")
    if len(df) < 10:
        raise ValueError("At least ten observations are needed for this analysis.")
    print(f"Input rows: {len(df)} | Unique domains: {df['domain'].nunique()} | Model features: {X.shape[1]}")
    print("Domain names and descriptive metadata are excluded from model inputs.")
    return df, X


def make_variants(X: pd.DataFrame, clip_value: float) -> dict[str, pd.DataFrame]:
    variants = {"standard_preprocessed": X.copy()}
    capped = X.copy()
    continuous_cols = [c for c in capped.columns if c.startswith(CONTINUOUS_PREFIXES)]
    if continuous_cols:
        capped.loc[:, continuous_cols] = capped[continuous_cols].clip(
            lower=-clip_value, upper=clip_value, axis="columns"
        )
    variants[f"continuous_clipped_pm{clip_value:g}"] = capped
    print(f"Continuous features considered for clipping: {len(continuous_cols)}")
    return variants


def load_metadata(path: Path, domains: pd.Series) -> pd.DataFrame | None:
    if not path.exists():
        print(f"Metadata not found at {path}; descriptive profiles will be skipped.")
        return None
    metadata = pd.read_csv(path)
    if "domain" not in metadata.columns or metadata["domain"].isna().any() or metadata["domain"].duplicated().any():
        raise ValueError("Metadata must contain non-missing, unique domain identifiers.")
    checked = pd.DataFrame({"domain": domains}).merge(
        metadata[["domain"]], on="domain", how="left", indicator=True, validate="one_to_one"
    )
    if (checked["_merge"] != "both").any():
        raise ValueError("Metadata domain set does not fully match the feature matrix.")
    print(f"Descriptive metadata loaded: {len(metadata)} rows (not used in clustering).")
    return metadata


def compute_k_distances(values: np.ndarray, min_samples: int) -> np.ndarray:
    # In scikit-learn, min_samples includes the point itself, so this is the
    # distance to the min_samples-th neighbour when self is included.
    neighbors = NearestNeighbors(n_neighbors=min_samples, metric="euclidean", n_jobs=-1)
    neighbors.fit(values)
    distances, _ = neighbors.kneighbors(values)
    return np.sort(distances[:, -1])


def safe_metrics(values: np.ndarray, labels: np.ndarray, sample_size: int,
                 random_state: int) -> tuple[float, float, int]:
    assigned = labels != -1
    X_assigned = values[assigned]
    y_assigned = labels[assigned]
    unique = np.unique(y_assigned)
    n = len(y_assigned)
    if len(unique) < 2 or len(unique) >= n:
        return np.nan, np.nan, n
    actual_sample = n if sample_size == 0 else min(sample_size, n)
    try:
        silhouette = float(silhouette_score(
            X_assigned, y_assigned, metric="euclidean",
            sample_size=actual_sample if actual_sample < n else None,
            random_state=random_state,
        ))
    except Exception:
        silhouette = np.nan
    try:
        dbi = float(davies_bouldin_score(X_assigned, y_assigned))
    except Exception:
        dbi = np.nan
    return silhouette, dbi, n


def candidate_is_interpretable(record: dict[str, Any], args: argparse.Namespace) -> bool:
    return bool(
        record["n_clusters"] >= 2
        and record["min_cluster_size"] >= args.min_cluster_size
        and record["noise_pct"] <= args.max_noise_pct
        and record["largest_cluster_share_assigned"] <= args.max_largest_cluster_share
    )


def cluster_sizes_frame(labels: np.ndarray, core_mask: np.ndarray, *,
                        variant: str, min_samples: int, eps_quantile: float,
                        eps: float) -> pd.DataFrame:
    temp = pd.DataFrame({"cluster": labels, "is_core_point": core_mask})
    out = temp.groupby("cluster", dropna=False).agg(
        domain_count=("cluster", "size"),
        core_point_count=("is_core_point", "sum"),
    ).reset_index()
    out["feature_variant"] = variant
    out["min_samples"] = min_samples
    out["eps_quantile"] = eps_quantile
    out["eps"] = eps
    out["is_noise"] = out["cluster"].eq(-1)
    out["cluster_fraction_of_all_domains_pct"] = 100 * out["domain_count"] / len(labels)
    return out[["feature_variant", "min_samples", "eps_quantile", "eps", "cluster", "is_noise",
                "domain_count", "cluster_fraction_of_all_domains_pct", "core_point_count"]]


def descriptive_profiles(assignments: pd.DataFrame, metadata: pd.DataFrame | None) -> pd.DataFrame:
    if metadata is None or assignments.empty:
        return pd.DataFrame()
    joined = assignments.merge(metadata, on="domain", how="left", validate="many_to_one")
    categorical_cols = [
        c for c in ["source_population", "source_industry", "source_country",
                    "dmarc_policy", "spf_qualifier_class_corrected"] if c in joined.columns
    ]
    if "spf_present" in joined.columns and "dmarc_present" in joined.columns:
        spf = pd.to_numeric(joined["spf_present"], errors="coerce").fillna(0).astype(int)
        dmarc = pd.to_numeric(joined["dmarc_present"], errors="coerce").fillna(0).astype(int)
        joined["basic_posture"] = np.select(
            [(spf == 1) & (dmarc == 1), (spf == 1) & (dmarc == 0), (spf == 0) & (dmarc == 1)],
            ["SPF + DMARC", "SPF only", "DMARC only"], default="Neither",
        )
        categorical_cols.append("basic_posture")
    frames: list[pd.DataFrame] = []
    id_cols = ["feature_variant", "min_samples", "eps_quantile", "eps", "cluster", "is_noise"]
    for col in categorical_cols:
        counts = joined.groupby(id_cols + [col], dropna=False).size().rename("domain_count").reset_index()
        totals = joined.groupby(id_cols).size().rename("cluster_total").reset_index()
        counts = counts.merge(totals, on=id_cols, how="left", validate="many_to_one")
        counts["within_group_pct"] = 100 * counts["domain_count"] / counts["cluster_total"]
        counts["profile_feature"] = col
        counts = counts.rename(columns={col: "category"})
        frames.append(counts[id_cols + ["profile_feature", "category", "domain_count", "cluster_total", "within_group_pct"]])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def plot_k_distance(all_curves: dict[int, tuple[np.ndarray, dict[float, float]]],
                    variant: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 6))
    n = len(next(iter(all_curves.values()))[0])
    x_pct = np.linspace(0, 100, n)
    for min_samples, (curve, thresholds) in all_curves.items():
        ax.plot(x_pct, curve, label=f"min_samples={min_samples}")
        for q, eps in thresholds.items():
            if q in (0.70, 0.85, 0.95):
                ax.axhline(eps, linestyle="--", linewidth=0.7, alpha=0.25)
    ax.set_title(f"DBSCAN k-distance curves — {variant}")
    ax.set_xlabel("Sorted observations (%)")
    ax.set_ylabel("Distance to min_samples-th neighbour (Euclidean)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_parameter_diagnostics(metrics: pd.DataFrame, variant: str, out_path: Path) -> None:
    part = metrics[metrics["feature_variant"] == variant].copy()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for min_samples, group in part.groupby("min_samples"):
        group = group.sort_values("eps")
        axes[0].plot(group["eps"], group["noise_pct"], marker="o", label=f"min_samples={min_samples}")
        axes[1].plot(group["eps"], group["n_clusters"], marker="o", label=f"min_samples={min_samples}")
        axes[2].plot(group["eps"], group["silhouette_assigned_only"], marker="o", label=f"min_samples={min_samples}")
    axes[0].set_title("Noise points (%) — lower is not always better")
    axes[1].set_title("Number of non-noise clusters")
    axes[2].set_title("Silhouette (assigned points only)")
    for ax in axes:
        ax.set_xlabel("eps (Euclidean distance)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle(f"DBSCAN parameter diagnostics — {variant}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def write_report(out_dir: Path, df: pd.DataFrame, X: pd.DataFrame,
                 variants: dict[str, pd.DataFrame], args: argparse.Namespace,
                 metrics: pd.DataFrame, candidates: pd.DataFrame,
                 has_metadata: bool) -> None:
    lines = [
        "# SecureMailScope — DBSCAN Results",
        "",
        "## Run configuration",
        f"- Observations: **{len(df)}**",
        f"- Model features: **{X.shape[1]}**",
        f"- Feature variants: **{', '.join(variants.keys())}**",
        f"- min_samples values: **{', '.join(map(str, args.min_samples))}**",
        f"- eps quantiles: **{', '.join(f'{q:g}' for q in args.eps_quantiles)}**",
        "- Distance metric: **Euclidean**",
        "- Descriptive metadata used for model fitting: **No**",
        f"- Descriptive metadata available: **{'Yes' if has_metadata else 'No'}**",
        "",
        "## How to interpret these results",
        "- DBSCAN labels dense groups with cluster IDs and labels unassigned observations as **-1 (noise)**.",
        "- Noise is not automatically malicious or insecure; it only means a point did not meet the selected density rule.",
        "- eps values were generated from quantiles of each min_samples k-distance curve. The grid is a structured search, not proof of an optimal eps.",
        "- Silhouette and Davies–Bouldin are calculated after excluding noise points. They describe only the assigned subset and can look favourable when many observations are excluded.",
        "- Compare noise percentage, cluster count, min/max cluster size and profiles alongside those scores.",
        "- Cluster IDs are arbitrary and are not security-risk levels.",
        "- The capped feature matrix is a sensitivity analysis matching the K-Means / hierarchical comparisons.",
        "- SPF/DMARC configuration clusters are not a complete compliance or security audit.",
        "",
        "## Parameter-grid overview",
        f"- Parameter combinations tested: **{len(metrics)}**",
        f"- Combinations with at least two non-noise clusters: **{int((metrics['n_clusters'] >= 2).sum())}**",
        f"- Combinations with all observations assigned to one cluster or fewer: **{int((metrics['n_clusters'] <= 1).sum())}**",
        f"- Diagnostic shortlist combinations: **{len(candidates)}**",
        "",
        "The diagnostic shortlist requires at least two clusters, each cluster to meet the configured minimum size, noise percentage not to exceed the configured threshold, and no single cluster to exceed the configured share of assigned observations. This is a transparent screening rule, not an automatic final model selection.",
        "",
    ]
    if not candidates.empty:
        lines += [
            "## Diagnostic shortlist",
            "",
            "| Feature variant | min_samples | eps | eps quantile | clusters | noise % | min size | max size | silhouette* | DBI* |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        display = candidates.sort_values(
            ["silhouette_assigned_only", "noise_pct"], ascending=[False, True], na_position="last"
        ).head(15)
        for _, r in display.iterrows():
            sil = "—" if pd.isna(r["silhouette_assigned_only"]) else f"{r['silhouette_assigned_only']:.4f}"
            dbi = "—" if pd.isna(r["davies_bouldin_assigned_only"]) else f"{r['davies_bouldin_assigned_only']:.4f}"
            lines.append(
                f"| {r['feature_variant']} | {int(r['min_samples'])} | {r['eps']:.4f} | {r['eps_quantile']:.3f} | "
                f"{int(r['n_clusters'])} | {r['noise_pct']:.1f} | {int(r['min_cluster_size'])} | "
                f"{int(r['max_cluster_size'])} | {sil} | {dbi} |"
            )
        lines += [
            "",
            "*Silhouette and DBI are computed on non-noise observations only. Silhouette may use a reproducible sample as specified in the run configuration; see the metrics CSV for sample size.*",
            "",
        ]
    else:
        lines += ["## Diagnostic shortlist", "", "No parameter combination met all configured shortlist criteria. Review the full parameter grid and consider a carefully justified adjustment to the eps/min_samples search range.", ""]
    lines += [
        "## Files generated",
        "- `dbscan_parameter_grid.csv`: every feature variant × min_samples × eps combination and its diagnostics.",
        "- `dbscan_candidate_shortlist.csv`: parameter combinations passing the stated screening criteria.",
        "- `dbscan_candidate_assignments.csv`: domain-level labels for shortlisted candidates; -1 denotes noise.",
        "- `dbscan_cluster_sizes.csv`: cluster and noise counts, plus core-point counts.",
        "- `dbscan_cluster_feature_profiles.csv`: mean encoded feature values per cluster/noise group.",
        "- `dbscan_cluster_descriptive_profiles.csv`: descriptive metadata summaries, never used for fitting.",
        "- `k_distance_*.png`: sorted k-nearest-neighbour distance curves for selecting eps.",
        "- `dbscan_parameter_diagnostics_*.png`: noise, cluster-count and assigned-only silhouette diagnostics.",
        "",
        "## Important dataset caveats",
        "- The 800 StackScan organisation records are balanced at 40 records per industry; industry proportions are not population prevalence estimates.",
        "- The 200 Tranco domains are a general web-domain cohort, not verified organisations; do not assign them industry labels.",
        "- DNS results are time-specific observations. Optional services were excluded from this primary SPF/DMARC model.",
        "- DNS errors are not equivalent to missing DNS records; the 992 eligible domains are the analysis population.",
        "",
        "## Next decision",
        "Compare DBSCAN with K-Means and Ward using interpretable group sizes and feature profiles. Do not label DBSCAN noise as malicious. Then perform repeated-subsample stability checks before deciding whether density-based clustering adds value.",
        "",
    ]
    (out_dir / "dbscan_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    if not args.min_samples or any(m < 2 for m in args.min_samples):
        raise ValueError("All min_samples values must be integers >= 2.")
    if not args.eps_quantiles or any(not 0 < q < 1 for q in args.eps_quantiles):
        raise ValueError("All eps quantiles must be strictly between 0 and 1.")
    if len(set(args.min_samples)) != len(args.min_samples):
        raise ValueError("min_samples values must be unique.")
    if len(set(args.eps_quantiles)) != len(args.eps_quantiles):
        raise ValueError("eps quantiles must be unique.")
    if args.clip_value <= 0 or args.min_cluster_size < 2:
        raise ValueError("clip-value must be positive and min-cluster-size must be >= 2.")
    if not 0 <= args.max_noise_pct <= 100:
        raise ValueError("max-noise-pct must be between 0 and 100.")
    if not 0 < args.max_largest_cluster_share <= 1:
        raise ValueError("max-largest-cluster-share must be in (0, 1].")
    if args.silhouette_sample_size < 0:
        raise ValueError("silhouette-sample-size cannot be negative.")

    project_root = Path.cwd()
    input_arg = Path(args.input)
    metadata_arg = Path(args.metadata)
    input_path = input_arg.resolve() if input_arg.is_absolute() else (project_root / input_arg).resolve()
    metadata_path = metadata_arg.resolve() if metadata_arg.is_absolute() else (project_root / metadata_arg).resolve()
    output_arg = Path(args.output_dir)
    out_dir = output_arg.resolve() if output_arg.is_absolute() else (project_root / output_arg).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    df, X = load_matrix(input_path)
    if max(args.min_samples) > len(df):
        raise ValueError("min_samples cannot exceed the number of observations.")
    metadata = load_metadata(metadata_path, df["domain"])
    variants = make_variants(X, args.clip_value)

    metrics_rows: list[dict[str, Any]] = []
    assignment_frames: list[pd.DataFrame] = []
    size_frames: list[pd.DataFrame] = []
    feature_profile_frames: list[pd.DataFrame] = []
    k_distance_curves: dict[str, dict[int, tuple[np.ndarray, dict[float, float]]]] = {}

    for variant_name, frame in variants.items():
        values = frame.to_numpy(dtype=float)
        print(f"\n=== Feature variant: {variant_name} ===")
        curves: dict[int, tuple[np.ndarray, dict[float, float]]] = {}
        run_cache: list[tuple[dict[str, Any], np.ndarray, np.ndarray]] = []
        for min_samples in args.min_samples:
            sorted_kdist = compute_k_distances(values, min_samples)
            eps_values: list[tuple[float, float]] = []
            for q in args.eps_quantiles:
                eps = float(np.quantile(sorted_kdist, q))
                eps_values.append((float(q), eps))
            curves[min_samples] = (sorted_kdist, {q: eps for q, eps in eps_values})

            # Avoid repeating fits if quantiles round to the same floating-point eps.
            seen_eps: set[float] = set()
            for q, eps in eps_values:
                if eps in seen_eps:
                    continue
                seen_eps.add(eps)
                model = DBSCAN(eps=eps, min_samples=min_samples, metric="euclidean", n_jobs=-1)
                labels = model.fit_predict(values)
                core_mask = np.zeros(len(labels), dtype=bool)
                core_mask[model.core_sample_indices_] = True
                noise_mask = labels == -1
                cluster_labels = labels[~noise_mask]
                cluster_ids, counts = np.unique(cluster_labels, return_counts=True)
                n_clusters = len(cluster_ids)
                assigned_count = int((~noise_mask).sum())
                noise_count = int(noise_mask.sum())
                noise_pct = 100.0 * noise_count / len(labels)
                if n_clusters:
                    min_cluster_size = int(counts.min())
                    max_cluster_size = int(counts.max())
                    largest_share = float(counts.max() / assigned_count) if assigned_count else np.nan
                else:
                    min_cluster_size = 0
                    max_cluster_size = 0
                    largest_share = np.nan
                sil, dbi, metric_n = safe_metrics(
                    values, labels, args.silhouette_sample_size, args.random_state
                )
                record: dict[str, Any] = {
                    "feature_variant": variant_name,
                    "min_samples": int(min_samples),
                    "eps_quantile": float(q),
                    "eps": eps,
                    "n_clusters": int(n_clusters),
                    "assigned_domain_count": assigned_count,
                    "assigned_pct": 100.0 * assigned_count / len(labels),
                    "noise_count": noise_count,
                    "noise_pct": noise_pct,
                    "min_cluster_size": min_cluster_size,
                    "max_cluster_size": max_cluster_size,
                    "largest_cluster_share_assigned": largest_share,
                    "core_point_count": int(core_mask.sum()),
                    "silhouette_assigned_only": sil,
                    "davies_bouldin_assigned_only": dbi,
                    "silhouette_sample_n": metric_n if args.silhouette_sample_size == 0 else min(args.silhouette_sample_size, metric_n),
                    "shortlist_candidate": False,
                    "cluster_sizes": json.dumps({str(int(k)): int(v) for k, v in zip(cluster_ids, counts)}, sort_keys=True),
                }
                record["shortlist_candidate"] = candidate_is_interpretable(record, args)
                metrics_rows.append(record)
                run_cache.append((record, labels.copy(), core_mask.copy()))
                sil_text = "NA" if not np.isfinite(sil) else f"{sil:.4f}"
                print(
                    f"  min_samples={min_samples}, q={q:.3f}, eps={eps:.4f}: "
                    f"clusters={n_clusters}, noise={noise_pct:.1f}%, "
                    f"min={min_cluster_size}, max={max_cluster_size}, silhouette*={sil_text}"
                )
        k_distance_curves[variant_name] = curves

        # Keep assignments and profiles for the transparent shortlist only.
        feature_profile_columns = list(frame.columns)
        for record, labels, core_mask in run_cache:
            if not record["shortlist_candidate"]:
                continue
            key_cols = {
                "feature_variant": record["feature_variant"],
                "min_samples": record["min_samples"],
                "eps_quantile": record["eps_quantile"],
                "eps": record["eps"],
            }
            assignment = pd.DataFrame({"domain": df["domain"].to_numpy(), "cluster": labels.astype(int),
                                       "is_noise": labels == -1, "is_core_point": core_mask})
            for key, value in key_cols.items():
                assignment[key] = value
            assignment_frames.append(assignment[
                ["feature_variant", "min_samples", "eps_quantile", "eps", "domain", "cluster", "is_noise", "is_core_point"]
            ])

            size_frames.append(cluster_sizes_frame(
                labels, core_mask, variant=variant_name, min_samples=record["min_samples"],
                eps_quantile=record["eps_quantile"], eps=record["eps"],
            ))
            prof = frame.copy()
            prof.insert(0, "cluster", labels.astype(int))
            prof = prof.groupby("cluster")[feature_profile_columns].mean().reset_index()
            for key, value in key_cols.items():
                prof[key] = value
            feature_profile_frames.append(prof[["feature_variant", "min_samples", "eps_quantile", "eps", "cluster"] + feature_profile_columns])

    metrics = pd.DataFrame(metrics_rows)
    metrics.sort_values(["feature_variant", "min_samples", "eps"], inplace=True)
    candidates = metrics[metrics["shortlist_candidate"]].copy()
    if not candidates.empty:
        candidates.sort_values(
            ["feature_variant", "silhouette_assigned_only", "noise_pct"],
            ascending=[True, False, True], inplace=True, na_position="last"
        )

    assignments = pd.concat(assignment_frames, ignore_index=True) if assignment_frames else pd.DataFrame(
        columns=["feature_variant", "min_samples", "eps_quantile", "eps", "domain", "cluster", "is_noise", "is_core_point"]
    )
    sizes = pd.concat(size_frames, ignore_index=True) if size_frames else pd.DataFrame()
    feature_profiles = pd.concat(feature_profile_frames, ignore_index=True) if feature_profile_frames else pd.DataFrame()
    desc_profiles = descriptive_profiles(assignments, metadata) if not assignments.empty else pd.DataFrame()

    metrics.to_csv(out_dir / "dbscan_parameter_grid.csv", index=False)
    candidates.to_csv(out_dir / "dbscan_candidate_shortlist.csv", index=False)
    assignments.to_csv(out_dir / "dbscan_candidate_assignments.csv", index=False)
    sizes.to_csv(out_dir / "dbscan_cluster_sizes.csv", index=False)
    feature_profiles.to_csv(out_dir / "dbscan_cluster_feature_profiles.csv", index=False)
    desc_profiles.to_csv(out_dir / "dbscan_cluster_descriptive_profiles.csv", index=False)

    for variant_name, curves in k_distance_curves.items():
        safe = variant_name.replace("/", "_").replace(" ", "_")
        plot_k_distance(curves, variant_name, out_dir / f"k_distance_{safe}.png")
        plot_parameter_diagnostics(metrics, variant_name, out_dir / f"dbscan_parameter_diagnostics_{safe}.png")

    write_report(out_dir, df, X, variants, args, metrics, candidates, metadata is not None)
    print("\nDBSCAN analysis completed.")
    print(f"Rows evaluated: {len(df)} | Features: {X.shape[1]} | Parameter combinations: {len(metrics)}")
    print(f"Shortlist combinations: {len(candidates)}")
    print(f"Parameter grid: {out_dir / 'dbscan_parameter_grid.csv'}")
    print(f"Candidate shortlist: {out_dir / 'dbscan_candidate_shortlist.csv'}")
    print(f"Report: {out_dir / 'dbscan_report.md'}")
    print("Important: DBSCAN noise means 'not assigned to a dense cluster', not 'malicious'.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
