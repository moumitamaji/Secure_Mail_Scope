"""
SecureMailScope: Hierarchical clustering analysis
=================================================
Compares Ward, average, complete and single linkage on:
  1) the final standardized feature matrix;
  2) a sensitivity version with continuous standardized features clipped
     to [-3, +3], matching the K-Means sensitivity experiment.

For every linkage / feature variant, evaluates k=2..10, exports metrics,
cluster assignments, cluster profiles and a truncated dendrogram.  It also
computes Adjusted Rand Index (ARI) against the saved K-Means k=8 assignments
when those files are present.

This is a model-comparison step, not an automatic final model selector.

Run from the SecureMailScope project root:
    python scripts/hierarchical_analysis.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage, cut_tree
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score

CONTINUOUS_PREFIXES = ("spf_counts__", "dmarc_rates__")
LINKAGE_METHODS = ("ward", "average", "complete", "single")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hierarchical clustering analysis for SecureMailScope.")
    parser.add_argument("--input", default="reports/preprocessing_final/domain_feature_matrix.csv",
                        help="Final preprocessed feature matrix CSV.")
    parser.add_argument("--metadata", default="reports/preprocessing_final/domain_modeling_metadata.csv",
                        help="Optional descriptive metadata CSV; never used as model input.")
    parser.add_argument("--kmeans-dir", default="reports/clustering_kmeans",
                        help="Optional K-Means output directory for ARI comparison.")
    parser.add_argument("--output-dir", default="reports/clustering_hierarchical",
                        help="Output directory for metrics, assignments, profiles and plots.")
    parser.add_argument("--k-min", type=int, default=2)
    parser.add_argument("--k-max", type=int, default=10)
    parser.add_argument("--clip-value", type=float, default=3.0)
    parser.add_argument("--dendrogram-last-p", type=int, default=30,
                        help="Number of final merged clusters shown in each truncated dendrogram.")
    parser.add_argument("--linkages", nargs="+", choices=LINKAGE_METHODS,
                        default=list(LINKAGE_METHODS),
                        help="Linkage methods to evaluate.")
    return parser.parse_args()


def load_matrix(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not path.exists():
        raise FileNotFoundError(
            f"Feature matrix not found: {path}\n"
            "Run the final preprocessing script first; expected default path is "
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
    if len(df) < 4:
        raise ValueError("At least four observations are needed for this analysis.")
    print(f"Input rows: {len(df)} | Unique domains: {df['domain'].nunique()} | Features: {X.shape[1]}")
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


def load_kmeans_assignments(kmeans_dir: Path, domains: pd.Series) -> dict[str, pd.Series]:
    candidates = {
        "standard_preprocessed": kmeans_dir / "assignments_standard_preprocessed.csv",
        "continuous_clipped": kmeans_dir / "assignments_continuous_clipped_pm3.csv",
    }
    saved: dict[str, pd.Series] = {}
    for variant, path in candidates.items():
        if not path.exists():
            continue
        km = pd.read_csv(path)
        if not {"domain", "cluster"}.issubset(km.columns):
            print(f"WARNING: ignoring malformed K-Means assignments file: {path}")
            continue
        merged = pd.DataFrame({"domain": domains}).merge(km[["domain", "cluster"]], on="domain", how="left", validate="one_to_one")
        if merged["cluster"].isna().any():
            print(f"WARNING: K-Means assignment domains do not fully match; ARI skipped for {variant}.")
            continue
        saved[variant] = merged["cluster"].astype(int)
    if not saved:
        print("No matching K-Means assignment files found; ARI comparison will be omitted.")
    return saved


def describe_assignments(
    out_dir: Path,
    domains: pd.Series,
    labels: np.ndarray,
    X: pd.DataFrame,
    variant: str,
    method: str,
    k: int,
    metadata: pd.DataFrame | None,
) -> None:
    safe_variant = variant.replace("/", "_")
    prefix = f"{method}_{safe_variant}"
    label_series = pd.Series(labels.astype(int), name="cluster")
    assignments = pd.DataFrame({
        "domain": domains.to_numpy(),
        "cluster": label_series.to_numpy(),
        "linkage": method,
        "feature_variant": variant,
        "candidate_k": int(k),
    })
    assignments.to_csv(out_dir / f"assignments_{prefix}.csv", index=False)

    model_profile = X.copy()
    model_profile.insert(0, "cluster", labels.astype(int))
    model_profile.groupby("cluster").mean(numeric_only=True).to_csv(
        out_dir / f"cluster_feature_profiles_{prefix}.csv"
    )
    sizes = pd.Series(labels).value_counts().sort_index()
    sizes.rename_axis("cluster").rename("domain_count").to_csv(
        out_dir / f"cluster_sizes_{prefix}.csv"
    )

    if metadata is not None:
        desc = assignments[["domain", "cluster"]].merge(metadata, on="domain", how="left", validate="one_to_one")
        desc_rows: list[dict] = []
        categorical_cols = [
            c for c in ["source_population", "source_industry", "source_country",
                        "dmarc_policy", "spf_qualifier_class_corrected"]
            if c in desc.columns
        ]
        # Overall SPF/DMARC presence is useful for interpretation, but is not used for fitting.
        if "spf_present" in desc.columns and "dmarc_present" in desc.columns:
            spf = pd.to_numeric(desc["spf_present"], errors="coerce").fillna(0).astype(int)
            dmarc = pd.to_numeric(desc["dmarc_present"], errors="coerce").fillna(0).astype(int)
            desc["basic_posture"] = np.select(
                [(spf == 1) & (dmarc == 1), (spf == 1) & (dmarc == 0),
                 (spf == 0) & (dmarc == 1)],
                ["SPF + DMARC", "SPF only", "DMARC only"], default="Neither"
            )
            categorical_cols.append("basic_posture")
        for col in categorical_cols:
            counts = desc.groupby(["cluster", col], dropna=False).size().rename("domain_count").reset_index()
            counts["feature"] = col
            counts = counts.rename(columns={col: "category"})
            totals = desc.groupby("cluster").size().rename("cluster_total")
            counts = counts.join(totals, on="cluster")
            counts["within_cluster_pct"] = 100 * counts["domain_count"] / counts["cluster_total"]
            desc_rows.extend(counts.to_dict("records"))
        if desc_rows:
            pd.DataFrame(desc_rows).to_csv(out_dir / f"cluster_descriptive_profiles_{prefix}.csv", index=False)


def make_dendrogram(Z: np.ndarray, out_path: Path, title: str, last_p: int) -> None:
    fig, ax = plt.subplots(figsize=(13, 6))
    dendrogram(
        Z, truncate_mode="lastp", p=last_p, show_leaf_counts=True,
        show_contracted=True, leaf_rotation=90, leaf_font_size=8, ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel(f"Merged groups / leaves (truncated to last {last_p} merges)")
    ax.set_ylabel("Euclidean linkage distance")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    if args.k_min < 2 or args.k_max < args.k_min:
        raise ValueError("Require 2 <= k-min <= k-max.")
    if args.k_max >= 1000:
        raise ValueError("k-max is unexpectedly high; choose a value below the number of observations.")
    if args.clip_value <= 0:
        raise ValueError("clip-value must be positive.")

    project_root = Path.cwd()
    input_path = (project_root / args.input).resolve()
    metadata_path = (project_root / args.metadata).resolve()
    kmeans_dir = (project_root / args.kmeans_dir).resolve()
    out_dir = (project_root / args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    df, X = load_matrix(input_path)
    if args.k_max >= len(df):
        raise ValueError(f"k-max must be smaller than the number of rows ({len(df)}).")
    variants = make_variants(X, args.clip_value)
    km_labels = load_kmeans_assignments(kmeans_dir, df["domain"])
    metadata = None
    if metadata_path.exists():
        metadata = pd.read_csv(metadata_path)
        if "domain" not in metadata.columns or metadata["domain"].duplicated().any():
            raise ValueError("Metadata must contain unique domain identifiers.")
        print(f"Descriptive metadata loaded: {metadata.shape[0]} rows (not used in clustering).")
    else:
        print(f"Metadata file not found at {metadata_path}; descriptive cluster summaries will be skipped.")

    k_values = list(range(args.k_min, args.k_max + 1))
    metric_rows: list[dict] = []
    selected_rows: list[dict] = []

    for variant, frame in variants.items():
        values = frame.to_numpy(dtype=float)
        print(f"\n=== Feature variant: {variant} ===")
        for method in args.linkages:
            print(f"\nLinkage: {method} — building hierarchy")
            # One hierarchy per linkage/variant; cut_tree supplies partitions for all k.
            Z = linkage(values, method=method, metric="euclidean", optimal_ordering=False)
            dendro_path = out_dir / f"dendrogram_{method}_{variant}.png"
            make_dendrogram(Z, dendro_path,
                            f"SecureMailScope hierarchical dendrogram — {method} / {variant}",
                            args.dendrogram_last_p)

            candidates: list[dict] = []
            for k in k_values:
                labels = cut_tree(Z, n_clusters=[k]).reshape(-1).astype(int)
                unique = np.unique(labels)
                if len(unique) < 2 or len(unique) >= len(labels):
                    print(f"  k={k}: skipped (invalid number of clusters: {len(unique)}).")
                    continue
                sil = float(silhouette_score(values, labels, metric="euclidean"))
                dbi = float(davies_bouldin_score(values, labels))
                counts = pd.Series(labels).value_counts().sort_index()
                ari = np.nan
                km_key = "standard_preprocessed" if variant == "standard_preprocessed" else "continuous_clipped"
                if km_key in km_labels:
                    ari = float(adjusted_rand_score(km_labels[km_key], labels))
                size_map = {str(int(cluster)): int(count) for cluster, count in counts.items()}
                record = {
                    "feature_variant": variant,
                    "linkage": method,
                    "k": int(k),
                    "silhouette_score": sil,
                    "davies_bouldin_index": dbi,
                    "min_cluster_size": int(counts.min()),
                    "max_cluster_size": int(counts.max()),
                    "cluster_sizes": json.dumps(size_map, sort_keys=True),
                    "ari_vs_kmeans_k8": ari,
                }
                metric_rows.append(record)
                candidates.append({"record": record, "labels": labels, "counts": counts})
                ari_text = f", ARI-vs-KMeans8={ari:.4f}" if np.isfinite(ari) else ""
                print(f"  k={k}: silhouette={sil:.4f}, DBI={dbi:.4f}, "
                      f"min={counts.min()}, max={counts.max()}{ari_text}")

            if candidates:
                best = max(candidates, key=lambda item: item["record"]["silhouette_score"])
                rec = best["record"]
                describe_assignments(out_dir, df["domain"], best["labels"], frame,
                                     variant, method, rec["k"], metadata)
                selected_rows.append({
                    "feature_variant": variant,
                    "linkage": method,
                    "candidate_k_by_silhouette": rec["k"],
                    "silhouette_score": rec["silhouette_score"],
                    "davies_bouldin_index": rec["davies_bouldin_index"],
                    "min_cluster_size": rec["min_cluster_size"],
                    "max_cluster_size": rec["max_cluster_size"],
                    "cluster_sizes": rec["cluster_sizes"],
                    "ari_vs_kmeans_k8": rec["ari_vs_kmeans_k8"],
                    "selection_note": "Provisional diagnostic only; highest silhouette does not establish the final model.",
                })

    metrics = pd.DataFrame(metric_rows)
    selected = pd.DataFrame(selected_rows)
    metrics.to_csv(out_dir / "hierarchical_model_selection_metrics.csv", index=False)
    selected.to_csv(out_dir / "hierarchical_candidate_summaries.csv", index=False)
    make_metric_plot(metrics, out_dir)
    write_report(out_dir, df, X, variants, args, metrics, selected, metadata is not None, bool(km_labels))

    print("\nHierarchical analysis completed.")
    print(f"Rows evaluated: {len(df)} | Features: {X.shape[1]} | Linkages: {', '.join(args.linkages)}")
    print(f"Metrics: {out_dir / 'hierarchical_model_selection_metrics.csv'}")
    print(f"Candidate summaries: {out_dir / 'hierarchical_candidate_summaries.csv'}")
    print(f"Report: {out_dir / 'hierarchical_report.md'}")
    print("Do not select a final algorithm from silhouette alone; review DBI, cluster sizes, profiles, dendrograms and stability.")
    return 0


def make_metric_plot(metrics: pd.DataFrame, out_dir: Path) -> None:
    for variant, group in metrics.groupby("feature_variant"):
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
        for method, part in group.groupby("linkage"):
            part = part.sort_values("k")
            axes[0].plot(part["k"], part["silhouette_score"], marker="o", label=method)
            axes[1].plot(part["k"], part["davies_bouldin_index"], marker="o", label=method)
        axes[0].set_title("Silhouette score (higher is better)")
        axes[1].set_title("Davies–Bouldin index (lower is better)")
        for ax in axes:
            ax.set_xlabel("Number of clusters (k)")
            ax.grid(alpha=0.25)
            ax.legend(title="Linkage")
        fig.suptitle(f"Hierarchical clustering diagnostics — {variant}")
        fig.tight_layout()
        safe = variant.replace("/", "_").replace(" ", "_")
        fig.savefig(out_dir / f"hierarchical_metrics_{safe}.png", dpi=160)
        plt.close(fig)


def write_report(out_dir: Path, df: pd.DataFrame, X: pd.DataFrame,
                 variants: dict[str, pd.DataFrame], args: argparse.Namespace,
                 metrics: pd.DataFrame, selected: pd.DataFrame,
                 has_metadata: bool, has_kmeans: bool) -> None:
    lines = [
        "# SecureMailScope — Hierarchical Clustering Results",
        "",
        "## Run configuration",
        f"- Observations: **{len(df)}**",
        f"- Model features: **{X.shape[1]}**",
        f"- Feature variants: **{', '.join(variants.keys())}**",
        f"- Linkage methods: **{', '.join(args.linkages)}**",
        f"- Cluster-count range: **{args.k_min}–{args.k_max}**",
        "- Distance: **Euclidean**",
        "- Descriptive metadata used for model fitting: **No**",
        "",
        "## Interpretation guidance",
        "- Ward linkage merges groups to minimise the increase in within-cluster variance; it is a natural comparison with K-Means.",
        "- Average, complete and single linkage provide alternative definitions of inter-cluster distance.",
        "- Silhouette is better when higher; Davies–Bouldin is better when lower. Neither metric alone determines the best model.",
        "- Inspect cluster sizes: a high score accompanied by tiny clusters may indicate isolated patterns or outliers rather than useful broad groups.",
        "- Cluster identifiers are arbitrary. Do not interpret cluster numbers as security-risk levels.",
        "- SPF and DMARC configuration groupings are not a complete compliance or security audit.",
        "- The capped feature matrix is a sensitivity analysis matching the K-Means experiment, not a replacement for the standard matrix.",
        "",
        "## Provisional candidates by linkage and feature variant",
        "Candidates below are selected by maximum silhouette only to make their profiles easy to inspect; they are not final model recommendations.",
        "",
    ]
    if not selected.empty:
        lines.append("| Feature variant | Linkage | k | Silhouette | DBI | Min size | Max size | ARI vs K-Means k=8 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for _, r in selected.iterrows():
            ari = "—" if pd.isna(r["ari_vs_kmeans_k8"]) else f"{r['ari_vs_kmeans_k8']:.4f}"
            lines.append(f"| {r['feature_variant']} | {r['linkage']} | {int(r['candidate_k_by_silhouette'])} | {r['silhouette_score']:.4f} | {r['davies_bouldin_index']:.4f} | {int(r['min_cluster_size'])} | {int(r['max_cluster_size'])} | {ari} |")
    else:
        lines.append("No valid candidate partitions were produced.")
    lines += [
        "",
        "## Files generated",
        "- `hierarchical_model_selection_metrics.csv`: full linkage × k × feature-variant metrics.",
        "- `hierarchical_candidate_summaries.csv`: provisional best-silhouette candidate for each linkage and variant.",
        "- `assignments_*.csv`: domain-to-cluster assignments for each provisional candidate.",
        "- `cluster_feature_profiles_*.csv`: mean encoded feature values by cluster.",
        "- `cluster_descriptive_profiles_*.csv`: metadata-based descriptions, kept separate from model fitting.",
        "- `cluster_sizes_*.csv`: cluster population counts.",
        "- `dendrogram_*.png`: truncated dendrogram for each linkage and feature variant.",
        "- `hierarchical_metrics_*.png`: silhouette and Davies–Bouldin comparisons across linkages.",
        "",
        "## Important caveats",
        "- The 800 StackScan organisation records are balanced at 40 records per industry; industry proportions are not population prevalence estimates.",
        "- The 200 Tranco domains are a general web-domain cohort, not verified organisations; do not assign them industry labels.",
        "- DNS results are time-specific observations. Optional services were excluded from this primary SPF/DMARC model.",
        "- A DNS error is not equivalent to a missing DNS record; only the 992 eligible domains enter this feature matrix.",
        "- ARI measures partition agreement with K-Means k=8, not correctness or stability.",
        "",
        "## Next decision",
        "Compare these results with K-Means, then evaluate DBSCAN and repeated-subsample stability before choosing a final clustering approach.",
        "",
    ]
    (out_dir / "hierarchical_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
