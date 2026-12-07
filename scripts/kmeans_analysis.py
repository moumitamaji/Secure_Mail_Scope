"""
SecureMailScope: K-Means candidate analysis
-------------------------------------------
Reads the final preprocessed feature matrix and compares:
  1) The supplied standardized feature matrix.
  2) A sensitivity variant with continuous standardized features clipped
     to [-3, +3] to reduce the influence of extreme sparse-count values.

This script does NOT make the final model choice automatically. It reports
metrics for k=2..10 and exports a provisional assignment for the highest
silhouette candidate in each variant. Review silhouette, Davies-Bouldin,
inertia, cluster sizes, and the sensitivity comparison before selecting k.

Run from the SecureMailScope project root:
    python scripts/kmeans_analysis.py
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
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.metrics import adjusted_rand_score


CONTINUOUS_PREFIXES = ("spf_counts__", "dmarc_rates__")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="K-Means model selection for SecureMailScope.")
    parser.add_argument(
        "--input",
        default="reports/preprocessing_final/domain_feature_matrix.csv",
        help="Path to the final preprocessed feature matrix CSV.",
    )
    parser.add_argument(
        "--output-dir",
        default="reports/clustering_kmeans",
        help="Directory for metrics, plots, assignments and profiles.",
    )
    parser.add_argument("--k-min", type=int, default=2)
    parser.add_argument("--k-max", type=int, default=10)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-init", type=int, default=30)
    parser.add_argument("--clip-value", type=float, default=3.0)
    return parser.parse_args()


def validate_and_load(input_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not input_path.exists():
        raise FileNotFoundError(
            f"Feature matrix not found: {input_path}\n"
            "Check that the final preprocessing script generated "
            "reports/preprocessing_final/domain_feature_matrix.csv."
        )

    df = pd.read_csv(input_path)
    if "domain" not in df.columns:
        raise ValueError("Expected a 'domain' identifier column in the feature matrix.")
    if df["domain"].isna().any():
        raise ValueError("The domain identifier column contains missing values.")
    if df["domain"].duplicated().any():
        examples = df.loc[df["domain"].duplicated(), "domain"].head(10).tolist()
        raise ValueError(f"Duplicate domains found in feature matrix: {examples}")

    X = df.drop(columns=["domain"]).copy()
    if X.empty:
        raise ValueError("No model features were found after removing the domain column.")

    non_numeric = X.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric:
        raise TypeError(f"Non-numeric model features found: {non_numeric}")

    values = X.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Feature matrix contains NaN or infinite values.")
    constant_cols = X.columns[X.nunique(dropna=False) <= 1].tolist()
    if constant_cols:
        raise ValueError(f"Constant features remain in the matrix: {constant_cols}")

    # Feature selection audit expects 992 rows and 39 inputs for this project.
    print(f"Input rows: {len(df)}")
    print(f"Unique domains: {df['domain'].nunique()}")
    print(f"Model input features: {X.shape[1]}")
    print("Domain identifiers are excluded from clustering.")

    return df, X


def make_variants(X: pd.DataFrame, clip_value: float) -> dict[str, pd.DataFrame]:
    variants = {"standard_preprocessed": X.copy()}
    capped = X.copy()
    continuous_cols = [
        c for c in capped.columns
        if c.startswith(CONTINUOUS_PREFIXES)
    ]
    if continuous_cols:
        capped.loc[:, continuous_cols] = capped[continuous_cols].clip(
            lower=-clip_value, upper=clip_value, axis="columns"
        )
    variants[f"continuous_clipped_pm{clip_value:g}"] = capped
    print(f"Continuous features considered for clipping: {len(continuous_cols)}")
    return variants


def run_grid(
    domains: pd.Series,
    variants: dict[str, pd.DataFrame],
    k_values: list[int],
    random_state: int,
    n_init: int,
) -> tuple[pd.DataFrame, dict[str, dict]]:
    rows: list[dict] = []
    saved: dict[str, dict] = {}

    for variant_name, frame in variants.items():
        print(f"\nEvaluating variant: {variant_name}")
        x_values = frame.to_numpy(dtype=float)
        candidate_results = []

        for k in k_values:
            model = KMeans(
                n_clusters=k,
                init="k-means++",
                n_init=n_init,
                random_state=random_state,
                algorithm="lloyd",
            )
            labels = model.fit_predict(x_values)
            n_labels = len(np.unique(labels))
            if n_labels < 2 or n_labels >= len(frame):
                print(f"  k={k}: invalid number of labels ({n_labels}); skipped.")
                continue

            sil = float(silhouette_score(x_values, labels))
            dbi = float(davies_bouldin_score(x_values, labels))
            counts = pd.Series(labels).value_counts().sort_index()

            record = {
                "feature_variant": variant_name,
                "k": int(k),
                "inertia_wcss": float(model.inertia_),
                "silhouette_score": sil,
                "davies_bouldin_index": dbi,
                "min_cluster_size": int(counts.min()),
                "max_cluster_size": int(counts.max()),
                "cluster_sizes": json.dumps({str(int(i)): int(v) for i, v in counts.items()}),
            }
            rows.append(record)
            candidate_results.append((sil, dbi, k, labels, model, counts))
            print(
                f"  k={k}: silhouette={sil:.4f}, DBI={dbi:.4f}, "
                f"min_cluster={counts.min()}, max_cluster={counts.max()}"
            )

        if candidate_results:
            # Highest silhouette is a candidate only, not the automatic final model.
            candidate_results.sort(key=lambda item: item[0], reverse=True)
            best = candidate_results[0]
            saved[variant_name] = {
                "best_silhouette_k": int(best[2]),
                "best_silhouette": float(best[0]),
                "best_dbi": float(best[1]),
                "labels": best[3],
                "model": best[4],
                "sizes": best[5],
                "frame": frame,
            }

    return pd.DataFrame(rows), saved


def write_variant_outputs(
    out_dir: Path,
    domains: pd.Series,
    variant_name: str,
    model_data: dict,
) -> None:
    labels = model_data["labels"]
    model = model_data["model"]
    frame = model_data["frame"]
    k = model_data["best_silhouette_k"]

    assignments = pd.DataFrame({
        "domain": domains,
        "cluster": labels.astype(int),
        "feature_variant": variant_name,
        "candidate_k": k,
    })
    safe_name = variant_name.replace("/", "_").replace(" ", "_")
    assignments.to_csv(out_dir / f"assignments_{safe_name}.csv", index=False)

    profile = frame.copy()
    profile.insert(0, "cluster", labels.astype(int))
    profile.groupby("cluster").mean(numeric_only=True).to_csv(
        out_dir / f"cluster_feature_profiles_{safe_name}.csv"
    )

    sizes = pd.Series(labels).value_counts().sort_index()
    sizes.rename_axis("cluster").rename("domain_count").to_csv(
        out_dir / f"cluster_sizes_{safe_name}.csv"
    )

    summary = {
        "feature_variant": variant_name,
        "candidate_k_by_silhouette": int(k),
        "silhouette_score": model_data["best_silhouette"],
        "davies_bouldin_index": model_data["best_dbi"],
        "cluster_sizes": {str(int(i)): int(v) for i, v in sizes.items()},
        "note": (
            "Provisional candidate selected by highest silhouette only. "
            "Review all metrics, cluster sizes, cluster profiles and stability "
            "before declaring a final model."
        ),
    }
    (out_dir / f"candidate_summary_{safe_name}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


def make_plots(metrics: pd.DataFrame, out_dir: Path) -> None:
    for variant_name, group in metrics.groupby("feature_variant"):
        safe_name = variant_name.replace("/", "_").replace(" ", "_")
        group = group.sort_values("k")

        fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
        axes[0].plot(group["k"], group["inertia_wcss"], marker="o")
        axes[0].set_title("Elbow / WCSS")
        axes[0].set_xlabel("Number of clusters (k)")
        axes[0].set_ylabel("Inertia (WCSS)")
        axes[0].grid(alpha=0.25)

        axes[1].plot(group["k"], group["silhouette_score"], marker="o")
        axes[1].set_title("Silhouette score")
        axes[1].set_xlabel("Number of clusters (k)")
        axes[1].set_ylabel("Silhouette")
        axes[1].grid(alpha=0.25)

        axes[2].plot(group["k"], group["davies_bouldin_index"], marker="o")
        axes[2].set_title("Davies–Bouldin index")
        axes[2].set_xlabel("Number of clusters (k)")
        axes[2].set_ylabel("DBI (lower is better)")
        axes[2].grid(alpha=0.25)

        fig.suptitle(f"K-Means selection diagnostics — {variant_name}", fontsize=13)
        fig.tight_layout()
        fig.savefig(out_dir / f"selection_diagnostics_{safe_name}.png", dpi=160)
        plt.close(fig)


def main() -> int:
    args = parse_args()
    if args.k_min < 2:
        raise ValueError("--k-min must be at least 2.")
    if args.k_max <= args.k_min:
        raise ValueError("--k-max must be greater than --k-min.")

    project_root = Path.cwd()
    input_path = (project_root / args.input).resolve()
    out_dir = (project_root / args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    df, X = validate_and_load(input_path)
    variants = make_variants(X, args.clip_value)
    k_values = list(range(args.k_min, min(args.k_max, len(X) - 1) + 1))

    metrics, candidates = run_grid(
        df["domain"], variants, k_values, args.random_state, args.n_init
    )
    if metrics.empty:
        raise RuntimeError("No valid K-Means candidates were produced.")

    metrics.to_csv(out_dir / "kmeans_model_selection_metrics.csv", index=False)
    make_plots(metrics, out_dir)

    for name, data in candidates.items():
        write_variant_outputs(out_dir, df["domain"], name, data)

    # Compare the two provisional assignments with Adjusted Rand Index.
    variant_names = list(candidates)
    if len(variant_names) >= 2:
        first, second = variant_names[:2]
        ari = adjusted_rand_score(
            candidates[first]["labels"], candidates[second]["labels"]
        )
        comparison = pd.DataFrame([{
            "variant_1": first,
            "variant_1_candidate_k": candidates[first]["best_silhouette_k"],
            "variant_2": second,
            "variant_2_candidate_k": candidates[second]["best_silhouette_k"],
            "adjusted_rand_index": float(ari),
            "interpretation": (
                "Higher values indicate more similar partitions; this is a "
                "sensitivity comparison, not a stability test."
            ),
        }])
        comparison.to_csv(out_dir / "feature_scaling_sensitivity_ari.csv", index=False)

    print("\n=== K-MEANS CANDIDATE ANALYSIS COMPLETE ===")
    for name, data in candidates.items():
        print(
            f"{name}: candidate k={data['best_silhouette_k']} "
            f"(silhouette={data['best_silhouette']:.4f}, "
            f"DBI={data['best_dbi']:.4f})"
        )
    print(f"Metrics and plots saved to: {out_dir}")
    print("IMPORTANT: These are candidate results; do not declare a final k yet.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
