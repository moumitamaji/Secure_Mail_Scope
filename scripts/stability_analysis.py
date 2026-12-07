"""
SecureMailScope: repeated-subsample clustering stability analysis
=================================================================

Evaluates whether the shortlisted K-Means, Ward hierarchical, and DBSCAN
solutions remain similar when the dataset is repeatedly subsampled.

For each model configuration, the script:
  1. Draws repeated random subsamples WITHOUT replacement.
  2. Fits the same candidate clustering configuration on each subsample.
  3. Compares every pair of fitted partitions on the domains common to both
     subsamples using Adjusted Rand Index (ARI).
  4. For DBSCAN, additionally reports noise-status agreement and ARI among
     domains assigned to non-noise clusters by BOTH fits.

Important:
  - This is repeated-subsample stability, not a measure of security accuracy.
  - For DBSCAN, label -1 is treated as a group only for the overall ARI; noise
    agreement and assigned-only ARI are reported separately to expose this.
  - Cluster IDs are arbitrary; ARI is invariant to label permutations.
  - Capped features are a sensitivity variant: only standardized continuous
    SPF-count and DMARC-rate columns are clipped to [-3, +3].

Run from the SecureMailScope project root:
    python scripts/stability_analysis.py

Optional:
    python scripts/stability_analysis.py --repeats 30 --sample-fraction 0.80
"""
from __future__ import annotations

import argparse
import itertools
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, linkage
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score

CONTINUOUS_PREFIXES = ("spf_counts__", "dmarc_rates__")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Repeated-subsample stability analysis for SecureMailScope clustering candidates."
    )
    parser.add_argument(
        "--input",
        default="reports/preprocessing_final/domain_feature_matrix.csv",
        help="Final preprocessed domain feature matrix CSV.",
    )
    parser.add_argument(
        "--output-dir",
        default="reports/stability_analysis",
        help="Directory for run-level metrics, pairwise stability, summaries and report.",
    )
    parser.add_argument("--repeats", type=int, default=30,
                help="Number of repeated subsamples per model (default: 30).")
    parser.add_argument("--sample-fraction", type=float, default=0.80,
                help="Fraction of domains in each subsample, without replacement (default: 0.80).")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-init", type=int, default=20,
                help="K-Means initializations per fit (default: 20).")
    parser.add_argument("--clip-value", type=float, default=3.0)
    parser.add_argument("--kmeans-k", type=int, default=8)
    parser.add_argument("--ward-standard-k", type=int, default=8)
    parser.add_argument("--ward-capped-k", type=int, default=7)
    parser.add_argument("--dbscan-min-samples", type=int, default=10)
    parser.add_argument("--dbscan-standard-eps", type=float, default=1.8376)
    parser.add_argument("--dbscan-capped-eps", type=float, default=1.8322)
    return parser.parse_args()


def load_matrix(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not path.exists():
        raise FileNotFoundError(
            f"Feature matrix not found: {path}\n"
            "Run the final preprocessing step first, or pass --input with the correct path."
        )
    data = pd.read_csv(path)
    if "domain" not in data.columns:
        raise ValueError("The input matrix must contain a 'domain' column.")
    if data["domain"].isna().any() or data["domain"].duplicated().any():
        raise ValueError("Domain identifiers must be non-missing and unique.")
    X = data.drop(columns=["domain"]).copy()
    non_numeric = X.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric:
        raise TypeError(f"Non-numeric model features found: {non_numeric}")
    values = X.to_numpy(dtype=float)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Feature matrix is empty or contains NaN/infinite values.")
    constant = X.columns[X.nunique(dropna=False) <= 1].tolist()
    if constant:
        raise ValueError(f"Constant columns remain in the model matrix: {constant}")
    return data[["domain"]].copy(), X


def make_variants(X: pd.DataFrame, clip_value: float) -> dict[str, pd.DataFrame]:
    variants = {"standard_preprocessed": X.copy()}
    clipped = X.copy()
    continuous = [c for c in clipped.columns if c.startswith(CONTINUOUS_PREFIXES)]
    if continuous:
        clipped.loc[:, continuous] = clipped[continuous].clip(
            lower=-clip_value, upper=clip_value, axis="columns"
        )
    variants[f"continuous_clipped_pm{clip_value:g}"] = clipped
    print(f"Continuous features clipped for sensitivity variant: {len(continuous)}")
    return variants


def fit_candidate(
    model_name: str,
    X_sub: np.ndarray,
    seed: int,
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit one fixed candidate and return labels plus run diagnostics."""
    if model_name.startswith("KMeans_"):
        k = args.kmeans_k
        estimator = KMeans(
            n_clusters=k,
            init="k-means++",
            n_init=args.n_init,
            random_state=seed,
            algorithm="lloyd",
        )
        labels = estimator.fit_predict(X_sub).astype(int)
        kind = "partition"
        core_points = np.nan
    elif model_name.startswith("Ward_standard_") or model_name.startswith("Ward_capped_"):
        k = args.ward_standard_k if model_name.startswith("Ward_standard_") else args.ward_capped_k
        tree = linkage(X_sub, method="ward", metric="euclidean", optimal_ordering=False)
        labels = cut_tree(tree, n_clusters=[k]).reshape(-1).astype(int)
        kind = "partition"
        core_points = np.nan
    elif model_name.startswith("DBSCAN_"):
        is_standard = model_name.startswith("DBSCAN_standard_")
        eps = args.dbscan_standard_eps if is_standard else args.dbscan_capped_eps
        estimator = DBSCAN(
            eps=eps,
            min_samples=args.dbscan_min_samples,
            metric="euclidean",
            n_jobs=-1,
        )
        labels = estimator.fit_predict(X_sub).astype(int)
        kind = "dbscan"
        core_points = int(len(estimator.core_sample_indices_))
    else:
        raise ValueError(f"Unknown model configuration: {model_name}")

    noise_count = int(np.sum(labels == -1)) if kind == "dbscan" else 0
    assigned_labels = labels[labels != -1] if kind == "dbscan" else labels
    counts = pd.Series(assigned_labels).value_counts() if len(assigned_labels) else pd.Series(dtype=int)
    diagnostics = {
        "n_clusters": int(len(np.unique(assigned_labels))) if len(assigned_labels) else 0,
        "noise_count": noise_count,
        "noise_pct": float(noise_count / len(labels) * 100.0),
        "min_cluster_size": int(counts.min()) if len(counts) else 0,
        "max_cluster_size": int(counts.max()) if len(counts) else 0,
        "core_point_count": core_points,
        "n_assigned": int(len(labels) - noise_count),
    }
    return labels, diagnostics


def compare_two_runs(
    run_a: dict[str, Any], run_b: dict[str, Any], model_type: str
) -> dict[str, Any]:
    """Compare two partitions on the intersection of sampled domains."""
    labels_a: dict[int, int] = run_a["labels_by_index"]
    labels_b: dict[int, int] = run_b["labels_by_index"]
    overlap = sorted(set(labels_a).intersection(labels_b))
    y_a = np.asarray([labels_a[i] for i in overlap], dtype=int)
    y_b = np.asarray([labels_b[i] for i in overlap], dtype=int)

    row: dict[str, Any] = {
        "repeat_a": run_a["repeat"],
        "repeat_b": run_b["repeat"],
        "overlap_domains": len(overlap),
        "ari_all": np.nan,
        "noise_status_agreement": np.nan,
        "ari_nonnoise_both": np.nan,
        "nonnoise_overlap_domains": 0,
    }
    if len(overlap) >= 2:
        row["ari_all"] = float(adjusted_rand_score(y_a, y_b))
    if model_type == "dbscan":
        noise_a = y_a == -1
        noise_b = y_b == -1
        if len(overlap):
            row["noise_status_agreement"] = float(np.mean(noise_a == noise_b))
        both_assigned = (~noise_a) & (~noise_b)
        row["nonnoise_overlap_domains"] = int(np.sum(both_assigned))
        if np.sum(both_assigned) >= 2:
            aa = y_a[both_assigned]
            bb = y_b[both_assigned]
            if len(np.unique(aa)) >= 2 and len(np.unique(bb)) >= 2:
                row["ari_nonnoise_both"] = float(adjusted_rand_score(aa, bb))
    return row


def build_candidates(variants: dict[str, pd.DataFrame], args: argparse.Namespace):
    candidates = []
    for variant in variants:
        if variant == "standard_preprocessed":
            candidates.extend([
                ("KMeans_standard_k8", variant, "partition"),
                ("Ward_standard_k8", variant, "partition"),
                ("DBSCAN_standard_min10_eps1.8376", variant, "dbscan"),
            ])
        else:
            candidates.extend([
                ("KMeans_capped_k8", variant, "partition"),
                ("Ward_capped_k7", variant, "partition"),
                ("DBSCAN_capped_min10_eps1.8322", variant, "dbscan"),
            ])
    return candidates


def run_stability_for_candidate(
    model_name: str,
    variant_name: str,
    model_type: str,
    domains: pd.Series,
    values: np.ndarray,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    n = len(domains)
    sample_n = int(math.floor(n * args.sample_fraction))
    rng = np.random.default_rng(args.random_state)
    runs: list[dict[str, Any]] = []
    run_rows: list[dict[str, Any]] = []

    print(f"\n{model_name}: {args.repeats} repeats, {sample_n}/{n} domains per repeat")
    for repeat in range(args.repeats):
        # A deterministic, separate seed for each repeat and candidate.
        sample_idx = np.sort(rng.choice(n, size=sample_n, replace=False))
        seed = args.random_state + repeat * 1009 + (sum(ord(c) for c in model_name) % 10007)
        labels, diag = fit_candidate(model_name, values[sample_idx], seed, args)
        run_obj = {
            "repeat": repeat + 1,
            "indices": sample_idx,
            "labels": labels,
            "labels_by_index": {int(i): int(label) for i, label in zip(sample_idx, labels)},
            "diagnostics": diag,
        }
        runs.append(run_obj)
        run_rows.append({
            "model": model_name,
            "feature_variant": variant_name,
            "repeat": repeat + 1,
            "sample_domains": sample_n,
            "sample_fraction": args.sample_fraction,
            **diag,
        })
        print(
            f"  repeat {repeat + 1:02d}/{args.repeats}: clusters={diag['n_clusters']}, "
            f"noise={diag['noise_pct']:.1f}%"
        )

    pair_rows = []
    for run_a, run_b in itertools.combinations(runs, 2):
        comparison = compare_two_runs(run_a, run_b, model_type)
        pair_rows.append({
            "model": model_name,
            "feature_variant": variant_name,
            **comparison,
        })
    return run_rows, pair_rows


def summarise(run_metrics: pd.DataFrame, pairwise: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, variant), runs in run_metrics.groupby(["model", "feature_variant"], sort=False):
        pairs = pairwise[(pairwise["model"] == model) & (pairwise["feature_variant"] == variant)]
        is_dbscan = model.startswith("DBSCAN_")
        row = {
            "model": model,
            "feature_variant": variant,
            "repeats": int(len(runs)),
            "sample_domains_per_repeat": int(runs["sample_domains"].iloc[0]),
            "mean_clusters": float(runs["n_clusters"].mean()),
            "std_clusters": float(runs["n_clusters"].std(ddof=1)) if len(runs) > 1 else 0.0,
            "mean_noise_pct": float(runs["noise_pct"].mean()),
            "std_noise_pct": float(runs["noise_pct"].std(ddof=1)) if len(runs) > 1 else 0.0,
            "mean_min_cluster_size": float(runs["min_cluster_size"].mean()),
            "mean_max_cluster_size": float(runs["max_cluster_size"].mean()),
            "mean_core_points": float(runs["core_point_count"].mean()) if is_dbscan else np.nan,
            "pair_count": int(len(pairs)),
            "mean_pairwise_ari_all": float(pairs["ari_all"].mean()),
            "median_pairwise_ari_all": float(pairs["ari_all"].median()),
            "std_pairwise_ari_all": float(pairs["ari_all"].std(ddof=1)),
            "mean_overlap_domains": float(pairs["overlap_domains"].mean()),
        }
        if is_dbscan:
            row.update({
                "mean_noise_status_agreement": float(pairs["noise_status_agreement"].mean()),
                "mean_pairwise_ari_nonnoise_both": float(pairs["ari_nonnoise_both"].mean()),
                "median_pairwise_ari_nonnoise_both": float(pairs["ari_nonnoise_both"].median()),
                "mean_nonnoise_overlap_domains": float(pairs["nonnoise_overlap_domains"].mean()),
            })
        else:
            row.update({
                "mean_noise_status_agreement": np.nan,
                "mean_pairwise_ari_nonnoise_both": np.nan,
                "median_pairwise_ari_nonnoise_both": np.nan,
                "mean_nonnoise_overlap_domains": np.nan,
            })
        rows.append(row)
    return pd.DataFrame(rows)


def write_report(
    out_dir: Path,
    domains: pd.Series,
    X: pd.DataFrame,
    args: argparse.Namespace,
    summary: pd.DataFrame,
    pairwise: pd.DataFrame,
) -> None:
    lines = [
        "# SecureMailScope — Repeated-Subsample Stability Results",
        "",
        "## Run configuration",
        f"- Full dataset domains: **{len(domains)}**",
        f"- Model features: **{X.shape[1]}**",
        f"- Repeats per candidate: **{args.repeats}**",
        f"- Sample fraction per repeat: **{args.sample_fraction:.0%}** (without replacement)",
        f"- Domains per repeat: **{int(math.floor(len(domains) * args.sample_fraction))}**",
        f"- Random seed: **{args.random_state}**",
        "- Stability comparison: pairwise ARI on domains present in both subsamples",
        "",
        "## Interpretation guidance",
        "- Higher pairwise ARI indicates more similar partitions across repeated subsamples.",
        "- Pairwise ARI is calculated on the intersection of the two subsamples; domain IDs are aligned before comparison.",
        "- ARI handles arbitrary cluster-number permutations and does not require label matching.",
        "- For DBSCAN, overall ARI treats noise label -1 as a label group; interpret it together with noise-status agreement and assigned-only ARI.",
        "- DBSCAN assigned-only ARI uses only domains labelled non-noise in BOTH runs; it may be unavailable when too few clusters/domains overlap.",
        "- Stability measures repeatability under this resampling design, not security, compliance, or real-world correctness.",
        "- The capped feature matrix is a sensitivity variant, not a replacement for the standard features.",
        "",
        "## Candidate stability summary",
        "",
        "| Model | Mean pairwise ARI | Median pairwise ARI | Mean noise % | Mean clusters |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, r in summary.iterrows():
        lines.append(
            f"| {r['model']} | {r['mean_pairwise_ari_all']:.4f} | "
            f"{r['median_pairwise_ari_all']:.4f} | {r['mean_noise_pct']:.1f} | {r['mean_clusters']:.2f} |"
        )
    lines += [
        "",
        "## DBSCAN-specific diagnostics",
        "",
        "| Model | Mean noise-status agreement | Mean assigned-only ARI | Mean non-noise overlap |",
        "|---|---:|---:|---:|",
    ]
    db = summary[summary["model"].str.startswith("DBSCAN_")]
    if db.empty:
        lines.append("| No DBSCAN candidates | — | — | — |")
    else:
        for _, r in db.iterrows():
            ari = r["mean_pairwise_ari_nonnoise_both"]
            ari_text = f"{ari:.4f}" if pd.notna(ari) else "not available"
            lines.append(
                f"| {r['model']} | {r['mean_noise_status_agreement']:.4f} | "
                f"{ari_text} | {r['mean_nonnoise_overlap_domains']:.1f} |"
            )
    lines += [
        "",
        "## Files generated",
        "- `stability_run_metrics.csv`: cluster-count, noise, core-point and cluster-size diagnostics for every repeat.",
        "- `stability_pairwise_comparisons.csv`: pairwise ARI and DBSCAN-specific comparisons for each pair of repeats.",
        "- `stability_summary.csv`: aggregate stability statistics for each shortlisted candidate.",
        "- `stability_report.md`: this interpretation guide and summary.",
        "",
        "## Limitations and next decision",
        "- These results depend on the selected sample fraction, number of repeats, random seed, and fixed candidate hyperparameters.",
        "- DBSCAN hyperparameters were fixed to the full-data shortlist values during resampling; they were not re-tuned within each subsample.",
        "- Hierarchical Ward clustering is refitted independently on each subsample; clusters are compared only over shared domains.",
        "- A high stability score does not prove that clusters are meaningful. Consider stability together with cluster profiles, size balance, and domain-security interpretation.",
        "- Do not select a final model from one stability statistic alone.",
    ]
    (out_dir / "stability_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    if args.repeats < 3:
        raise ValueError("Use at least 3 repeats; 30 is recommended for the main experiment.")
    if not (0.50 <= args.sample_fraction < 1.0):
        raise ValueError("--sample-fraction must be >= 0.50 and < 1.0.")
    if args.n_init < 1 or args.clip_value <= 0:
        raise ValueError("n-init must be >= 1 and clip-value must be positive.")
    if min(args.kmeans_k, args.ward_standard_k, args.ward_capped_k) < 2:
        raise ValueError("Cluster counts must be >= 2.")
    if args.dbscan_min_samples < 2 or min(args.dbscan_standard_eps, args.dbscan_capped_eps) <= 0:
        raise ValueError("DBSCAN min_samples must be >= 2 and eps values must be positive.")

    project_root = Path.cwd()
    input_path = Path(args.input)
    if not input_path.is_absolute():
        input_path = project_root / input_path
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = project_root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    domain_frame, X = load_matrix(input_path.resolve())
    if len(X) < 100:
        raise ValueError(f"Expected the expanded dataset; only {len(X)} rows were found.")
    domains = domain_frame["domain"].reset_index(drop=True)
    variants = make_variants(X, args.clip_value)
    candidates = build_candidates(variants, args)

    print(f"Input domains: {len(domains)} | Features: {X.shape[1]}")
    print(f"Candidates: {len(candidates)} | Repeats: {args.repeats}")
    run_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []

    for model_name, variant_name, model_type in candidates:
        values = variants[variant_name].to_numpy(dtype=float)
        run_part, pair_part = run_stability_for_candidate(
            model_name, variant_name, model_type, domains, values, args
        )
        run_rows.extend(run_part)
        pair_rows.extend(pair_part)

    run_metrics = pd.DataFrame(run_rows)
    pairwise = pd.DataFrame(pair_rows)
    summary = summarise(run_metrics, pairwise)

    run_metrics.to_csv(output_dir / "stability_run_metrics.csv", index=False)
    pairwise.to_csv(output_dir / "stability_pairwise_comparisons.csv", index=False)
    summary.to_csv(output_dir / "stability_summary.csv", index=False)
    write_report(output_dir, domains, X, args, summary, pairwise)

    print("\nStability analysis completed.")
    print(summary[["model", "mean_pairwise_ari_all", "median_pairwise_ari_all", "mean_noise_pct"]].to_string(index=False))
    print(f"\nReport: {output_dir / 'stability_report.md'}")
    print(f"Summary: {output_dir / 'stability_summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
