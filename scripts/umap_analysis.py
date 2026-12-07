#!/usr/bin/env python3
"""SecureMailScope: UMAP dimensionality-reduction visualisation.

This script creates a 2D UMAP embedding from the existing, scaled/encoded
39-feature matrix and colours the points with existing K-Means / DBSCAN labels.
It does not fit or modify any clustering model, and does not change source data.

Run from the SecureMailScope project root:
    python scripts/umap_analysis.py

Install the optional UMAP dependency first:
    python -m pip install --upgrade umap-learn

Default inputs:
    reports/preprocessing_final/domain_feature_matrix.csv
    reports/clustering_kmeans/assignments_standard_preprocessed.csv
    reports/clustering_dbscan/dbscan_candidate_assignments.csv
    reports/dimensionality_reduction/embedding_coordinates.csv (optional; for
        PCA/t-SNE/UMAP local-neighbourhood trustworthiness comparison)

Default outputs:
    reports/umap_analysis/
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import trustworthiness

EXPECTED_ROWS = 992
EXPECTED_FEATURES = 39
DBSCAN_EPS = 1.8376
DBSCAN_MIN_SAMPLES = 10
DBSCAN_EPS_QUANTILE = 0.65


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate UMAP embeddings for SecureMailScope."
    )
    parser.add_argument(
        "--feature-matrix",
        default="reports/preprocessing_final/domain_feature_matrix.csv",
        help="Final preprocessed feature matrix CSV (must include domain column).",
    )
    parser.add_argument(
        "--kmeans-assignments",
        default="reports/clustering_kmeans/assignments_standard_preprocessed.csv",
        help="Existing standard K-Means k=8 assignments CSV.",
    )
    parser.add_argument(
        "--dbscan-assignments",
        default="reports/clustering_dbscan/dbscan_candidate_assignments.csv",
        help="DBSCAN candidate assignments CSV containing shortlisted parameter runs.",
    )
    parser.add_argument(
        "--pca-tsne-coordinates",
        default="reports/dimensionality_reduction/embedding_coordinates.csv",
        help="Existing PCA/t-SNE coordinates CSV; optional for trustworthiness comparison.",
    )
    parser.add_argument(
        "--output-dir",
        default="reports/umap_analysis",
        help="Directory where UMAP coordinates, plots and report will be saved.",
    )
    parser.add_argument("--n-neighbors", type=int, default=15,
                        help="UMAP neighbourhood size (default: 15).")
    parser.add_argument("--min-dist", type=float, default=0.1,
                        help="Minimum distance between embedded points (default: 0.1).")
    parser.add_argument("--metric", default="euclidean",
                        help="Distance metric for high-dimensional input (default: euclidean).")
    parser.add_argument("--random-state", type=int, default=42,
                        help="Random seed for reproducibility (default: 42).")
    parser.add_argument("--trustworthiness-neighbors", type=int, default=15,
                        help="Neighbour count for local-structure trustworthiness (default: 15).")
    parser.add_argument(
        "--project-root", default=None,
        help="Project root. Defaults to the parent of this script's scripts/ directory.",
    )
    return parser.parse_args()


def resolve_path(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def require_file(path: Path, description: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {description}: {path}\n"
            "Check that preprocessing, K-Means and DBSCAN output files exist."
        )


def load_feature_matrix(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    require_file(path, "final feature matrix")
    frame = pd.read_csv(path)
    if "domain" not in frame.columns:
        raise ValueError("Feature matrix must contain a 'domain' column.")
    if frame["domain"].isna().any():
        raise ValueError("Feature matrix contains missing domain identifiers.")
    domains = frame["domain"].astype(str)
    if domains.duplicated().any():
        examples = domains[domains.duplicated()].head(10).tolist()
        raise ValueError(f"Duplicate domain identifiers found: {examples}")

    X = frame.drop(columns=["domain"]).copy()
    non_numeric = X.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric:
        raise TypeError(f"Feature matrix contains non-numeric columns: {non_numeric}")
    values = X.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Feature matrix contains NaN or infinite feature values.")
    constant = X.columns[X.nunique(dropna=False) <= 1].tolist()
    if constant:
        raise ValueError(f"Constant columns remain in the feature matrix: {constant}")
    if len(frame) != EXPECTED_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_ROWS} eligible domains, found {len(frame)}. "
            "Use the final audited 992-domain feature matrix."
        )
    if X.shape[1] != EXPECTED_FEATURES:
        raise ValueError(
            f"Expected {EXPECTED_FEATURES} model features, found {X.shape[1]}. "
            "Use the same 39-feature matrix used by the final clustering runs."
        )
    frame = frame.copy()
    frame["domain"] = domains
    return frame, X.astype(float)


def assert_same_domain_set(assignments: pd.DataFrame, domains: pd.Series,
                           label: str) -> pd.DataFrame:
    if not {"domain", "cluster"}.issubset(assignments.columns):
        raise ValueError(f"{label} assignments must contain 'domain' and 'cluster' columns.")
    out = assignments.copy()
    out["domain"] = out["domain"].astype(str)
    if out["domain"].duplicated().any():
        raise ValueError(f"{label} assignments contain duplicate domains after filtering.")
    expected = set(domains.astype(str))
    actual = set(out["domain"])
    missing = sorted(expected - actual)[:8]
    extra = sorted(actual - expected)[:8]
    if missing or extra or len(out) != len(domains):
        raise ValueError(
            f"{label} assignments do not match the feature-matrix domain set. "
            f"Rows={len(out)}; expected={len(domains)}; "
            f"missing examples={missing}; extra examples={extra}."
        )
    out["cluster"] = pd.to_numeric(out["cluster"], errors="raise").astype(int)
    return out


def load_kmeans_labels(path: Path, domains: pd.Series) -> pd.DataFrame:
    require_file(path, "K-Means standard k=8 assignments")
    frame = pd.read_csv(path)
    if "feature_variant" in frame.columns:
        frame = frame.loc[frame["feature_variant"].astype(str).eq("standard_preprocessed")]
    if "candidate_k" in frame.columns:
        frame = frame.loc[pd.to_numeric(frame["candidate_k"], errors="coerce").eq(8)]
    if frame.empty:
        raise ValueError("No standard_preprocessed K-Means k=8 rows found in assignments file.")
    return assert_same_domain_set(frame[["domain", "cluster"]], domains, "K-Means")


def load_dbscan_labels(path: Path, domains: pd.Series) -> pd.DataFrame:
    require_file(path, "DBSCAN candidate assignments")
    frame = pd.read_csv(path)
    required = {"feature_variant", "min_samples", "eps", "domain", "cluster"}
    missing_columns = sorted(required - set(frame.columns))
    if missing_columns:
        raise ValueError(f"DBSCAN assignments missing required columns: {missing_columns}")

    mask = (
        frame["feature_variant"].astype(str).eq("standard_preprocessed")
        & pd.to_numeric(frame["min_samples"], errors="coerce").eq(DBSCAN_MIN_SAMPLES)
        & np.isclose(pd.to_numeric(frame["eps"], errors="coerce"), DBSCAN_EPS,
                     atol=0.003, rtol=0)
    )
    if "eps_quantile" in frame.columns:
        mask &= np.isclose(
            pd.to_numeric(frame["eps_quantile"], errors="coerce"),
            DBSCAN_EPS_QUANTILE, atol=1e-6, rtol=0,
        )
    selected = frame.loc[mask, ["domain", "cluster"]].copy()
    if selected.empty:
        raise ValueError(
            "Could not find the standard DBSCAN candidate "
            "(min_samples=10, eps approximately 1.8376, eps_quantile=0.65)."
        )
    return assert_same_domain_set(selected, domains, "DBSCAN")


def plot_embedding(coords: np.ndarray, labels: pd.Series, title: str,
                   output_path: Path, noise_label: int | None = None) -> None:
    label_values = pd.to_numeric(labels, errors="raise").astype(int).to_numpy()
    unique_labels = sorted(np.unique(label_values).tolist())
    ordinary = [value for value in unique_labels if value != noise_label]
    palette = plt.get_cmap("tab10" if len(ordinary) <= 10 else "tab20")

    fig, ax = plt.subplots(figsize=(10.5, 7.5))
    for index, cluster_id in enumerate(ordinary):
        mask = label_values == cluster_id
        ax.scatter(coords[mask, 0], coords[mask, 1], s=24, alpha=0.8,
                   linewidths=0, color=palette(index % palette.N),
                   label=f"Cluster {cluster_id}")
    if noise_label is not None and noise_label in unique_labels:
        mask = label_values == noise_label
        ax.scatter(coords[mask, 0], coords[mask, 1], s=22, alpha=0.55,
                   linewidths=0, color="#8c8c8c", label="Noise (-1)")
    ax.set_title(title, fontsize=14, pad=12)
    ax.set_xlabel("UMAP dimension 1 (arbitrary units)")
    ax.set_ylabel("UMAP dimension 2 (arbitrary units)")
    ax.grid(alpha=0.18, linewidth=0.6)
    ax.legend(title="Existing cluster labels", bbox_to_anchor=(1.02, 1),
              loc="upper left")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def compute_trustworthiness(X: np.ndarray, coords: np.ndarray, n_neighbors: int) -> float:
    if not 1 <= n_neighbors < len(X) / 2:
        raise ValueError(
            f"trustworthiness-neighbors must be >=1 and < n_samples/2 ({len(X)/2:g})."
        )
    return float(trustworthiness(X, coords, n_neighbors=n_neighbors, metric="euclidean"))


def load_prior_embeddings(path: Path, domains: pd.Series) -> pd.DataFrame | None:
    if not path.is_file():
        print(f"NOTE: Prior PCA/t-SNE coordinates not found; skipping their trustworthiness comparison: {path}")
        return None
    prior = pd.read_csv(path)
    required = {"domain", "pca_1", "pca_2", "tsne_1", "tsne_2"}
    missing = sorted(required - set(prior.columns))
    if missing:
        print(f"NOTE: Prior coordinates file is missing {missing}; skipping PCA/t-SNE comparison.")
        return None
    prior = prior.copy()
    prior["domain"] = prior["domain"].astype(str)
    if prior["domain"].duplicated().any():
        raise ValueError("Prior PCA/t-SNE coordinate file contains duplicate domains.")
    indexed = prior.set_index("domain")
    expected = set(domains.astype(str))
    actual = set(indexed.index)
    if expected != actual:
        print("NOTE: Prior PCA/t-SNE coordinates do not have exactly the same domain set; skipping comparison.")
        return None
    return indexed.loc[domains.astype(str)].reset_index()


def write_report(output_dir: Path, row_count: int, feature_count: int,
                 n_neighbors: int, min_dist: float, metric: str,
                 random_state: int, trust_k: int,
                 umap_trust: float, pca_tsne_scores: dict[str, float] | None,
                 kmeans_labels: pd.Series, dbscan_labels: pd.Series) -> None:
    k_counts = kmeans_labels.value_counts().sort_index()
    d_counts = dbscan_labels.value_counts().sort_index()
    lines = [
        "# SecureMailScope — UMAP Dimensionality Reduction",
        "",
        "## Run configuration",
        f"- Eligible domains: **{row_count}**",
        f"- Input model features: **{feature_count}**",
        "- Input: existing final preprocessed feature matrix (already scaled/encoded)",
        "- Embedding dimensions: **2**",
        f"- n_neighbors: **{n_neighbors}**",
        f"- min_dist: **{min_dist:g}**",
        f"- Metric: **{metric}**",
        f"- Random state: **{random_state}**",
        "- Existing K-Means / DBSCAN labels were used only to colour the embedding plots.",
        "",
        "## Local-neighbourhood trustworthiness",
        f"- UMAP trustworthiness (k={trust_k}): **{umap_trust:.4f}**",
        "- Trustworthiness measures how well local neighbourhood relationships in the original feature space are preserved in the 2D embedding.",
        "- It is a dimensionality-reduction diagnostic, not a clustering score or security-risk metric.",
    ]
    if pca_tsne_scores:
        lines += [f"- PCA trustworthiness (k={trust_k}): **{pca_tsne_scores['pca']:.4f}**",
                  f"- t-SNE trustworthiness (k={trust_k}): **{pca_tsne_scores['tsne']:.4f}**"]
    else:
        lines += ["- PCA/t-SNE trustworthiness comparison: **not calculated** (prior coordinates file unavailable or incompatible)."]

    lines += [
        "",
        "## Existing cluster labels shown in the plots",
        "### K-Means Standard k=8",
        "| Cluster | Domains |", "|---:|---:|",
    ]
    lines += [f"| {int(cluster)} | {int(count)} |" for cluster, count in k_counts.items()]
    lines += ["", "### DBSCAN Standard", "| Label | Domains |", "|---:|---:|"]
    lines += [f"| {'Noise (-1)' if int(cluster) == -1 else f'Cluster {int(cluster)}'} | {int(count)} |"
              for cluster, count in d_counts.items()]
    lines += [
        "",
        "## Interpretation guidance",
        "- UMAP is a nonlinear manifold-learning technique that constructs a low-dimensional representation based on neighbourhood relationships.",
        "- n_neighbors controls the approximate local-to-global scale: smaller values emphasize more local structure; larger values consider broader neighbourhoods.",
        "- min_dist controls how tightly points may pack together in the low-dimensional representation; smaller values can create more compact groups.",
        "- UMAP axes have no direct physical meaning. Do not interpret absolute coordinates or global distances between groups as original-space distances.",
        "- Existing cluster labels are overlaid after embedding. UMAP did not train, alter, or validate K-Means or DBSCAN.",
        "- Visible islands or separation do not independently prove that the clusters are correct.",
        "- DBSCAN noise (-1) is displayed separately and is not automatically malicious or insecure.",
        "- DNS configuration features describe the measured SPF/DMARC signals, not complete email security or compliance.",
        "",
        "## Files generated",
        "- `umap_coordinates.csv`: one row per domain with UMAP coordinates and existing cluster labels.",
        "- `umap_kmeans_clusters.png`: UMAP projection coloured by existing K-Means labels.",
        "- `umap_dbscan_clusters.png`: UMAP projection coloured by existing DBSCAN labels.",
        "- `embedding_quality_comparison.csv`: trustworthiness for UMAP and, when prior coordinates are available, PCA and t-SNE.",
        "",
        "## Limitations",
        "- UMAP results depend on n_neighbors, min_dist, metric, random seed, and the input feature representation.",
        "- A single parameter setting is an exploratory visualisation, not a parameter-optimised or stability-validated embedding.",
        "- Two-dimensional visual separation is not a substitute for quantitative clustering validation.",
        "- No independently verified malicious/safe-domain labels were available; no risk-detection accuracy is estimated.",
    ]
    (output_dir / "umap_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    root = Path(args.project_root).resolve() if args.project_root else Path(__file__).resolve().parents[1]
    feature_path = resolve_path(root, args.feature_matrix)
    kmeans_path = resolve_path(root, args.kmeans_assignments)
    dbscan_path = resolve_path(root, args.dbscan_assignments)
    prior_path = resolve_path(root, args.pca_tsne_coordinates)
    output_dir = resolve_path(root, args.output_dir)

    if args.n_neighbors < 2:
        raise ValueError("UMAP n_neighbors must be at least 2.")
    if not 0.0 <= args.min_dist:
        raise ValueError("UMAP min_dist must be zero or greater.")
    if args.trustworthiness_neighbors < 1:
        raise ValueError("trustworthiness-neighbors must be at least 1.")

    # Import lazily so the script can provide a clear installation instruction.
    try:
        import umap  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "The UMAP package is not installed in this Python environment.\n"
            "Activate your project virtual environment, then run:\n"
            "    python -m pip install --upgrade umap-learn\n"
            "Then run this script again."
        ) from exc

    print("Loading final feature matrix and existing cluster assignments...")
    frame, X = load_feature_matrix(feature_path)
    domains = frame["domain"]
    kmeans = load_kmeans_labels(kmeans_path, domains)
    dbscan = load_dbscan_labels(dbscan_path, domains)
    kmeans_labels = domains.map(kmeans.set_index("domain")["cluster"])
    dbscan_labels = domains.map(dbscan.set_index("domain")["cluster"])
    if kmeans_labels.isna().any() or dbscan_labels.isna().any():
        raise RuntimeError("Unable to align all existing cluster labels with feature-matrix domains.")
    kmeans_labels = kmeans_labels.astype(int)
    dbscan_labels = dbscan_labels.astype(int)

    print(f"Domains: {len(frame)} | Features: {X.shape[1]}")
    print(f"Running UMAP (n_neighbors={args.n_neighbors}, min_dist={args.min_dist:g}, metric={args.metric})...")
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=args.n_neighbors,
        min_dist=args.min_dist,
        metric=args.metric,
        random_state=args.random_state,
        transform_seed=args.random_state,
        n_jobs=1,
        verbose=True,
    )
    coords = reducer.fit_transform(X.to_numpy(dtype=float))
    coords = np.asarray(coords, dtype=float)
    if coords.shape != (len(frame), 2) or not np.isfinite(coords).all():
        raise RuntimeError(f"UMAP returned invalid coordinates with shape {coords.shape}.")

    output_dir.mkdir(parents=True, exist_ok=True)
    embeddings = pd.DataFrame({
        "domain": domains,
        "umap_1": coords[:, 0],
        "umap_2": coords[:, 1],
        "kmeans_standard_k8_cluster": kmeans_labels,
        "dbscan_standard_cluster": dbscan_labels,
        "dbscan_standard_is_noise": dbscan_labels.eq(-1),
    })
    embeddings.to_csv(output_dir / "umap_coordinates.csv", index=False)

    plot_embedding(coords, kmeans_labels,
                   "UMAP — existing K-Means Standard k=8 labels",
                   output_dir / "umap_kmeans_clusters.png")
    plot_embedding(coords, dbscan_labels,
                   "UMAP — existing DBSCAN Standard labels",
                   output_dir / "umap_dbscan_clusters.png", noise_label=-1)

    print("Calculating local-neighbourhood trustworthiness...")
    trust_k = args.trustworthiness_neighbors
    X_values = X.to_numpy(dtype=float)
    quality_rows = [{
        "embedding": "UMAP",
        "trustworthiness_neighbors": trust_k,
        "trustworthiness": compute_trustworthiness(X_values, coords, trust_k),
        "available": True,
    }]
    prior = load_prior_embeddings(prior_path, domains)
    prior_scores: dict[str, float] | None = None
    if prior is not None:
        pca_coords = prior[["pca_1", "pca_2"]].to_numpy(dtype=float)
        tsne_coords = prior[["tsne_1", "tsne_2"]].to_numpy(dtype=float)
        for name, low_dim in [("PCA", pca_coords), ("t-SNE", tsne_coords)]:
            if not np.isfinite(low_dim).all():
                raise ValueError(f"Prior {name} coordinates contain non-finite values.")
            score = compute_trustworthiness(X_values, low_dim, trust_k)
            quality_rows.append({
                "embedding": name,
                "trustworthiness_neighbors": trust_k,
                "trustworthiness": score,
                "available": True,
            })
            if prior_scores is None:
                prior_scores = {}
            prior_scores[name.lower().replace("-", "")] = score
    quality = pd.DataFrame(quality_rows)
    quality.to_csv(output_dir / "embedding_quality_comparison.csv", index=False)

    # Normalize key names for the report helper.
    report_scores = None
    if prior_scores is not None:
        report_scores = {"pca": prior_scores["pca"], "tsne": prior_scores["tsne"]}
    umap_trust = float(quality.loc[quality["embedding"].eq("UMAP"), "trustworthiness"].iloc[0])
    write_report(
        output_dir, len(frame), X.shape[1], args.n_neighbors, args.min_dist,
        args.metric, args.random_state, trust_k, umap_trust, report_scores,
        kmeans_labels, dbscan_labels,
    )

    print("\nUMAP dimensionality reduction completed.")
    print(f"Output folder: {output_dir}")
    print(f"UMAP trustworthiness (k={trust_k}): {umap_trust:.4f}")
    if report_scores:
        print(f"PCA trustworthiness: {report_scores['pca']:.4f}")
        print(f"t-SNE trustworthiness: {report_scores['tsne']:.4f}")
    print("Generated: 2 PNG plots, 2 CSV files and umap_report.md")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
