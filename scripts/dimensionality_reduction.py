#!/usr/bin/env python3
"""SecureMailScope: PCA and t-SNE dimensionality-reduction visualisation.

This script reads the final preprocessed 992-domain feature matrix and the
existing K-Means / DBSCAN assignments. It does NOT refit the clustering models
or modify the source dataset. Cluster labels are used only to colour the plots.

Run from the SecureMailScope project root:
    python scripts/dimensionality_reduction.py

Default inputs:
    reports/preprocessing_final/domain_feature_matrix.csv
    reports/clustering_kmeans/assignments_standard_preprocessed.csv
    reports/clustering_dbscan/dbscan_candidate_assignments.csv

Default output:
    reports/dimensionality_reduction/
"""
from __future__ import annotations

import argparse
import inspect
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

EXPECTED_ROWS = 992
EXPECTED_FEATURES = 39
DBSCAN_EPS = 1.8376
DBSCAN_MIN_SAMPLES = 10
DBSCAN_EPS_QUANTILE = 0.65


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate PCA and t-SNE embeddings for SecureMailScope."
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
        "--output-dir",
        default="reports/dimensionality_reduction",
        help="Directory where embeddings, plots and report will be saved.",
    )
    parser.add_argument("--perplexity", type=float, default=30.0)
    parser.add_argument("--tsne-iterations", type=int, default=1000)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--project-root",
        default=None,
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
    require_file(path, "feature matrix")
    frame = pd.read_csv(path)
    if "domain" not in frame.columns:
        raise ValueError("Feature matrix must contain a 'domain' column.")
    if frame["domain"].isna().any():
        raise ValueError("Feature matrix contains missing domain identifiers.")
    if frame["domain"].astype(str).duplicated().any():
        duplicates = frame.loc[frame["domain"].astype(str).duplicated(), "domain"].head(10).tolist()
        raise ValueError(f"Duplicate domain identifiers found: {duplicates}")

    domains = frame["domain"].astype(str)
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
            "Use the same 39-feature matrix used by the final clustering runs; "
            "do not use the older pilot or 38-feature matrix."
        )
    frame = frame.copy()
    frame["domain"] = domains
    return frame, X.astype(float)


def assert_same_domain_set(assignments: pd.DataFrame, domains: pd.Series, label: str) -> pd.DataFrame:
    if "domain" not in assignments.columns or "cluster" not in assignments.columns:
        raise ValueError(f"{label} assignments must contain 'domain' and 'cluster' columns.")
    assignments = assignments.copy()
    assignments["domain"] = assignments["domain"].astype(str)
    if assignments["domain"].duplicated().any():
        raise ValueError(f"{label} assignments contain duplicate domains after filtering.")
    expected = set(domains.astype(str))
    actual = set(assignments["domain"])
    missing = sorted(expected - actual)[:8]
    extra = sorted(actual - expected)[:8]
    if missing or extra or len(assignments) != len(domains):
        raise ValueError(
            f"{label} assignments do not match the feature-matrix domain set. "
            f"Rows={len(assignments)}; expected={len(domains)}; "
            f"missing examples={missing}; extra examples={extra}."
        )
    return assignments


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
        & np.isclose(pd.to_numeric(frame["eps"], errors="coerce"), DBSCAN_EPS, atol=0.003, rtol=0)
    )
    if "eps_quantile" in frame.columns:
        mask &= np.isclose(
            pd.to_numeric(frame["eps_quantile"], errors="coerce"),
            DBSCAN_EPS_QUANTILE,
            atol=1e-6,
            rtol=0,
        )
    selected = frame.loc[mask].copy()
    if selected.empty:
        raise ValueError(
            "Could not find the standard DBSCAN candidate (min_samples=10, "
            "eps approximately 1.8376, eps_quantile=0.65)."
        )
    selected = assert_same_domain_set(selected[["domain", "cluster"]], domains, "DBSCAN")
    selected["cluster"] = pd.to_numeric(selected["cluster"], errors="raise").astype(int)
    return selected


def build_tsne(X: pd.DataFrame, perplexity: float, iterations: int, random_state: int) -> np.ndarray:
    if not 0 < perplexity < len(X):
        raise ValueError(f"t-SNE perplexity must be between 0 and {len(X)} (exclusive).")
    if iterations < 250:
        raise ValueError("t-SNE iterations must be at least 250.")
    kwargs = {
        "n_components": 2,
        "perplexity": perplexity,
        "init": "pca",
        "learning_rate": "auto",
        "random_state": random_state,
        "method": "barnes_hut",
    }
    # scikit-learn renamed n_iter to max_iter in newer releases.
    tsne_parameters = inspect.signature(TSNE).parameters
    if "max_iter" in tsne_parameters:
        kwargs["max_iter"] = iterations
    else:
        kwargs["n_iter"] = iterations
    model = TSNE(**kwargs)
    return model.fit_transform(X.to_numpy(dtype=float))


def plot_embedding(
    coords: np.ndarray,
    labels: pd.Series,
    title: str,
    xlabel: str,
    ylabel: str,
    output_path: Path,
    noise_label: int | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 7.5))
    labels_numeric = pd.to_numeric(labels, errors="raise").astype(int).to_numpy()
    unique_labels = sorted(np.unique(labels_numeric).tolist())
    ordinary = [value for value in unique_labels if value != noise_label]
    palette = plt.get_cmap("tab10" if len(ordinary) <= 10 else "tab20")

    for index, cluster_id in enumerate(ordinary):
        mask = labels_numeric == cluster_id
        ax.scatter(
            coords[mask, 0], coords[mask, 1],
            s=24, alpha=0.78, linewidths=0,
            color=palette(index % palette.N), label=f"Cluster {cluster_id}",
        )
    if noise_label is not None and noise_label in unique_labels:
        mask = labels_numeric == noise_label
        ax.scatter(
            coords[mask, 0], coords[mask, 1],
            s=22, alpha=0.55, linewidths=0,
            color="#8c8c8c", label="Noise (-1)",
        )
    ax.set_title(title, fontsize=14, pad=12)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.18, linewidth=0.6)
    ax.legend(title="Existing cluster labels", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_report(
    output_dir: Path,
    row_count: int,
    feature_count: int,
    explained: np.ndarray,
    perplexity: float,
    iterations: int,
    kmeans_labels: pd.Series,
    dbscan_labels: pd.Series,
) -> None:
    cumulative = np.cumsum(explained)
    def components_for(threshold: float) -> str:
        positions = np.flatnonzero(cumulative >= threshold)
        return str(int(positions[0] + 1)) if len(positions) else "not reached"

    k_counts = kmeans_labels.value_counts().sort_index()
    d_counts = dbscan_labels.value_counts().sort_index()
    lines = [
        "# SecureMailScope — PCA and t-SNE Dimensionality Reduction",
        "",
        "## Run configuration",
        f"- Eligible domains: **{row_count}**",
        f"- Input model features: **{feature_count}**",
        "- Input: existing final preprocessed feature matrix (already scaled/encoded)",
        f"- t-SNE perplexity: **{perplexity:g}**",
        f"- t-SNE iterations: **{iterations}**",
        "- Random seed: **42** (unless changed at runtime)",
        "- Existing K-Means / DBSCAN labels were used only to colour the embedding plots.",
        "",
        "## PCA explained variance",
        f"- First principal component: **{explained[0] * 100:.2f}%**",
        f"- First two components combined: **{cumulative[1] * 100:.2f}%**",
        f"- Components needed for at least 80% variance: **{components_for(0.80)}**",
        f"- Components needed for at least 90% variance: **{components_for(0.90)}**",
        f"- Components needed for at least 95% variance: **{components_for(0.95)}**",
        "",
        "## Existing cluster labels shown in the plots",
        "### K-Means Standard k=8",
        "| Cluster | Domains |",
        "|---:|---:|",
    ]
    lines += [f"| {int(cluster)} | {int(count)} |" for cluster, count in k_counts.items()]
    lines += ["", "### DBSCAN Standard", "| Label | Domains |", "|---:|---:|"]
    lines += [
        f"| {'Noise (-1)' if int(cluster) == -1 else f'Cluster {int(cluster)}'} | {int(count)} |"
        for cluster, count in d_counts.items()
    ]
    lines += [
        "",
        "## Interpretation guidance",
        "- PCA is a linear transformation. PC1 and PC2 capture the largest directions of variation, but a 2D PCA plot may not preserve all structure.",
        "- The cumulative explained variance is reported in `pca_explained_variance.csv`; use it to judge how much information the 2D projection retains.",
        "- t-SNE is a nonlinear visualisation method. Its axes have no direct physical meaning, and distances between well-separated groups / global geometry should not be over-interpreted.",
        "- t-SNE often emphasizes local neighbourhood structure; apparent islands do not establish independently validated clusters.",
        "- Cluster labels are existing labels overlaid after embedding. PCA and t-SNE did not train, alter, or validate the clustering models.",
        "- DBSCAN noise (-1) is displayed separately and is not automatically malicious or insecure.",
        "- DNS configuration features describe only the measured SPF/DMARC signals, not complete email security or compliance.",
        "",
        "## Files generated",
        "- `embedding_coordinates.csv`: one row per domain with PCA, t-SNE and existing cluster labels.",
        "- `pca_explained_variance.csv`: variance ratio and cumulative variance for every principal component.",
        "- `pca_explained_variance.png`: scree and cumulative explained variance plot.",
        "- `pca_kmeans_clusters.png`, `pca_dbscan_clusters.png`: PCA projection coloured by existing labels.",
        "- `tsne_kmeans_clusters.png`, `tsne_dbscan_clusters.png`: t-SNE projection coloured by existing labels.",
        "",
        "## Limitations",
        "- The t-SNE embedding depends on perplexity, random seed, optimisation settings and the input feature representation.",
        "- 2D visual separation is not a substitute for quantitative validation or stability testing.",
        "- No independently verified malicious / safe domain labels were available; no risk-detection accuracy is estimated.",
    ]
    (output_dir / "dimensionality_reduction_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    root = Path(args.project_root).resolve() if args.project_root else Path(__file__).resolve().parents[1]
    feature_path = resolve_path(root, args.feature_matrix)
    kmeans_path = resolve_path(root, args.kmeans_assignments)
    dbscan_path = resolve_path(root, args.dbscan_assignments)
    output_dir = resolve_path(root, args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading final feature matrix and existing cluster assignments...")
    frame, X = load_feature_matrix(feature_path)
    domains = frame["domain"]
    kmeans = load_kmeans_labels(kmeans_path, domains)
    dbscan = load_dbscan_labels(dbscan_path, domains)

    print(f"Domains: {len(frame)} | Features: {X.shape[1]}")
    print("Running full PCA...")
    pca = PCA(n_components=min(X.shape[0], X.shape[1]), svd_solver="full")
    pca_all = pca.fit_transform(X.to_numpy(dtype=float))
    explained = pca.explained_variance_ratio_
    pca_2d = pca_all[:, :2]

    print(
        f"PCA variance: PC1={explained[0] * 100:.2f}%, "
        f"PC1+PC2={explained[:2].sum() * 100:.2f}%"
    )
    print(f"Running t-SNE (perplexity={args.perplexity:g}, iterations={args.tsne_iterations})...")
    tsne_2d = build_tsne(X, args.perplexity, args.tsne_iterations, args.random_state)

    kmeans_map = kmeans.set_index("domain")["cluster"]
    dbscan_map = dbscan.set_index("domain")["cluster"]
    ordered_kmeans = domains.map(kmeans_map)
    ordered_dbscan = domains.map(dbscan_map)
    if ordered_kmeans.isna().any() or ordered_dbscan.isna().any():
        raise RuntimeError("Unable to align all existing cluster labels with feature-matrix domains.")

    embeddings = pd.DataFrame({
        "domain": domains,
        "pca_1": pca_2d[:, 0],
        "pca_2": pca_2d[:, 1],
        "tsne_1": tsne_2d[:, 0],
        "tsne_2": tsne_2d[:, 1],
        "kmeans_standard_k8_cluster": pd.to_numeric(ordered_kmeans).astype(int),
        "dbscan_standard_cluster": pd.to_numeric(ordered_dbscan).astype(int),
        "dbscan_standard_is_noise": pd.to_numeric(ordered_dbscan).astype(int).eq(-1),
    })
    embeddings.to_csv(output_dir / "embedding_coordinates.csv", index=False)

    variance = pd.DataFrame({
        "component": [f"PC{i + 1}" for i in range(len(explained))],
        "explained_variance_ratio": explained,
        "explained_variance_percent": explained * 100,
        "cumulative_explained_variance": np.cumsum(explained),
        "cumulative_explained_variance_percent": np.cumsum(explained) * 100,
    })
    variance.to_csv(output_dir / "pca_explained_variance.csv", index=False)

    fig, ax1 = plt.subplots(figsize=(10, 6))
    components = np.arange(1, len(explained) + 1)
    ax1.plot(components, explained * 100, marker="o", markersize=4, label="Individual variance")
    ax1.set_xlabel("Principal component")
    ax1.set_ylabel("Explained variance (%)")
    ax1.set_title("PCA explained variance")
    ax1.grid(alpha=0.2)
    ax2 = ax1.twinx()
    ax2.plot(components, np.cumsum(explained) * 100, marker="s", markersize=3,
             linestyle="--", label="Cumulative variance")
    ax2.set_ylabel("Cumulative explained variance (%)")
    ax2.set_ylim(0, 105)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right")
    fig.tight_layout()
    fig.savefig(output_dir / "pca_explained_variance.png", dpi=180)
    plt.close(fig)

    pc_labels = (
        f"PC1 ({explained[0] * 100:.1f}% variance)",
        f"PC2 ({explained[1] * 100:.1f}% variance)",
    )
    plot_embedding(
        pca_2d, ordered_kmeans, "PCA — existing K-Means Standard k=8 labels",
        pc_labels[0], pc_labels[1], output_dir / "pca_kmeans_clusters.png",
    )
    plot_embedding(
        pca_2d, ordered_dbscan, "PCA — existing DBSCAN Standard labels",
        pc_labels[0], pc_labels[1], output_dir / "pca_dbscan_clusters.png", noise_label=-1,
    )
    plot_embedding(
        tsne_2d, ordered_kmeans, "t-SNE — existing K-Means Standard k=8 labels",
        "t-SNE dimension 1 (arbitrary units)", "t-SNE dimension 2 (arbitrary units)",
        output_dir / "tsne_kmeans_clusters.png",
    )
    plot_embedding(
        tsne_2d, ordered_dbscan, "t-SNE — existing DBSCAN Standard labels",
        "t-SNE dimension 1 (arbitrary units)", "t-SNE dimension 2 (arbitrary units)",
        output_dir / "tsne_dbscan_clusters.png", noise_label=-1,
    )

    write_report(
        output_dir, len(frame), X.shape[1], explained, args.perplexity,
        args.tsne_iterations, ordered_kmeans.astype(int), ordered_dbscan.astype(int),
    )

    print("\nDimensionality reduction completed.")
    print(f"Output folder: {output_dir}")
    print(f"PCA first two components explain {explained[:2].sum() * 100:.2f}% of variance.")
    print("Generated: 5 PNG visualisations, 2 CSV files and dimensionality_reduction_report.md")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
