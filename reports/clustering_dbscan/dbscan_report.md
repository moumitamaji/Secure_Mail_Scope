# SecureMailScope — DBSCAN Results

## Run configuration
- Observations: **992**
- Model features: **39**
- Feature variants: **standard_preprocessed, continuous_clipped_pm3**
- min_samples values: **5, 10, 15, 20**
- eps quantiles: **0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95**
- Distance metric: **Euclidean**
- Descriptive metadata used for model fitting: **No**
- Descriptive metadata available: **Yes**

## How to interpret these results
- DBSCAN labels dense groups with cluster IDs and labels unassigned observations as **-1 (noise)**.
- Noise is not automatically malicious or insecure; it only means a point did not meet the selected density rule.
- eps values were generated from quantiles of each min_samples k-distance curve. The grid is a structured search, not proof of an optimal eps.
- Silhouette and Davies–Bouldin are calculated after excluding noise points. They describe only the assigned subset and can look favourable when many observations are excluded.
- Compare noise percentage, cluster count, min/max cluster size and profiles alongside those scores.
- Cluster IDs are arbitrary and are not security-risk levels.
- The capped feature matrix is a sensitivity analysis matching the K-Means / hierarchical comparisons.
- SPF/DMARC configuration clusters are not a complete compliance or security audit.

## Parameter-grid overview
- Parameter combinations tested: **56**
- Combinations with at least two non-noise clusters: **37**
- Combinations with all observations assigned to one cluster or fewer: **19**
- Diagnostic shortlist combinations: **21**

The diagnostic shortlist requires at least two clusters, each cluster to meet the configured minimum size, noise percentage not to exceed the configured threshold, and no single cluster to exceed the configured share of assigned observations. This is a transparent screening rule, not an automatic final model selection.

## Diagnostic shortlist

| Feature variant | min_samples | eps | eps quantile | clusters | noise % | min size | max size | silhouette* | DBI* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| standard_preprocessed | 10 | 1.8376 | 0.650 | 4 | 26.4 | 48 | 400 | 0.3384 | 1.1516 |
| continuous_clipped_pm3 | 10 | 1.8322 | 0.650 | 4 | 26.0 | 49 | 402 | 0.3188 | 1.1600 |
| standard_preprocessed | 15 | 2.1320 | 0.700 | 4 | 20.1 | 59 | 439 | 0.3172 | 1.2563 |
| standard_preprocessed | 20 | 2.2495 | 0.700 | 4 | 18.6 | 65 | 446 | 0.3071 | 1.2829 |
| continuous_clipped_pm3 | 15 | 2.0000 | 0.650 | 4 | 23.0 | 51 | 420 | 0.3063 | 1.2050 |
| standard_preprocessed | 15 | 2.0000 | 0.650 | 4 | 23.4 | 51 | 417 | 0.3044 | 1.2018 |
| continuous_clipped_pm3 | 20 | 2.2459 | 0.700 | 4 | 18.2 | 66 | 447 | 0.3042 | 1.2884 |
| standard_preprocessed | 20 | 2.0791 | 0.650 | 4 | 21.5 | 56 | 429 | 0.3023 | 1.2387 |
| continuous_clipped_pm3 | 15 | 2.1204 | 0.700 | 4 | 19.9 | 61 | 438 | 0.2988 | 1.2610 |
| standard_preprocessed | 10 | 2.1867 | 0.750 | 4 | 14.7 | 65 | 451 | 0.2979 | 1.4631 |
| continuous_clipped_pm3 | 20 | 2.0790 | 0.650 | 4 | 21.1 | 57 | 431 | 0.2898 | 1.2428 |
| standard_preprocessed | 10 | 2.0000 | 0.700 | 5 | 20.7 | 10 | 432 | 0.2891 | 1.2341 |
| continuous_clipped_pm3 | 10 | 2.0000 | 0.700 | 5 | 20.5 | 10 | 432 | 0.2876 | 1.2366 |
| continuous_clipped_pm3 | 10 | 2.1733 | 0.750 | 5 | 14.7 | 16 | 452 | 0.2812 | 1.3784 |
| standard_preprocessed | 5 | 2.0638 | 0.800 | 4 | 13.1 | 65 | 458 | 0.2788 | 1.4986 |

*Silhouette and DBI are computed on non-noise observations only. Silhouette may use a reproducible sample as specified in the run configuration; see the metrics CSV for sample size.*

## Files generated
- `dbscan_parameter_grid.csv`: every feature variant × min_samples × eps combination and its diagnostics.
- `dbscan_candidate_shortlist.csv`: parameter combinations passing the stated screening criteria.
- `dbscan_candidate_assignments.csv`: domain-level labels for shortlisted candidates; -1 denotes noise.
- `dbscan_cluster_sizes.csv`: cluster and noise counts, plus core-point counts.
- `dbscan_cluster_feature_profiles.csv`: mean encoded feature values per cluster/noise group.
- `dbscan_cluster_descriptive_profiles.csv`: descriptive metadata summaries, never used for fitting.
- `k_distance_*.png`: sorted k-nearest-neighbour distance curves for selecting eps.
- `dbscan_parameter_diagnostics_*.png`: noise, cluster-count and assigned-only silhouette diagnostics.

## Important dataset caveats
- The 800 StackScan organisation records are balanced at 40 records per industry; industry proportions are not population prevalence estimates.
- The 200 Tranco domains are a general web-domain cohort, not verified organisations; do not assign them industry labels.
- DNS results are time-specific observations. Optional services were excluded from this primary SPF/DMARC model.
- DNS errors are not equivalent to missing DNS records; the 992 eligible domains are the analysis population.

## Next decision
Compare DBSCAN with K-Means and Ward using interpretable group sizes and feature profiles. Do not label DBSCAN noise as malicious. Then perform repeated-subsample stability checks before deciding whether density-based clustering adds value.
