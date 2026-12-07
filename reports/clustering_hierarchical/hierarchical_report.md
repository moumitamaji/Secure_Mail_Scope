# SecureMailScope — Hierarchical Clustering Results

## Run configuration
- Observations: **992**
- Model features: **39**
- Feature variants: **standard_preprocessed, continuous_clipped_pm3**
- Linkage methods: **ward, average, complete, single**
- Cluster-count range: **2–10**
- Distance: **Euclidean**
- Descriptive metadata used for model fitting: **No**

## Interpretation guidance
- Ward linkage merges groups to minimise the increase in within-cluster variance; it is a natural comparison with K-Means.
- Average, complete and single linkage provide alternative definitions of inter-cluster distance.
- Silhouette is better when higher; Davies–Bouldin is better when lower. Neither metric alone determines the best model.
- Inspect cluster sizes: a high score accompanied by tiny clusters may indicate isolated patterns or outliers rather than useful broad groups.
- Cluster identifiers are arbitrary. Do not interpret cluster numbers as security-risk levels.
- SPF and DMARC configuration groupings are not a complete compliance or security audit.
- The capped feature matrix is a sensitivity analysis matching the K-Means experiment, not a replacement for the standard matrix.

## Provisional candidates by linkage and feature variant
Candidates below are selected by maximum silhouette only to make their profiles easy to inspect; they are not final model recommendations.

| Feature variant | Linkage | k | Silhouette | DBI | Min size | Max size | ARI vs K-Means k=8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| standard_preprocessed | ward | 10 | 0.2611 | 1.3310 | 9 | 353 | 0.7221 |
| standard_preprocessed | average | 2 | 0.7128 | 0.5130 | 4 | 988 | 0.0056 |
| standard_preprocessed | complete | 4 | 0.5892 | 0.7344 | 9 | 959 | 0.0411 |
| standard_preprocessed | single | 2 | 0.6466 | 0.4597 | 9 | 983 | 0.0127 |
| continuous_clipped_pm3 | ward | 7 | 0.2449 | 1.6893 | 17 | 366 | 0.6286 |
| continuous_clipped_pm3 | average | 2 | 0.3597 | 0.4999 | 1 | 991 | 0.0003 |
| continuous_clipped_pm3 | complete | 7 | 0.1730 | 1.6453 | 4 | 581 | 0.2227 |
| continuous_clipped_pm3 | single | 2 | 0.3597 | 0.4999 | 1 | 991 | 0.0003 |

## Files generated
- `hierarchical_model_selection_metrics.csv`: full linkage × k × feature-variant metrics.
- `hierarchical_candidate_summaries.csv`: provisional best-silhouette candidate for each linkage and variant.
- `assignments_*.csv`: domain-to-cluster assignments for each provisional candidate.
- `cluster_feature_profiles_*.csv`: mean encoded feature values by cluster.
- `cluster_descriptive_profiles_*.csv`: metadata-based descriptions, kept separate from model fitting.
- `cluster_sizes_*.csv`: cluster population counts.
- `dendrogram_*.png`: truncated dendrogram for each linkage and feature variant.
- `hierarchical_metrics_*.png`: silhouette and Davies–Bouldin comparisons across linkages.

## Important caveats
- The 800 StackScan organisation records are balanced at 40 records per industry; industry proportions are not population prevalence estimates.
- The 200 Tranco domains are a general web-domain cohort, not verified organisations; do not assign them industry labels.
- DNS results are time-specific observations. Optional services were excluded from this primary SPF/DMARC model.
- A DNS error is not equivalent to a missing DNS record; only the 992 eligible domains enter this feature matrix.
- ARI measures partition agreement with K-Means k=8, not correctness or stability.

## Next decision
Compare these results with K-Means, then evaluate DBSCAN and repeated-subsample stability before choosing a final clustering approach.
