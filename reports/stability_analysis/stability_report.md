# SecureMailScope — Repeated-Subsample Stability Results

## Run configuration
- Full dataset domains: **992**
- Model features: **39**
- Repeats per candidate: **30**
- Sample fraction per repeat: **80%** (without replacement)
- Domains per repeat: **793**
- Random seed: **42**
- Stability comparison: pairwise ARI on domains present in both subsamples

## Interpretation guidance
- Higher pairwise ARI indicates more similar partitions across repeated subsamples.
- Pairwise ARI is calculated on the intersection of the two subsamples; domain IDs are aligned before comparison.
- ARI handles arbitrary cluster-number permutations and does not require label matching.
- For DBSCAN, overall ARI treats noise label -1 as a label group; interpret it together with noise-status agreement and assigned-only ARI.
- DBSCAN assigned-only ARI uses only domains labelled non-noise in BOTH runs; it may be unavailable when too few clusters/domains overlap.
- Stability measures repeatability under this resampling design, not security, compliance, or real-world correctness.
- The capped feature matrix is a sensitivity variant, not a replacement for the standard features.

## Candidate stability summary

| Model | Mean pairwise ARI | Median pairwise ARI | Mean noise % | Mean clusters |
|---|---:|---:|---:|---:|
| KMeans_standard_k8 | 0.9510 | 0.9640 | 0.0 | 8.00 |
| Ward_standard_k8 | 0.8651 | 0.8812 | 0.0 | 8.00 |
| DBSCAN_standard_min10_eps1.8376 | 0.9543 | 0.9560 | 27.9 | 4.07 |
| KMeans_capped_k8 | 0.8514 | 0.8568 | 0.0 | 8.00 |
| Ward_capped_k7 | 0.7606 | 0.7781 | 0.0 | 7.00 |
| DBSCAN_capped_min10_eps1.8322 | 0.9523 | 0.9550 | 27.6 | 4.07 |

## DBSCAN-specific diagnostics

| Model | Mean noise-status agreement | Mean assigned-only ARI | Mean non-noise overlap |
|---|---:|---:|---:|
| DBSCAN_standard_min10_eps1.8376 | 0.9844 | 0.9983 | 452.3 |
| DBSCAN_capped_min10_eps1.8322 | 0.9837 | 0.9983 | 453.6 |

## Files generated
- `stability_run_metrics.csv`: cluster-count, noise, core-point and cluster-size diagnostics for every repeat.
- `stability_pairwise_comparisons.csv`: pairwise ARI and DBSCAN-specific comparisons for each pair of repeats.
- `stability_summary.csv`: aggregate stability statistics for each shortlisted candidate.
- `stability_report.md`: this interpretation guide and summary.

## Limitations and next decision
- These results depend on the selected sample fraction, number of repeats, random seed, and fixed candidate hyperparameters.
- DBSCAN hyperparameters were fixed to the full-data shortlist values during resampling; they were not re-tuned within each subsample.
- Hierarchical Ward clustering is refitted independently on each subsample; clusters are compared only over shared domains.
- A high stability score does not prove that clusters are meaningful. Consider stability together with cluster profiles, size balance, and domain-security interpretation.
- Do not select a final model from one stability statistic alone.