# SecureMailScope — Anomaly Detection Results

## Run configuration
- Eligible domains: **992**
- Numeric model input features: **39**
- Input feature matrix: `reports\preprocessing_final\domain_feature_matrix.csv`
- Isolation Forest estimators: **400**
- Isolation Forest max_samples: **auto** (up to 256 per tree for this dataset size)
- LOF neighbours: **100**
- Exact unique feature patterns: **607**
- Largest identical-feature group: **83 domains**
- LOF k was raised above the largest exact-duplicate group to avoid zero-radius duplicate-neighbour artefacts.
- LOF metric: **Euclidean**
- Random seed: **42**
- Review thresholds: **5%, 10%, 15%**
- Feature matrix was already scaled/encoded; no additional scaling was applied.
- Domain identifier and descriptive metadata were not used as model inputs.

## Algorithm comparison
- Isolation Forest isolates unusual observations through random feature/value partitions.
- Local Outlier Factor compares each observation's local density with the density of its neighbours.
- Higher reported anomaly scores mean more unusual relative to the fitted dataset for that detector.
- Spearman correlation between the two raw anomaly-score rankings: **0.7592**.
- Raw score scales differ between algorithms; compare rankings and flagged-set overlap, not raw magnitudes.

## Threshold summary
| Model | Review threshold | Flagged domains | Actual share |
|---|---:|---:|---:|
| Isolation Forest | 5% | 50 | 5.0% |
| Local Outlier Factor | 5% | 50 | 5.0% |
| Isolation Forest | 10% | 100 | 10.1% |
| Local Outlier Factor | 10% | 100 | 10.1% |
| Isolation Forest | 15% | 149 | 15.0% |
| Local Outlier Factor | 15% | 149 | 15.0% |

## Model overlap at 10% review threshold
- Isolation Forest flagged: **100** domains.
- LOF flagged: **100** domains.
- Flagged by both: **47** domains.
- Jaccard overlap: **0.3072**.
- Same flag decision across all domains: **89.31%**.

## Interpretation and safety guidance
- An anomaly means an observation is unusual relative to the dataset and detector settings; it does not mean malicious, compromised, unsafe, or non-compliant.
- Isolation Forest and LOF detect different kinds of unusualness, so disagreement between their flags is expected and should be reviewed.
- The 5%, 10%, and 15% thresholds are analyst-review volumes for sensitivity comparison, not ground-truth contamination rates or calibrated risk probabilities.
- DNS/security metadata are joined only after scoring to describe flagged domains; they are not model inputs.
- Source cohort, industry, country, company name, domain text and existing cluster labels are excluded from detector fitting.
- No verified malicious/safe labels were provided; precision, recall, accuracy or malicious-domain detection rates cannot be calculated.
- DNS observations are time-specific, and SPF/DMARC do not cover every aspect of email security.

## Generated files
- `anomaly_domain_scores.csv`: score, percentile rank, threshold flags and post-hoc DNS metadata for every domain.
- `anomaly_threshold_summary.csv`: flagged counts at each review threshold.
- `anomaly_model_overlap.csv`: overlap and agreement between Isolation Forest and LOF flags.
- `top_if_anomalies.csv`, `top_lof_anomalies.csv`: highest-ranked unusual domains for review.
- `anomaly_configuration_profiles.csv`: SPF/DMARC/MX profile summaries among flagged domains.
- `anomaly_cluster_profiles.csv`: anomaly-flag rates across existing K-Means/DBSCAN groups, when assignments are present.
- `anomaly_score_distributions.png`, `anomaly_overlap_top10pct.png`: diagnostic plots.

## Reproducibility note
The models are fitted once on the full eligible feature matrix using a fixed random seed. The percentage thresholds are applied to each model's ranked scores after fitting, which allows review-volume comparisons without interpreting either detector's score as a probability.
