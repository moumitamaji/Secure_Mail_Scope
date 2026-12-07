# SecureMailScope — Single Compliance-Score Quantile Baseline

## Scope and data eligibility
- Audited source rows: **1000**
- Domains with observed critical SPF/DMARC DNS outcomes scored: **992**
- Rows with critical DNS uncertainty are excluded, not assigned a zero score.
- Source cohort, industry, country, company name, domain text, and cluster labels are not score inputs.

## Score definition
The mandatory single baseline is a project-specific, rule-based **0–100 posture score**. It is a transparent comparison baseline, not an externally certified compliance standard, legal determination, or calibrated probability of security.

| Component | Maximum points | Rule summary |
|---|---:|---|
| SPF record present | 15 | 15 when SPF is observed present; otherwise 0 |
| Single SPF record | 5 | 5 when exactly one SPF record is observed; otherwise 0 |
| SPF qualifier strength | 20 | -all 20; ~all 12; ?all 6; redirect without all 8; no all/redirect 4; multiple/malformed 0 |
| Single DMARC record | 5 | 5 when one DMARC record is observed; otherwise 0 |
| DMARC policy | 25 | reject 25; quarantine 18; none 7; absent/unknown 0 |
| DMARC subdomain policy | 10 | reject 10; quarantine 7; none 3; not_set inherits main policy; absent/unknown 0 |
| DMARC pct coverage | 10 | 0.1 point per configured percentage point (0–100); missing/not applicable 0 |
| DMARC aggregate reporting (rua) | 5 | 5 when an RUA destination is observed; otherwise 0 |
| DKIM/SPF alignment strictness | 5 | Each strict alignment 2.5; each relaxed alignment 1.5; missing 0 |
| **Total** | **100** | Components are summed and bounded to 0–100 |

The SPF qualifier class is taken from the corrected raw-DNS-derived audit file, not the older parser column. The DMARC subdomain value `not_set` is treated as inheritance from the main DMARC policy for this baseline.

## Single-score quantile baseline
- 25th percentile threshold: **40.00**
- 50th percentile threshold (median): **68.00**
- 75th percentile threshold: **88.00**
- Ties are kept together; quantile bands may therefore not contain exactly 25% each.

| Band | Interpretation | Domains | Share |
|---|---|---:|---:|
| Q1 | Lowest baseline-score band | 314 | 31.7% |
| Q2 | Lower-middle baseline-score band | 201 | 20.3% |
| Q3 | Upper-middle baseline-score band | 254 | 25.6% |
| Q4 | Highest baseline-score band | 223 | 22.5% |

## Average score-component contribution
| Component | Mean points awarded |
|---|---:|
| SPF record present | 13.49 |
| Single SPF record | 4.45 |
| SPF qualifier strength | 13.83 |
| Single DMARC record | 3.44 |
| DMARC policy | 11.30 |
| DMARC subdomain policy | 4.39 |
| DMARC pct coverage | 6.79 |
| DMARC aggregate reporting (rua) | 2.67 |
| DKIM/SPF alignment strictness | 2.16 |

## Exposure-score separation between existing groups
The baseline score is compared post hoc against the saved K-Means, Ward, and DBSCAN assignments. Scores are not model inputs in these clustering runs. These are descriptive comparisons, not independent validation against a ground-truth exposure label.

| Candidate | Groups | Median score range | Between-group eta-squared | Kruskal p-value | Quantile/group Cramér's V |
|---|---:|---:|---:|---:|---:|
| K-Means standard k=8 | 8 | 58.00 | 0.615 | 1.97e-105 | 0.516 |
| Ward standard k=8 | 8 | 58.00 | 0.614 | 3.38e-104 | 0.505 |
| DBSCAN standard | 5 | 48.00 | 0.698 | 3.15e-127 | 0.573 |

### How to read separation statistics
- Median score range is the difference between the highest and lowest group median.
- Between-group eta-squared is the share of score variance associated with group membership in this dataset.
- Kruskal–Wallis tests whether group score distributions differ; a small p-value does not establish practical importance or causation.
- Cramér's V describes association between cluster membership and score-quantile band.
- For DBSCAN, noise (-1) is retained as a separate descriptive group, not as a malicious/insecure class.

## Sector / organisation-type summary
Industry summaries are generated only for the StackScan organisation cohort. The source sample was deliberately stratified at 40 organisations per industry, so these numbers are sample comparisons, not population prevalence estimates. Tranco entries are not verified organisations and are excluded from sector statistics.

| Industry | Domains | Mean score | Median score | Q1 lowest-score share | Q4 highest-score share |
|---|---:|---:|---:|---:|---:|
| Automotive | 40 | 70.72 | 75.00 | 22.5% | 32.5% |
| Banking | 39 | 87.00 | 90.00 | 5.1% | 59.0% |
| Computer Software | 40 | 60.52 | 65.00 | 35.0% | 30.0% |
| Construction | 40 | 65.09 | 70.50 | 32.5% | 17.5% |
| Consumer Goods | 40 | 67.35 | 68.00 | 25.0% | 17.5% |
| Education Management | 38 | 66.89 | 65.00 | 21.1% | 13.2% |
| Electrical/Electronic Manufacturing | 40 | 75.97 | 84.00 | 15.0% | 30.0% |
| Financial Services | 40 | 68.44 | 76.50 | 27.5% | 27.5% |
| Food & Beverages | 40 | 70.69 | 75.00 | 17.5% | 22.5% |
| Government Administration | 40 | 72.53 | 73.00 | 22.5% | 30.0% |
| Higher Education | 39 | 63.91 | 68.00 | 28.2% | 12.8% |
| Hospital & Health Care | 39 | 73.13 | 83.00 | 20.5% | 38.5% |
| Hospitality | 40 | 72.42 | 80.00 | 17.5% | 35.0% |
| Information Technology and Services | 40 | 69.21 | 73.00 | 20.0% | 20.0% |
| Insurance | 40 | 78.67 | 90.00 | 10.0% | 55.0% |
| Logistics and Supply Chain | 40 | 71.92 | 74.00 | 20.0% | 25.0% |
| Non-Profit Organization Management | 40 | 53.85 | 60.00 | 42.5% | 7.5% |
| Oil & Energy | 40 | 66.20 | 68.00 | 25.0% | 25.0% |
| Real Estate | 39 | 59.67 | 60.00 | 41.0% | 12.8% |
| Retail | 40 | 70.85 | 75.50 | 22.5% | 25.0% |

## Limitations and responsible interpretation
- This weighted score is a project-defined baseline. The weights are explicit design choices, not an official SPF/DMARC compliance formula.
- A higher score means a stronger configuration under this rubric only; it does not prove a domain is secure, compliant, trustworthy, or free from spoofing.
- SPF and DMARC are only part of email security. The score does not validate record syntax end-to-end, DNS propagation, sending-source inventories, DKIM signing, TLS policy retrieval, or operational enforcement.
- RUA reporting receives points for monitoring visibility; reporting presence is not itself an enforcement policy.
- The score is based on a time-specific DNS snapshot; results can change as DNS records change.
- Cluster/industry comparisons are post-hoc descriptions. Industry and source cohort are not included in the score.
- The score should not be presented as a malicious-domain probability or a legal/compliance certification.

## Generated files
- `domain_compliance_score.csv`: one score and score breakdown per eligible domain, with quantile band.
- `score_quantile_summary.csv`: score cut points and band counts.
- `score_by_cluster.csv`: score distributions within K-Means, Ward, and DBSCAN groups.
- `exposure_separation_statistics.csv`: between-group score separation statistics.
- `cluster_score_quantile_crosstab.csv`: cluster-by-score-band counts.
- `score_by_industry.csv`: descriptive organisation-sector score profile for StackScan only.
- `baseline_score_distribution.png`: overall score distribution and quantile counts.
- `score_by_*.png`: median baseline score by saved cluster candidate.

## Input assignments used
- reports\clustering_kmeans\assignments_standard_preprocessed.csv
- reports\final_validation\refitted_Ward_standard_k8_assignments.csv
- reports\clustering_dbscan\dbscan_candidate_assignments.csv
