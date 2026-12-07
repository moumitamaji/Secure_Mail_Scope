# SecureMailScope — Final Comparative Validation

## Scope
- Feature-matrix domains: **992**
- Audited raw-data rows available: **992** (only feature-matrix domains are profiled)
- Candidate models compared: **6**
- This script reads existing outputs; it does not refit models or modify source data.
- Descriptive DNS metadata are used only after clustering to interpret groups; they are not model inputs.

## Candidate comparison
| Candidate | Clusters | Noise % | Min size | Max size | Silhouette | DBI | Mean stability ARI |
|---|---:|---:|---:|---:|---:|---:|---:|
| KMeans_standard_k8 | 8 | 0.0 | 5 | 376 | 0.262 | 1.100 | 0.951 |
| KMeans_capped_k8 | 8 | 0.0 | 53 | 232 | 0.252 | 1.835 | 0.851 |
| Ward_standard_k8 | 8 | 0.0 | 9 | 353 | 0.241 | 1.123 | 0.865 |
| Ward_capped_k7 | 7 | 0.0 | 17 | 366 | 0.245 | 1.689 | 0.761 |
| DBSCAN_standard_min10_eps1.8376 | 4 | 26.4 | 48 | 400 | 0.338 | 1.152 | 0.954 |
| DBSCAN_capped_min10_eps1.8322 | 4 | 26.0 | 49 | 402 | 0.319 | 1.160 | 0.952 |

### Metric comparability warning
- DBSCAN silhouette and Davies–Bouldin are computed on non-noise assigned observations only; the silhouette uses the recorded reproducible sample size (usually 300).
- K-Means and Ward values are copied from their existing model-selection runs. The scores should be interpreted with their evaluation scopes, not treated as perfectly like-for-like rankings.
- Mean stability ARI is based on 30 repeated 80% subsamples; it measures repeatability under that design, not security or ground-truth correctness.
- Candidate cluster labels are arbitrary. Cluster numbers are not security-risk levels.

## Cluster posture interpretation
Posture definitions use the audited SPF/DMARC presence flags: SPF + DMARC, SPF only, DMARC only, or Neither. These describe observed DNS configuration, not a complete mail-security assessment.

### KMeans_standard_k8
- **Cluster 1 (n=158):** SPF + DMARC: 154 (97.5%), SPF only: 4 (2.5%)
- **Cluster 4 (n=178):** SPF + DMARC: 118 (66.3%), SPF only: 60 (33.7%)
- **Cluster 0 (n=239):** SPF only: 151 (63.2%), Neither: 83 (34.7%), SPF + DMARC: 5 (2.1%)
- **Cluster 2 (n=376):** SPF + DMARC: 359 (95.5%), DMARC only: 17 (4.5%)
- **Cluster 3 (n=15):** SPF + DMARC: 15 (100.0%)
- **Cluster 6 (n=5):** SPF + DMARC: 5 (100.0%)
- **Cluster 7 (n=12):** SPF + DMARC: 11 (91.7%), SPF only: 1 (8.3%)
- **Cluster 5 (n=9):** SPF only: 7 (77.8%), SPF + DMARC: 2 (22.2%)

### KMeans_capped_k8
- **Cluster 6 (n=53):** SPF + DMARC: 52 (98.1%), SPF only: 1 (1.9%)
- **Cluster 0 (n=59):** SPF + DMARC: 58 (98.3%), SPF only: 1 (1.7%)
- **Cluster 1 (n=232):** SPF only: 146 (62.9%), Neither: 83 (35.8%), SPF + DMARC: 3 (1.3%)
- **Cluster 5 (n=159):** SPF + DMARC: 154 (96.9%), DMARC only: 5 (3.1%)
- **Cluster 3 (n=106):** SPF + DMARC: 103 (97.2%), SPF only: 3 (2.8%)
- **Cluster 2 (n=210):** SPF + DMARC: 198 (94.3%), DMARC only: 12 (5.7%)
- **Cluster 4 (n=98):** SPF + DMARC: 98 (100.0%)
- **Cluster 7 (n=75):** SPF only: 72 (96.0%), SPF + DMARC: 3 (4.0%)

### Ward_standard_k8
- **Cluster 0 (n=266):** SPF + DMARC: 199 (74.8%), SPF only: 67 (25.2%)
- **Cluster 6 (n=232):** SPF only: 148 (63.8%), Neither: 83 (35.8%), SPF + DMARC: 1 (0.4%)
- **Cluster 1 (n=353):** SPF + DMARC: 336 (95.2%), DMARC only: 17 (4.8%)
- **Cluster 3 (n=92):** SPF + DMARC: 92 (100.0%)
- **Cluster 2 (n=12):** SPF + DMARC: 12 (100.0%)
- **Cluster 5 (n=16):** SPF + DMARC: 16 (100.0%)
- **Cluster 4 (n=12):** SPF + DMARC: 11 (91.7%), SPF only: 1 (8.3%)
- **Cluster 7 (n=9):** SPF only: 7 (77.8%), SPF + DMARC: 2 (22.2%)

### Ward_capped_k7
- **Cluster 0 (n=45):** SPF + DMARC: 42 (93.3%), SPF only: 3 (6.7%)
- **Cluster 1 (n=157):** SPF + DMARC: 157 (100.0%)
- **Cluster 2 (n=230):** SPF only: 146 (63.5%), Neither: 83 (36.1%), SPF + DMARC: 1 (0.4%)
- **Cluster 3 (n=366):** SPF + DMARC: 349 (95.4%), DMARC only: 17 (4.6%)
- **Cluster 4 (n=102):** SPF + DMARC: 101 (99.0%), SPF only: 1 (1.0%)
- **Cluster 5 (n=17):** SPF + DMARC: 17 (100.0%)
- **Cluster 6 (n=75):** SPF only: 73 (97.3%), SPF + DMARC: 2 (2.7%)

### DBSCAN_standard_min10_eps1.8376
- **Noise (-1) (n=262):** SPF + DMARC: 238 (90.8%), SPF only: 24 (9.2%)
- **Cluster 0 (n=228):** SPF only: 145 (63.6%), Neither: 83 (36.4%)
- **Cluster 1 (n=400):** SPF + DMARC: 383 (95.8%), DMARC only: 17 (4.2%)
- **Cluster 2 (n=48):** SPF + DMARC: 48 (100.0%)
- **Cluster 3 (n=54):** SPF only: 54 (100.0%)

### DBSCAN_capped_min10_eps1.8322
- **Noise (-1) (n=258):** SPF + DMARC: 235 (91.1%), SPF only: 23 (8.9%)
- **Cluster 0 (n=228):** SPF only: 145 (63.6%), Neither: 83 (36.4%)
- **Cluster 1 (n=402):** SPF + DMARC: 385 (95.8%), DMARC only: 17 (4.2%)
- **Cluster 2 (n=49):** SPF + DMARC: 49 (100.0%)
- **Cluster 3 (n=55):** SPF only: 55 (100.0%)

## Configuration profile files
- `cluster_posture_profiles.csv`: SPF/DMARC presence patterns per cluster.
- `cluster_configuration_profiles.csv`: SPF qualifier and DMARC policy distributions; denominators are domains where the corresponding record is present.
- `cluster_cohort_profiles.csv`: source population and industry metadata. This is descriptive only; the 800 StackScan records were stratified at 40 per industry, so industry percentages are not population prevalence estimates. The 200 Tranco entries are not verified organisations.

## Cross-model partition agreement
- `candidate_pairwise_ari.csv` compares domain assignments between candidates on shared domains. DBSCAN noise is treated as a label for the all-label ARI; a supplementary ARI is provided for domains non-noise in both DBSCAN/paired models where calculable.
- Cross-model ARI shows agreement, not correctness or a model ranking.

## External validation and limitations
- No independently verified security-risk labels or ground-truth class labels were supplied. Therefore, supervised external metrics such as adjusted mutual information against a trusted risk label, purity, or classification accuracy cannot be calculated honestly.
- Source population and industry are descriptive metadata, not ground truth for security posture; they must not be used as a proxy for security quality.
- DNS observations are time-specific. SPF and DMARC are only part of email security; this analysis does not establish whether a domain is safe, malicious, or fully compliant.
- Do not label DBSCAN noise as malicious or insecure. Noise means only that the selected density criterion was not met.
- Do not call a cluster secure solely because it has SPF/DMARC, or insecure solely because a policy is `p=none` or SPF uses `~all`; interpret the configuration details in context.

## Decision guidance
Use cluster-size balance, interpretable SPF/DMARC patterns, noise rate, repeated-subsample stability, and metric scope together. Do not select a final model from one score. DBSCAN may be useful as an anomaly/rare-pattern discovery component even if K-Means is retained for assigning every domain.
