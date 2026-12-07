# SecureMailScope — Final Expanded EDA

- Input: `data/processed/domain_security_scan_expanded_audited.csv`
- Raw-DNS SPF audit: `reports/preprocessing_final/spf_qualifier_audit.csv`
- Total rows: **1,000**
- Unique domains: **1,000**
- Duplicate-domain rows (all rows participating in duplication): **0**
- Domains with at least one DNS query error: **12**
- Domains with critical SPF/DMARC DNS errors: **8**

## Source cohorts
- StackScan large organisations (August 2026 snapshot): **800** (80.0%)
- Tranco general web-domain cohort: **200** (20.0%)

## Live posture (critical DNS failures remain unknown)
- SPF + DMARC: **669**
- SPF only: **223**
- DMARC only: **17**
- Neither: **83**
- Unknown (critical DNS error): **8**

## Organisation / industry cohort
- StackScan organisation records with industry metadata: **800**
- Distinct industries: **20**
- Per-industry sample size range: **40–40**
- Industry comparisons exclude Tranco records because the Tranco cohort has no firmographic labels.
- The StackScan industry sample is deliberately balanced; it should not be interpreted as population-proportional sector prevalence.

## Record-specific distributions and denominators
- Domains with an observed DMARC record after a successful `_dmarc` TXT lookup: **688 of 1,000**.
- Domains with an observed SPF record after a successful root TXT lookup: **893 of 1,000**.
- Within the **992-domain primary analysis population**, observed DMARC records: **686**; observed SPF records: **892**.
- SPF qualifier classes are derived from the raw DNS audit (`spf_qualifier_audit.csv`), not the legacy parser field.
- The corrected SPF qualifier table has **893** records; the old parser table is retained separately and totals **868**.
- A domain can contribute to an SPF-only or DMARC-only record summary even if the other critical lookup failed and the domain is excluded from the joint 992-domain modelling population.

## Interpretation cautions
- A successful DNS query with no record is different from `SERVFAIL` or another DNS error.
- Domains with critical DNS errors are labelled `Unknown (critical DNS error)` for combined SPF/DMARC posture.
- Tranco records are general web domains, not verified organisations; do not assign them an industry.
- This EDA is descriptive. It does not create ML clusters or demonstrate exposure causality.
- Historical August 2026 source snapshots are kept separate from the live DNS scan in this analysis.

## Generated outputs
- `cohort_distribution.png` and `cohort_distribution.csv`
- `live_posture_overall.png` and `live_posture_counts.csv`
- `cohort_posture_100pct.png`, `cohort_posture_counts.csv`, `cohort_posture_percent.csv`
- `industry_distribution.png` and `industry_distribution.csv`
- `industry_security_posture_100pct.png`, `industry_posture_counts.csv`, `industry_posture_percent.csv`
- `top_countries.png` and `top_countries.csv`
- `dmarc_policy_distribution.png` and `dmarc_policy_counts.csv`
- `spf_qualifier_distribution.png` and `spf_qualifier_counts.csv` (raw-DNS corrected classes)
- `spf_qualifier_corrected_counts.csv` (same corrected counts; explicit filename for downstream use)
- `spf_qualifier_counts_legacy_old_parser.csv` and `spf_qualifier_distribution_legacy_old_parser.png` (historical incomplete parser output only)
- `dns_outcome_distribution.png` and `dns_outcome_counts.csv`
- `missingness_top20.png` and `feature_missingness.csv`
- `dns_error_review.csv` and `cohort_summary.csv`
