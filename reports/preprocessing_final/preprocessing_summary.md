# SecureMailScope — Final 1,000-Domain Feature Preparation

## Validation
- Audited CSV rows: **1,000**
- Domains eligible for primary SPF/DMARC clustering: **992**
- Domains excluded due to SPF-root or DMARC DNS errors: **8**
- CSV/raw DNS/manifest domain sets reconciled: **Yes**
- SPF record-count checks passed: **993**
- DMARC record-count checks passed: **994**
- Domains with optional/MX DNS errors (retained; optional signals not modelled): **4**

## Source cohorts (descriptive metadata; not model inputs)
- StackScan large organisations (August 2026 snapshot): **800**
- Tranco general web-domain cohort: **200**

## Corrected SPF qualifier accounting
The qualifier class is re-derived from the raw root-TXT answers. This resolves the previous chart's 25 observed SPF domains whose old parser value was `missing` and explicitly represents multiple SPF records.

- ~all: **424**
- -all: **420**
- redirect_no_all: **20**
- ?all: **14**
- multiple_spf_records: **10**
- malformed_or_unparsed: **3**
- no_all_or_redirect: **2**
- Total observed SPF domains classified: **893**

## Model feature design
- Domain name and organisation metadata are excluded from X and retained in a separate metadata file.
- Source population, industry, country, company size, rank, and scan timestamp are not clustering inputs.
- The primary model uses SPF/DMARC configuration features only.
- SPF count variables are transformed with `log1p` and standardized.
- DMARC percentage is median-imputed and standardized; source sentinel `-1` is treated as missing/not applicable.
- Categorical SPF/DMARC policy fields are one-hot encoded.
- Binary DMARC reporting/percentage flags remain 0/1.
- SPF presence and DMARC presence are represented by their policy/status categories to avoid duplicate weighting.
- `spf_dns_lookup_terms_direct` is excluded because it is an aggregate overlapping SPF mechanism counts.
- MX, MTA-STS, TLS-RPT, and BIMI are retained for descriptive/advanced analysis but not used in the primary SPF/DMARC clustering matrix.
- Optional DNS failures do not exclude a domain from this core SPF/DMARC model; critical SPF-root or DMARC failures do.

## Encoded model features
- `spf_counts__spf_include_count`
- `spf_counts__spf_a_count`
- `spf_counts__spf_mx_count`
- `spf_counts__spf_ip4_count`
- `spf_counts__spf_ip6_count`
- `spf_counts__spf_exists_count`
- `spf_counts__spf_ptr_count`
- `dmarc_rates__dmarc_pct`
- `binary__dmarc_pct_explicit`
- `binary__dmarc_rua_present`
- `binary__dmarc_ruf_present`
- `categorical__spf_qualifier_class_-all`
- `categorical__spf_qualifier_class_?all`
- `categorical__spf_qualifier_class_malformed_or_unparsed`
- `categorical__spf_qualifier_class_multiple_spf_records`
- `categorical__spf_qualifier_class_no_all_or_redirect`
- `categorical__spf_qualifier_class_not_applicable`
- `categorical__spf_qualifier_class_redirect_no_all`
- `categorical__spf_qualifier_class_~all`
- `categorical__dmarc_policy_effective_none`
- `categorical__dmarc_policy_effective_not_applicable`
- `categorical__dmarc_policy_effective_quarantine`
- `categorical__dmarc_policy_effective_reject`
- `categorical__dmarc_policy_effective_unknown`
- `categorical__dmarc_subdomain_policy_effective_inherit_parent_policy`
- `categorical__dmarc_subdomain_policy_effective_none`
- `categorical__dmarc_subdomain_policy_effective_quarantine`
- `categorical__dmarc_subdomain_policy_effective_reject`
- `categorical__dmarc_adkim_effective_relaxed`
- `categorical__dmarc_adkim_effective_strict`
- `categorical__dmarc_aspf_effective_relaxed`
- `categorical__dmarc_aspf_effective_strict`
- `categorical__dmarc_fo_effective_0:1:d:s`
- `categorical__dmarc_fo_effective_0:d:s`
- `categorical__dmarc_fo_effective_0_default`
- `categorical__dmarc_fo_effective_1`
- `categorical__dmarc_fo_effective_1:d:s`
- `categorical__dmarc_fo_effective_d`
- `categorical__dmarc_fo_effective_s`

## Candidate source features retained before encoding
- `spf_include_count`
- `spf_a_count`
- `spf_mx_count`
- `spf_ip4_count`
- `spf_ip6_count`
- `spf_exists_count`
- `spf_ptr_count`
- `dmarc_pct`
- `dmarc_pct_explicit`
- `dmarc_rua_present`
- `dmarc_ruf_present`
- `spf_qualifier_class`
- `dmarc_policy_effective`
- `dmarc_subdomain_policy_effective`
- `dmarc_adkim_effective`
- `dmarc_aspf_effective`
- `dmarc_fo_effective`

## Interpretation cautions
- Clusters have not been trained by this script.
- The 800 StackScan organisation records are balanced at 40 records per industry; sector percentages are sample comparisons, not population prevalence estimates.
- The 200 Tranco domains are a general-domain cohort, not verified organisations; do not assign them industry labels.
- DNS observations are time-specific snapshots; use scan timestamps in reporting.
- Record presence and parsed policy do not constitute full SPF/DMARC compliance validation.
- The corrected SPF classification distinguishes explicit all qualifiers, redirect without all, no all/redirect, multiple SPF records, and unparsed/malformed syntax.

## Files generated
- `domain_feature_matrix.csv`
- `domain_modeling_metadata.csv`
- `excluded_dns_critical_error_domains.csv`
- `spf_qualifier_audit.csv`
- `spf_qualifier_corrected_counts.csv`
- `spf_qualifier_distribution_corrected.png`
- `feature_selection_audit.csv`
- `feature_preprocessor.joblib`
- `preprocessing_summary.md`
