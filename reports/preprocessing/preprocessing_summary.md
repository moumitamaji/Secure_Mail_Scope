# SecureMailScope preprocessing summary

- Input file: `D:\Users\moumi\Downloads\SecureMailScope_starter\SecureMailScope\data\processed\domain_security_scan_audited.csv`
- Original rows: 25
- DNS-error rows excluded from model preparation: 1
- DNS-complete rows prepared: 24
- DMARC `pct=-1` sentinels converted to missing: 8
- Candidate features present in input: 27
- Candidate features retained before encoding: 17
- Constant/all-missing features dropped: 10
- Encoded features produced: 22

## Retained source features
- `spf_include_count`
- `spf_a_count`
- `spf_mx_count`
- `spf_ip4_count`
- `spf_dns_lookup_terms_direct`
- `spf_present`
- `dmarc_present`
- `dmarc_pct_explicit`
- `dmarc_rua_present`
- `dmarc_ruf_present`
- `mx_present`
- `spf_all_qualifier`
- `dmarc_policy`
- `dmarc_subdomain_policy`
- `dmarc_adkim`
- `dmarc_aspf`
- `dmarc_fo`

## Dropped constant/all-missing features
- `spf_ip6_count`
- `spf_exists_count`
- `spf_ptr_count`
- `dmarc_pct`
- `spf_multiple_records`
- `spf_redirect_present`
- `dmarc_multiple_records`
- `mta_sts_dns_present`
- `tls_rpt_dns_present`
- `bimi_default_dns_present`

## Input columns not found
- None

## Output files
- Feature matrix: `D:\Users\moumi\Downloads\SecureMailScope_starter\SecureMailScope\reports\preprocessing\domain_feature_matrix.csv`
- Metadata kept separate: `D:\Users\moumi\Downloads\SecureMailScope_starter\SecureMailScope\reports\preprocessing\domain_modeling_metadata.csv`
- Excluded DNS-error rows: `D:\Users\moumi\Downloads\SecureMailScope_starter\SecureMailScope\reports\preprocessing\excluded_dns_error_domains.csv`
- Feature selection audit: `D:\Users\moumi\Downloads\SecureMailScope_starter\SecureMailScope\reports\preprocessing\feature_selection_audit.csv`

## Important interpretation notes
- Domain names and organisation metadata are not model input features.
- DNS-error rows are excluded, not converted to confirmed absence.
- `dmarc_pct=-1` is treated as a missing-value sentinel.
- Numeric features are median-imputed and standardized.
- Categorical features are one-hot encoded; unseen future categories are ignored by the encoder.
- Constant features are detected from the current DNS-complete sample and dropped automatically.
- This is a pilot preprocessing output, not evidence of final clusters or model performance.
