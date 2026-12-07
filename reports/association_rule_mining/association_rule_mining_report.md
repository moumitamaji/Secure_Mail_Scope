# SecureMailScope — Association Rule Mining Results

## Run configuration
- Eligible audited domains: **992**
- Transactions created: **992**
- Source rows excluded for critical DNS uncertainty: **8**
- Unique transaction items: **53**
- Minimum support: **5.00%** (at least **50** domains)
- Minimum confidence: **75.00%**
- Maximum frequent-itemset length: **3**
- Dataset: audited expanded DNS dataset; only `dns_critical_status=observed` rows are used.
- Company names, industry, country, source cohort, domain names and cluster labels are excluded from the transactions.

## Algorithms and consistency check
- Apriori frequent itemsets: **4571**
- FP-Growth frequent itemsets: **4571**
- Apriori association rules meeting confidence threshold: **7527**
- FP-Growth association rules meeting confidence threshold: **7527**
- Apriori frequent-itemset runtime: **1.725 seconds**
- FP-Growth frequent-itemset runtime: **0.433 seconds**
- Frequent itemset counts and support match exactly between implementations: **Yes**

## How to interpret the metrics
- **Support:** fraction of all eligible domain transactions containing both sides of a rule.
- **Confidence:** fraction of transactions containing the antecedent that also contain the consequent.
- **Lift:** confidence divided by the consequent's support; values greater than 1 indicate positive association in this dataset.
- **Conviction:** compares the observed rule with the expectation under independence; higher values indicate a stronger directional implication, with infinity when confidence is 1.
- Association rules describe co-occurrence, not causation, policy correctness, deliverability, or maliciousness.

## Transaction design
- SPF and DMARC are represented by categorical items (presence, qualifier, policy, reporting, alignment and selected mechanism patterns).
- SPF mechanism counts are grouped as presence/absence or small count bands rather than treated as raw continuous values.
- Optional MTA-STS, TLS-RPT and BIMI items are included only when a record was positively observed; optional DNS failures are not converted into absence.
- MX presence/absence is included only when the MX query outcome is known.
- DNS-critical error rows are excluded rather than interpreted as missing configuration.

## Highest-ranked Apriori rules
- **SPF:include_count=0 + SPF:mechanism_A=present -> SPF:mechanism_MX=present** — support 0.071 (70 domains), confidence 0.946, lift 3.846, conviction 13.950.
- **DMARC=absent + SPF:mechanism_A=present -> SPF:mechanism_MX=present** — support 0.059 (59 domains), confidence 0.922, lift 3.748, conviction 9.652.
- **SPF:include_count=0 + SPF:qualifier=softfail -> SPF:mechanism_A=present** — support 0.050 (50 domains), confidence 0.833, lift 3.741, conviction 4.663.
- **DMARC=absent + SPF:mechanism_MX=present -> SPF:mechanism_A=present** — support 0.059 (59 domains), confidence 0.819, lift 3.678, conviction 4.305.
- **DMARC:RUA=no + SPF:mechanism_MX=present -> SPF:mechanism_A=present** — support 0.051 (51 domains), confidence 0.810, lift 3.634, conviction 4.080.
- **SPF:mechanism_MX=present + SPF:qualifier=softfail -> SPF:mechanism_A=present** — support 0.110 (109 domains), confidence 0.807, lift 3.624, conviction 4.036.
- **DMARC:RUA=no + SPF:mechanism_A=present -> SPF:mechanism_MX=present** — support 0.051 (51 domains), confidence 0.850, lift 3.456, conviction 5.027.
- **DMARC:policy=none + SPF:mechanism_MX=present -> SPF:mechanism_A=present** — support 0.059 (59 domains), confidence 0.756, lift 3.395, conviction 3.191.
- **SPF:include_count=0 + SPF:qualifier=softfail -> SPF:mechanism_MX=present** — support 0.050 (50 domains), confidence 0.833, lift 3.388, conviction 4.524.
- **SPF:include_count=0 + SPF:mechanism_MX=present -> SPF:mechanism_A=present** — support 0.071 (70 domains), confidence 0.753, lift 3.379, conviction 3.143.
- **SPF:mechanism_IP4=present + SPF:mechanism_MX=present -> SPF:mechanism_A=present** — support 0.124 (123 domains), confidence 0.750, lift 3.367, conviction 3.109.
- **SPF:mechanism_A=present + SPF:qualifier=softfail -> SPF:mechanism_MX=present** — support 0.110 (109 domains), confidence 0.820, lift 3.332, conviction 4.179.
- **SPF:mechanism_A=present + SPF:mechanism_IP4=present -> SPF:mechanism_MX=present** — support 0.124 (123 domains), confidence 0.778, lift 3.165, conviction 3.404.
- **DMARC:policy=none + SPF:mechanism_A=present -> SPF:mechanism_MX=present** — support 0.059 (59 domains), confidence 0.776, lift 3.156, conviction 3.371.
- **DMARC:RUF=no + SPF:mechanism_A=present -> SPF:mechanism_MX=present** — support 0.065 (64 domains), confidence 0.771, lift 3.135, conviction 3.294.
- **SPF:include_count=1-2 + SPF:mechanism_A=present -> SPF:mechanism_MX=present** — support 0.077 (76 domains), confidence 0.768, lift 3.121, conviction 3.246.
- **SPF:include_count=0 + SPF:mechanism_IP4=present -> SPF:mechanism_MX=present** — support 0.073 (72 domains), confidence 0.766, lift 3.114, conviction 3.222.
- **SPF:mechanism_A=present + SPF:redirect=no -> SPF:mechanism_MX=present** — support 0.169 (168 domains), confidence 0.764, lift 3.105, conviction 3.190.
- **SPF:mechanism_A=present -> SPF:mechanism_MX=present + SPF:redirect=no** — support 0.169 (168 domains), confidence 0.760, lift 3.103, conviction 3.148.
- **SPF:mechanism_A=present + SPF:mechanism_EXISTS=absent -> SPF:mechanism_MX=present** — support 0.166 (165 domains), confidence 0.760, lift 3.091, conviction 3.147.
- **SPF:mechanism_A=present -> SPF:mechanism_MX=present** — support 0.169 (168 domains), confidence 0.760, lift 3.091, conviction 3.144.
- **SPF:mechanism_A=present -> SPF:mechanism_MX=present + SPF=present** — support 0.169 (168 domains), confidence 0.760, lift 3.091, conviction 3.144.
- **SPF:mechanism_A=present + SPF=present -> SPF:mechanism_MX=present** — support 0.169 (168 domains), confidence 0.760, lift 3.091, conviction 3.144.
- **SPF:mechanism_A=present + SPF:mechanism_IP6=absent -> SPF:mechanism_MX=present** — support 0.165 (164 domains), confidence 0.759, lift 3.087, conviction 3.132.
- **SPF:mechanism_A=present + SPF:mechanism_PTR=absent -> SPF:mechanism_MX=present** — support 0.164 (163 domains), confidence 0.758, lift 3.082, conviction 3.118.

## Limitations
- Results depend on the chosen support, confidence and maximum itemset length thresholds.
- The 800 StackScan entries are balanced at 40 per industry; rules must not be interpreted as industry prevalence.
- The 200 Tranco entries are general web domains, not verified organisations.
- The rules apply to the collected DNS snapshot and may change as records change.
- A rule such as SPF presence co-occurring with a DMARC policy is not evidence that either domain is fully secure or compliant.

## Generated files
- `transactions.csv`: one row per domain with a semicolon-separated list of categorical items.
- `transaction_item_support.csv`: support for each individual item.
- `frequent_itemsets_apriori.csv` and `frequent_itemsets_fpgrowth.csv`: frequent itemsets and support counts.
- `association_rules_apriori.csv` and `association_rules_fpgrowth.csv`: all rules meeting the confidence threshold, with support, confidence, lift and conviction.
- `association_rules_apriori_top100.csv` and `association_rules_fpgrowth_top100.csv`: top 100 rules ranked by lift, confidence and support.
- `algorithm_comparison.csv`: summary of agreement between Apriori and FP-Growth.
