# SecureMailScope

**Email Security Posture Grouping Across Domains**

SecureMailScope is an unsupervised-learning research project that groups domains by their observed Sender Policy Framework (SPF) and Domain-based Message Authentication, Reporting and Conformance (DMARC) DNS configurations. It profiles the security-posture composition of the discovered groups, evaluates clustering quality and stability, compares groups against a project-defined compliance-score baseline, and presents sector-level posture summaries.

The project is an analytical study of a fixed DNS-observation snapshot. It is not a live domain-monitoring service, a complete email-security audit, a malicious-domain detector, or a formal compliance-certification tool.

## 1. Project objectives

The project follows the assessed objectives in the INT396 project description:

1. **Group domains by security posture:** extract SPF/DMARC configuration features and apply unsupervised clustering to identify recurring configuration patterns.
2. **Interpret group exposure:** describe the SPF/DMARC posture and configuration profile of each discovered group.
3. **Evaluate clustering:** report internal cluster-validity measures and assess the consistency of results across repeated samples.
4. **Compare exposure using a baseline:** calculate a project-defined compliance score, assign score quantiles, and examine how those quantiles are distributed across clustering groups.
5. **Compare sectors:** summarise observed security-posture groups across the organisation industries represented in the dataset.

The optional advanced extension is to discuss how posture groups differ by organisation type. The sector dashboard includes industry-level summaries and, where the saved output is available, the industries represented within each clustering group.

## 2. Dataset and observation scope

The supplied expanded snapshot contains **1,000 unique domains**:

| Source cohort | Domains | Description |
|---|---:|---|
| StackScan | 800 | Large-organisation sample, balanced across 20 industry categories (40 domains per industry in the supplied sample) |
| Tranco | 200 | General web-domain cohort sampled from the Tranco list; these entries are not verified organisations and do not have StackScan industry labels |
| **Total** | **1,000** | Audited domain population |

The DNS observations were collected on **30 October 2026**, from **17:20:17 UTC to 18:22:20 UTC**. DNS records can change; results describe this observation window and should not be treated as permanent properties of the domains.

### Analysis population and denominators

The primary modelling population contains **992 eligible domains**. Eight domains with a DNS error in at least one critical SPF/DMARC lookup are excluded from the primary clustering and compliance analyses, but remain part of the audited population and posture reporting.

| Measure | Domains | Denominator |
|---|---:|---:|
| Audited domains | 1,000 | All collected domains |
| Clustering/compliance eligible | 992 | Critical SPF and DMARC lookups completed without DNS errors |
| SPF present | 892 | 992 eligible domains |
| DMARC present | 686 | 992 eligible domains |
| DBSCAN noise observations in the selected standard result | 262 | 992 eligible domains |

Record-specific SPF/DMARC totals over all 1,000 audited rows can differ from the eligible-population totals because a domain may have a successful lookup for one record type and a DNS error for the other. Do not mix record-specific counts with the 992-domain modelling denominator.

## 3. Data sources

- **StackScan Email Authentication dataset:** the source organisation/domain sample and its associated metadata. The dataset is distributed under CC BY 4.0; retain attribution when redistributing or presenting derived material.
- **Google Public DNS-over-HTTPS JSON API:** read-only DNS queries used to collect the project snapshot.
- **Tranco:** the research-oriented domain-ranking source used for the general web-domain cohort.

The raw DNS response files are retained for traceability. A DNS query error is treated as an unknown observation, not as proof that a record is absent.

## 4. Project workflow

```text
Public domain sources
        |
        v
Read-only DNS observations (SPF / DMARC and supporting records)
        |
        v
Feature extraction, audit and preprocessing
        |
        v
K-Means / Hierarchical / DBSCAN clustering
        |
        v
Cluster posture and configuration profiles
        |
        v
Cluster validity and repeated-sample stability
        |
        v
Compliance-score quantiles and exposure separation
        |
        v
Sector-level comparison and dashboard
```

The modelling feature matrix contains **40 columns in total**: one `domain` identifier and **39 model features**. The `domain` column is an identifier, not a clustering input. Source cohort, industry, country and other organisation metadata are kept separately for interpretation rather than used as model features.

## 5. Implemented methods

### 5.1 Feature extraction and preprocessing

The preprocessing workflow derives structured features from the audited DNS observations, handles categorical and numeric inputs, and prepares the model feature matrix. The final feature matrix and separate descriptive metadata are saved under `reports/preprocessing_final/`.

### 5.2 Clustering

Three clustering approaches are included in the assessed workflow:

- **K-Means:** model-selection experiments across multiple values of *k* and two feature variants. The standard-preprocessed `k=8` candidate is retained for comparison and group profiling.
- **Agglomerative hierarchical clustering:** single, complete, average and Ward linkage variants are evaluated. The standard-preprocessed Ward `k=8` candidate is used in the main comparison.
- **DBSCAN:** a parameter grid and shortlisted configurations are evaluated. The selected standard candidate uses `min_samples=10`, `eps_quantile=0.65` and `eps=1.8376`. In the supplied snapshot it identifies four non-noise clusters and 262 noise observations.

Cluster numbers are arbitrary identifiers. A cluster with the same numeric label in two different algorithms is not necessarily the same group.

### 5.3 Cluster exposure profiles

Saved group profiles describe the proportion and count of domains with each observed posture, including SPF + DMARC, SPF only, DMARC only, neither, and unknown critical DNS outcomes where applicable. Additional configuration profiles summarise SPF qualifier and DMARC policy categories within the groups.

### 5.4 Cluster validity and stability

Candidate comparisons include silhouette score, Davies–Bouldin index, cluster sizes, assigned/noise counts and repeated-sample stability. Stability experiments use **30 repeated 80% subsamples** and compare assignments using the Adjusted Rand Index (ARI).

For the supplied standard candidates, the mean pairwise ARI values are approximately:

| Candidate | Mean pairwise ARI |
|---|---:|
| K-Means standard, k=8 | 0.9510 |
| Hierarchical Ward standard, k=8 | 0.8651 |
| DBSCAN standard | 0.9543 |

These values describe repeatability under the chosen resampling setup; they do not measure security effectiveness or prove that a clustering is objectively correct.

**Metric-scope note:** DBSCAN silhouette and Davies–Bouldin values are calculated on assigned (non-noise) observations and may use a sample. They are not automatically a like-for-like comparison with metrics calculated over all K-Means or Ward assignments. Interpret candidate metrics together with their recorded metric scope, cluster sizes, noise share, stability and interpretability rather than selecting a model from one score alone.

### 5.5 Compliance-score baseline and exposure separation

The project defines a **0–100 compliance-score baseline** from selected SPF/DMARC configuration characteristics. The rubric is a project-specific comparison measure, not an official standard, certification or independent security label.

The supplied score quantile thresholds are:

- Q25: 40
- Median: 68
- Q75: 88

The analysis compares the distribution of these score quantiles across K-Means, Ward and DBSCAN groups and reports descriptive separation statistics, including eta-squared and Cramér's V. The baseline uses SPF/DMARC characteristics that overlap with the clustering feature space. Therefore, the exposure-separation analysis is **post-hoc descriptive analysis**, not independent ground-truth validation.

### 5.6 Sector comparison

The sector analysis summarises observed SPF/DMARC posture by the 20 StackScan industry categories and compares compliance-score summaries by industry. The supplied StackScan sample is balanced at 40 domains per industry before exclusions. Eligible-domain counts in compliance tables can be lower where critical DNS errors caused exclusions. Industry percentages describe this sample; they are not estimates of real-world industry prevalence. Tranco domains have no verified industry labels in this project.

## 6. Dashboard

The root-level `app.py` provides a read-only Streamlit dashboard with five sections that map to the assessed project objectives:

1. **Overview** — project purpose, dataset summary and headline counts.
2. **Dataset & Security Posture** — observed SPF/DMARC posture, source cohorts, SPF qualifier distribution and DMARC policy distribution.
3. **Clustering & Group Profiles** — candidate comparisons and security-posture/configuration profiles for the main clustering candidates.
4. **Validation & Compliance** — cluster validity, repeated-sample stability, compliance-score quantiles and exposure-separation summaries.
5. **Sector Dashboard** — industry posture distribution, compliance-score summaries by industry and organisation-type profiles where available.

The dashboard reads saved CSV outputs from `data/` and `reports/`. It does **not** issue new DNS queries, retrain clustering models, regenerate analytical outputs, or modify project data.

### Run the dashboard (Windows / PowerShell)

Open PowerShell in the `SecureMailScope` project root:

```powershell
(Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned); (& .\.venv\Scripts\Activate.ps1)
python -m streamlit run app.py --server.port 8502
```

Then open `http://localhost:8502` in a browser.

If port 8502 is already in use, stop the existing Streamlit process with `Ctrl + C` in its terminal, or temporarily use another port:

```powershell
python -m streamlit run app.py --server.port 8503
```

Use the Streamlit menu to select System, Light or Dark appearance. Plotly charts use the Streamlit theme so chart styling follows the selected app theme.

## 7. Environment setup

The project uses Python and the dependencies listed in `requirements.txt`. From the project root, create and activate the environment (skip the creation step if `.venv` already exists):

```powershell
py -m venv .venv
(Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned); (& .\.venv\Scripts\Activate.ps1)
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Use `python -m pip` and `python -m streamlit` to run tools through the active environment. If the project folder is moved, recreate the virtual environment because it may contain absolute paths from its original location.

## 8. Important interpretation limits

- **No ground-truth malicious/safe labels:** the project does not have independently verified malicious/safe labels. Accuracy, precision, recall and malicious-domain detection rates are not appropriate evaluation claims.
- **DBSCAN noise is not malicious:** label `-1` means an observation did not meet the selected density criterion; it is not a malicious-domain label.
- **No formal certification:** the 0–100 compliance baseline is a project-defined rubric and must not be described as an official compliance score or certification.
- **No complete email-security audit:** SPF and DMARC are only parts of email security. The project does not verify end-to-end mail delivery, operational sender inventories, every DKIM selector, DNS propagation, or all other email-security controls.
- **SPF parser scope:** extracted SPF features support this study but do not constitute a complete RFC-compliant SPF validator or recursively expand every mechanism.
- **DNS errors mean unknown:** failed lookups must not be converted into “record absent”. Eight domains with critical lookup errors are excluded from the primary modelling population.
- **Snapshot date matters:** the results reflect the 30 October 2026 observation window. DNS records can subsequently change.
- **Sampling limitation:** StackScan industry groups are balanced in the supplied sample; Tranco is a general web-domain cohort without verified industry labels. Sector charts should be interpreted as sample descriptions.
- **Baseline overlap:** the compliance score and clustering both use SPF/DMARC-related information. Their association is descriptive and not independent confirmation of security posture.

## 9. Project directory structure

The following is the relevant structure of the cleaned project folder. Additional report files and intermediate outputs are retained within the listed directories.

```text
SecureMailScope/
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
├── .venv/                         # Local Python environment (not required in submission ZIP)
├── data/
│   ├── raw/
│   │   ├── Email-Authentication.csv
│   │   ├── dns_responses_expanded.jsonl
│   │   ├── domain_sample_manifest_expanded.csv
│   │   └── tranco-top-1m.csv.zip
│   └── processed/
│       ├── domain_security_scan_expanded.csv
│       └── domain_security_scan_expanded_audited.csv
├── scripts/
│   ├── collect_expanded_dataset.py
│   ├── prepare_features_expanded.py
│   ├── eda_expanded.py
│   ├── kmeans_analysis.py
│   ├── hierarchical_analysis.py
│   ├── dbscan_analysis.py
│   ├── stability_analysis.py
│   ├── final_validation.py
│   └── compliance_baseline.py
└── reports/
    ├── preprocessing_final/
    ├── eda_final/
    ├── clustering_kmeans/
    ├── clustering_hierarchical/
    ├── clustering_dbscan/
    ├── stability_analysis/
    ├── final_validation/
    └── compliance_baseline/
```

Other scripts and supplementary reports are also retained in `scripts/` and `reports/`. Experimental anomaly detection, association-rule mining and dimensionality-reduction outputs are supplementary to the five-section dashboard and are not presented as core assessed deliverables in this README.

## 10. Key report and output files

| Purpose | Main output location |
|---|---|
| Final model feature matrix and metadata | `reports/preprocessing_final/` |
| Overall posture and EDA summaries | `reports/eda_final/` |
| K-Means metrics, assignments and profiles | `reports/clustering_kmeans/` |
| Hierarchical metrics, assignments, linkage profiles and dendrograms | `reports/clustering_hierarchical/` |
| DBSCAN parameter grid, shortlist, assignments and profiles | `reports/clustering_dbscan/` |
| Candidate comparison and final group profiles | `reports/final_validation/` |
| Repeated-sample stability | `reports/stability_analysis/` |
| Compliance scores, quantiles and exposure separation | `reports/compliance_baseline/` |
| Sector posture distribution | `reports/eda_final/industry_posture_counts.csv` and `industry_posture_percent.csv` |
| Sector compliance comparison | `reports/compliance_baseline/score_by_industry.csv` |

## 11. Data-source references

1. StackScan, *Email Authentication* dataset, Hugging Face: https://huggingface.co/datasets/stackscan/email-authentication (CC BY 4.0; attribute StackScan when using the dataset).
2. Google, *Public DNS JSON API*: https://developers.google.com/speed/public-dns/docs/doh/json
3. Tranco, *A Research-Oriented Top Sites Ranking*: https://tranco-list.eu/

---

**SecureMailScope — Email Security Posture Grouping Across Domains**  
Read-only research dashboard based on the supplied DNS-observation snapshot and saved model outputs.
