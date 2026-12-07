"""Audit an existing SecureMailScope scan using its raw DNS response JSONL.

Run from the project root:
    python scripts/audit_dataset.py

Writes data/processed/domain_security_scan_audited.csv and
reports/data_quality_summary.md. DNS errors (e.g. SERVFAIL) are converted to
unknown values rather than being incorrectly interpreted as absent records.
"""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV_IN = ROOT / "data" / "processed" / "domain_security_scan.csv"
JSONL_IN = ROOT / "data" / "raw" / "dns_responses.jsonl"
CSV_OUT = ROOT / "data" / "processed" / "domain_security_scan_audited.csv"
REPORT_OUT = ROOT / "reports" / "data_quality_summary.md"
ERRORS = {"dns_error", "query_error"}
QUERY_MAP = {
    "root_txt": "dns_root_txt_outcome",
    "dmarc_txt": "dns_dmarc_txt_outcome",
    "mta_sts_txt": "dns_mta_sts_txt_outcome",
    "tls_rpt_txt": "dns_tls_rpt_txt_outcome",
    "bimi_default_txt": "dns_bimi_default_txt_outcome",
    "mx": "dns_mx_outcome",
}
SPF_COLS = ["spf_record_count", "spf_present", "spf_multiple_records", "spf_all_qualifier",
            "spf_include_count", "spf_redirect_present", "spf_a_count", "spf_mx_count",
            "spf_ip4_count", "spf_ip6_count", "spf_exists_count", "spf_ptr_count",
            "spf_dns_lookup_terms_direct"]
DMARC_COLS = ["dmarc_present", "dmarc_record_count", "dmarc_policy", "dmarc_subdomain_policy",
              "dmarc_pct", "dmarc_pct_explicit", "dmarc_rua_present", "dmarc_ruf_present",
              "dmarc_adkim", "dmarc_aspf", "dmarc_fo", "dmarc_multiple_records"]

def main():
    df = pd.read_csv(CSV_IN)
    raw_by_domain = {}
    with JSONL_IN.open(encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            raw_by_domain[str(item["domain"]).lower()] = item
    missing_raw = sorted(set(df["domain"].astype(str).str.lower()) - set(raw_by_domain))
    if missing_raw:
        raise ValueError(f"No raw JSONL response found for domains: {missing_raw}")

    for key, outcol in QUERY_MAP.items():
        df[outcol] = df["domain"].astype(str).str.lower().map(
            lambda d: raw_by_domain[d]["queries"][key]["outcome"]
        )

    for idx, row in df.iterrows():
        d = str(row["domain"]).lower()
        queries = raw_by_domain[d]["queries"]
        errors = sum(q.get("outcome") in ERRORS for q in queries.values())
        df.at[idx, "dns_query_error_count"] = errors
        # A DNS error is an unknown measurement, not proof that the record is absent.
        if queries["root_txt"].get("outcome") in ERRORS:
            df.loc[idx, SPF_COLS] = pd.NA
        if queries["dmarc_txt"].get("outcome") in ERRORS:
            df.loc[idx, DMARC_COLS] = pd.NA
        for qkey, col in [("mta_sts_txt", "mta_sts_dns_present"),
                          ("tls_rpt_txt", "tls_rpt_dns_present"),
                          ("bimi_default_txt", "bimi_default_dns_present"),
                          ("mx", "mx_present")]:
            if queries[qkey].get("outcome") in ERRORS:
                df.at[idx, col] = pd.NA

    df.to_csv(CSV_OUT, index=False)
    # Report summary
    n = len(df)
    errs = int((pd.to_numeric(df["dns_query_error_count"], errors="coerce").fillna(0) > 0).sum())
    known_spf = df["spf_present"].notna()
    known_dmarc = df["dmarc_present"].notna()
    lines = [
        "# SecureMailScope data-quality audit", "",
        f"- Rows: **{n}**", f"- Columns after adding DNS outcome fields: **{len(df.columns)}**",
        f"- Unique domains: **{df['domain'].nunique()}**",
        f"- Domains with at least one DNS query error: **{errs}**", "",
        "## Confirmed live DNS observations", "",
        f"- SPF present: **{int((df['spf_present']==1).sum())}**; absent: **{int((df['spf_present']==0).sum())}**; unknown: **{int((~known_spf).sum())}**",
        f"- DMARC present: **{int((df['dmarc_present']==1).sum())}**; absent: **{int((df['dmarc_present']==0).sum())}**; unknown: **{int((~known_dmarc).sum())}**",
        f"- DMARC policy among records detected: **{df.loc[df['dmarc_present']==1, 'dmarc_policy'].value_counts().to_dict()}**", "",
        "## Notes", "",
        "- `SERVFAIL` and request-level query failures are treated as unknown, not as missing DNS records.",
        "- `NXDOMAIN` and `NOERROR` with no matching answer remain completed negative observations for the queried name/type.",
        "- August 2026 source snapshots are kept as historical reference metadata; they are not overwritten by the October scan.",
        "- The sample is a pilot (25 domains), not a representative survey of all organisations.",
    ]
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(f"Audited CSV: {CSV_OUT}")
    print(f"Report: {REPORT_OUT}")
    print(f"Rows: {n}; columns: {len(df.columns)}; domains with errors: {errs}")
    print(f"SPF present/absent/unknown: {(df['spf_present']==1).sum()}/{(df['spf_present']==0).sum()}/{(~known_spf).sum()}")
    print(f"DMARC present/absent/unknown: {(df['dmarc_present']==1).sum()}/{(df['dmarc_present']==0).sum()}/{(~known_dmarc).sum()}")

if __name__ == "__main__":
    main()
