#!/usr/bin/env python3
"""Association rule mining for SecureMailScope (Apriori and FP-Growth).

Uses only audited, successfully observed SPF/DMARC DNS records. Each domain is
represented as a transaction of categorical configuration items. Source
industry/company metadata, domain names, and existing cluster labels are never
used as mining inputs.

The two algorithms are implemented in pure Python to avoid adding a new
third-party dependency to the project environment.
"""
from __future__ import annotations

import itertools
import math
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, FrozenSet, Iterable, List, Sequence, Set, Tuple

import pandas as pd


# ------------------------------- Configuration -------------------------------
MIN_SUPPORT = 0.05       # At least 5% of eligible domains (about 50 records)
MIN_CONFIDENCE = 0.75
MAX_ITEMSET_LENGTH = 3
MAX_RULES_IN_REPORT = 25
ELIGIBLE_STATUS = "observed"


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def require_columns(df: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(
            "Audited dataset is missing required columns: " + ", ".join(missing)
        )


def is_one(value) -> bool:
    try:
        return not pd.isna(value) and float(value) == 1.0
    except (TypeError, ValueError):
        return str(value).strip().lower() in {"1", "true", "yes"}


def is_zero(value) -> bool:
    try:
        return not pd.isna(value) and float(value) == 0.0
    except (TypeError, ValueError):
        return str(value).strip().lower() in {"0", "false", "no"}


def add_binary_item(items: Set[str], prefix: str, value) -> None:
    if is_one(value):
        items.add(f"{prefix}=yes")
    elif is_zero(value):
        items.add(f"{prefix}=no")


def numeric_value(value):
    try:
        if pd.isna(value):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def create_transaction(row: pd.Series) -> Set[str]:
    """Convert one audited domain row into interpretable categorical items."""
    items: Set[str] = set()

    # SPF presence: eligible rows have successful critical DNS observations.
    if is_one(row.get("spf_present")):
        items.add("SPF=present")

        qualifier = str(row.get("spf_all_qualifier", "")).strip().lower()
        qualifier_map = {
            "-all": "hardfail",
            "~all": "softfail",
            "?all": "neutral",
            "+all": "pass",
        }
        items.add(f"SPF:qualifier={qualifier_map.get(qualifier, 'unclassified')}")

        include_count = numeric_value(row.get("spf_include_count"))
        if include_count is not None:
            if include_count <= 0:
                bucket = "0"
            elif include_count <= 2:
                bucket = "1-2"
            else:
                bucket = "3+"
            items.add(f"SPF:include_count={bucket}")

        # SPF mechanism indicators. Keep only mechanisms supported by actual
        # numeric parser counts; counts are represented as present/absent.
        for col, label in [
            ("spf_a_count", "A"),
            ("spf_mx_count", "MX"),
            ("spf_ip4_count", "IP4"),
            ("spf_ip6_count", "IP6"),
            ("spf_exists_count", "EXISTS"),
            ("spf_ptr_count", "PTR"),
        ]:
            count = numeric_value(row.get(col))
            if count is not None:
                items.add(f"SPF:mechanism_{label}=" + ("present" if count > 0 else "absent"))

        add_binary_item(items, "SPF:multiple_records", row.get("spf_multiple_records"))
        add_binary_item(items, "SPF:redirect", row.get("spf_redirect_present"))
    elif is_zero(row.get("spf_present")):
        items.add("SPF=absent")

    # DMARC items are added only when a DMARC record is observed.
    if is_one(row.get("dmarc_present")):
        items.add("DMARC=present")

        policy = str(row.get("dmarc_policy", "")).strip().lower()
        if policy in {"none", "quarantine", "reject"}:
            items.add(f"DMARC:policy={policy}")
        else:
            items.add("DMARC:policy=unknown_or_unparsed")

        sub_policy = str(row.get("dmarc_subdomain_policy", "")).strip().lower()
        sub_map = {"not_set": "inherit", "none": "none", "quarantine": "quarantine", "reject": "reject"}
        items.add(f"DMARC:subdomain_policy={sub_map.get(sub_policy, 'unknown')}")

        pct = numeric_value(row.get("dmarc_pct"))
        if pct is None or pct < 0:
            pct_bucket = "unknown"
        elif pct >= 100:
            pct_bucket = "100"
        else:
            pct_bucket = "partial"
        items.add(f"DMARC:pct={pct_bucket}")

        add_binary_item(items, "DMARC:pct_explicit", row.get("dmarc_pct_explicit"))
        add_binary_item(items, "DMARC:RUA", row.get("dmarc_rua_present"))
        add_binary_item(items, "DMARC:RUF", row.get("dmarc_ruf_present"))

        for col, label in [("dmarc_adkim", "adkim"), ("dmarc_aspf", "aspf")]:
            value = str(row.get(col, "")).strip().lower()
            if value == "r":
                items.add(f"DMARC:{label}=relaxed")
            elif value == "s":
                items.add(f"DMARC:{label}=strict")
            else:
                items.add(f"DMARC:{label}=unknown")

    elif is_zero(row.get("dmarc_present")):
        items.add("DMARC=absent")

    # MX is included only when its DNS query outcome is known. Optional DNS
    # services are included as positive-only signals to avoid treating an
    # optional query failure as confirmed absence.
    mx_outcome = str(row.get("dns_mx_outcome", "")).strip().lower()
    if mx_outcome in {"answer", "nxdomain"}:
        add_binary_item(items, "MX_record", row.get("mx_present"))

    for col, label in [
        ("mta_sts_dns_present", "MTA_STS"),
        ("tls_rpt_dns_present", "TLS_RPT"),
        ("bimi_default_dns_present", "BIMI"),
    ]:
        outcome_col = {
            "MTA_STS": "dns_mta_sts_txt_outcome",
            "TLS_RPT": "dns_tls_rpt_txt_outcome",
            "BIMI": "dns_bimi_default_txt_outcome",
        }[label]
        outcome = str(row.get(outcome_col, "")).strip().lower()
        if outcome == "answer" and is_one(row.get(col)):
            items.add(f"{label}=record_found")

    return items


def build_transactions(df: pd.DataFrame) -> Tuple[List[Set[str]], pd.DataFrame]:
    txns: List[Set[str]] = []
    rows = []
    for _, row in df.iterrows():
        basket = create_transaction(row)
        if not basket:
            continue
        txns.append(basket)
        rows.append({
            "domain": row["domain"],
            "item_count": len(basket),
            "items": " ; ".join(sorted(basket)),
        })
    return txns, pd.DataFrame(rows)


# --------------------------------- Apriori ------------------------------------
def apriori(transactions: Sequence[Set[str]], min_count: int, max_len: int):
    transaction_sets = [set(t) for t in transactions]
    item_counts = Counter(item for txn in transaction_sets for item in txn)
    frequent: Dict[FrozenSet[str], int] = {
        frozenset([item]): count for item, count in item_counts.items() if count >= min_count
    }
    previous = sorted([set(x) for x in frequent if len(x) == 1], key=lambda s: next(iter(s)))
    k = 2

    while previous and k <= max_len:
        candidates: Set[FrozenSet[str]] = set()
        prev_frozen = {frozenset(x) for x in previous}
        for i in range(len(previous)):
            for j in range(i + 1, len(previous)):
                union = previous[i] | previous[j]
                if len(union) != k:
                    continue
                # Apriori prune: every (k-1)-subset must be frequent.
                if all(frozenset(s) in prev_frozen for s in itertools.combinations(union, k - 1)):
                    candidates.add(frozenset(union))
        if not candidates:
            break

        counts = Counter()
        for txn in transaction_sets:
            for candidate in candidates:
                if candidate.issubset(txn):
                    counts[candidate] += 1
        current = [set(candidate) for candidate, count in counts.items() if count >= min_count]
        for candidate, count in counts.items():
            if count >= min_count:
                frequent[candidate] = count
        previous = sorted(current, key=lambda s: tuple(sorted(s)))
        k += 1

    return frequent


# -------------------------------- FP-Growth -----------------------------------
@dataclass
class FPNode:
    item: str | None
    parent: "FPNode | None"
    count: int = 0
    children: Dict[str, "FPNode"] = field(default_factory=dict)


def build_fp_tree(patterns: Sequence[Tuple[Sequence[str], int]], min_count: int):
    frequency = Counter()
    for items, weight in patterns:
        frequency.update({item: weight for item in set(items)})
    frequency = Counter({item: count for item, count in frequency.items() if count >= min_count})
    if not frequency:
        return None, None

    root = FPNode(None, None, 0)
    header: Dict[str, List] = {item: [count, []] for item, count in frequency.items()}

    for items, weight in patterns:
        ordered = sorted(
            (item for item in set(items) if item in frequency),
            key=lambda item: (-frequency[item], item),
        )
        current = root
        for item in ordered:
            child = current.children.get(item)
            if child is None:
                child = FPNode(item, current, 0)
                current.children[item] = child
                header[item][1].append(child)
            child.count += weight
            current = child
    return root, header


def mine_fp_tree(header: Dict[str, List], suffix: FrozenSet[str], output: Dict[FrozenSet[str], int], min_count: int, max_len: int):
    # Mine least-frequent items first, as in the FP-growth conditional-tree procedure.
    for item in sorted(header, key=lambda x: (header[x][0], x)):
        new_pattern = frozenset(set(suffix) | {item})
        if len(new_pattern) > max_len:
            continue
        output[new_pattern] = int(header[item][0])

        conditional_patterns: List[Tuple[Sequence[str], int]] = []
        for node in header[item][1]:
            path = []
            parent = node.parent
            while parent is not None and parent.item is not None:
                path.append(parent.item)
                parent = parent.parent
            if path:
                conditional_patterns.append((path, node.count))

        if conditional_patterns and len(new_pattern) < max_len:
            _, conditional_header = build_fp_tree(conditional_patterns, min_count)
            if conditional_header:
                mine_fp_tree(conditional_header, new_pattern, output, min_count, max_len)


def fp_growth(transactions: Sequence[Set[str]], min_count: int, max_len: int):
    patterns = [(sorted(set(txn)), 1) for txn in transactions]
    _, header = build_fp_tree(patterns, min_count)
    output: Dict[FrozenSet[str], int] = {}
    if header:
        mine_fp_tree(header, frozenset(), output, min_count, max_len)
    return output


# ------------------------------- Rule metrics --------------------------------
def make_rules(frequent: Dict[FrozenSet[str], int], n_transactions: int, min_confidence: float):
    rules = []
    for itemset, union_count in frequent.items():
        if len(itemset) < 2:
            continue
        support = union_count / n_transactions
        ordered = sorted(itemset)
        for r in range(1, len(ordered)):
            for antecedent_tuple in itertools.combinations(ordered, r):
                antecedent = frozenset(antecedent_tuple)
                consequent = itemset - antecedent
                antecedent_count = frequent.get(antecedent)
                consequent_count = frequent.get(consequent)
                if not antecedent_count or not consequent_count:
                    continue
                confidence = union_count / antecedent_count
                if confidence < min_confidence:
                    continue
                consequent_support = consequent_count / n_transactions
                lift = confidence / consequent_support
                conviction = (
                    math.inf if math.isclose(confidence, 1.0)
                    else (1.0 - consequent_support) / (1.0 - confidence)
                )
                rules.append({
                    "antecedent": " + ".join(sorted(antecedent)),
                    "consequent": " + ".join(sorted(consequent)),
                    "rule": " + ".join(sorted(antecedent)) + " -> " + " + ".join(sorted(consequent)),
                    "antecedent_size": len(antecedent),
                    "consequent_size": len(consequent),
                    "support_count": int(union_count),
                    "support": support,
                    "confidence": confidence,
                    "lift": lift,
                    "conviction": conviction,
                })
    return pd.DataFrame(rules)


def itemsets_to_frame(itemsets: Dict[FrozenSet[str], int], n: int) -> pd.DataFrame:
    rows = []
    for items, count in itemsets.items():
        rows.append({
            "itemset": " + ".join(sorted(items)),
            "itemset_length": len(items),
            "support_count": int(count),
            "support": count / n,
        })
    return pd.DataFrame(rows).sort_values(
        ["itemset_length", "support", "itemset"], ascending=[True, False, True]
    ).reset_index(drop=True)


def support_frame(transactions: Sequence[Set[str]], n: int) -> pd.DataFrame:
    counts = Counter(item for txn in transactions for item in txn)
    return pd.DataFrame([
        {"item": item, "support_count": count, "support": count / n}
        for item, count in counts.items()
    ]).sort_values(["support", "item"], ascending=[False, True]).reset_index(drop=True)


def serialise_rules(rules: pd.DataFrame) -> pd.DataFrame:
    if rules.empty:
        return rules
    return rules.sort_values(
        ["lift", "confidence", "support"], ascending=[False, False, False]
    ).reset_index(drop=True)


def write_report(out_dir: Path, n_domains: int, n_tx: int, item_count: int, min_count: int,
                 apriori_items: Dict[FrozenSet[str], int], fp_items: Dict[FrozenSet[str], int],
                 apriori_rules: pd.DataFrame, fp_rules: pd.DataFrame,
                 transactions_df: pd.DataFrame, txn_source_rows: int, apriori_seconds: float, fpgrowth_seconds: float):
    a_keys, f_keys = set(apriori_items), set(fp_items)
    exact_items = a_keys == f_keys and all(apriori_items[k] == fp_items[k] for k in a_keys)
    top = serialise_rules(apriori_rules)
    if top.empty:
        top_lines = ["No rules met the current minimum confidence threshold. Lower it cautiously if appropriate."]
    else:
        top_lines = []
        for _, r in top.head(MAX_RULES_IN_REPORT).iterrows():
            top_lines.append(
                f"- **{r['rule']}** — support {r['support']:.3f} ({int(r['support_count'])} domains), "
                f"confidence {r['confidence']:.3f}, lift {r['lift']:.3f}, conviction {r['conviction']:.3f}."
            )

    content = [
        "# SecureMailScope — Association Rule Mining Results",
        "",
        "## Run configuration",
        f"- Eligible audited domains: **{n_domains}**",
        f"- Transactions created: **{n_tx}**",
        f"- Source rows excluded for critical DNS uncertainty: **{n_domains and txn_source_rows - n_domains or 0}**",
        f"- Unique transaction items: **{item_count}**",
        f"- Minimum support: **{MIN_SUPPORT:.2%}** (at least **{min_count}** domains)",
        f"- Minimum confidence: **{MIN_CONFIDENCE:.2%}**",
        f"- Maximum frequent-itemset length: **{MAX_ITEMSET_LENGTH}**",
        "- Dataset: audited expanded DNS dataset; only `dns_critical_status=observed` rows are used.",
        "- Company names, industry, country, source cohort, domain names and cluster labels are excluded from the transactions.",
        "",
        "## Algorithms and consistency check",
        f"- Apriori frequent itemsets: **{len(apriori_items)}**",
        f"- FP-Growth frequent itemsets: **{len(fp_items)}**",
        f"- Apriori association rules meeting confidence threshold: **{len(apriori_rules)}**",
        f"- FP-Growth association rules meeting confidence threshold: **{len(fp_rules)}**",
        f"- Apriori frequent-itemset runtime: **{apriori_seconds:.3f} seconds**",
        f"- FP-Growth frequent-itemset runtime: **{fpgrowth_seconds:.3f} seconds**",
        f"- Frequent itemset counts and support match exactly between implementations: **{'Yes' if exact_items else 'No'}**",
        "",
        "## How to interpret the metrics",
        "- **Support:** fraction of all eligible domain transactions containing both sides of a rule.",
        "- **Confidence:** fraction of transactions containing the antecedent that also contain the consequent.",
        "- **Lift:** confidence divided by the consequent's support; values greater than 1 indicate positive association in this dataset.",
        "- **Conviction:** compares the observed rule with the expectation under independence; higher values indicate a stronger directional implication, with infinity when confidence is 1.",
        "- Association rules describe co-occurrence, not causation, policy correctness, deliverability, or maliciousness.",
        "",
        "## Transaction design",
        "- SPF and DMARC are represented by categorical items (presence, qualifier, policy, reporting, alignment and selected mechanism patterns).",
        "- SPF mechanism counts are grouped as presence/absence or small count bands rather than treated as raw continuous values.",
        "- Optional MTA-STS, TLS-RPT and BIMI items are included only when a record was positively observed; optional DNS failures are not converted into absence.",
        "- MX presence/absence is included only when the MX query outcome is known.",
        "- DNS-critical error rows are excluded rather than interpreted as missing configuration.",
        "",
        "## Highest-ranked Apriori rules",
        *top_lines,
        "",
        "## Limitations",
        "- Results depend on the chosen support, confidence and maximum itemset length thresholds.",
        "- The 800 StackScan entries are balanced at 40 per industry; rules must not be interpreted as industry prevalence.",
        "- The 200 Tranco entries are general web domains, not verified organisations.",
        "- The rules apply to the collected DNS snapshot and may change as records change.",
        "- A rule such as SPF presence co-occurring with a DMARC policy is not evidence that either domain is fully secure or compliant.",
        "",
        "## Generated files",
        "- `transactions.csv`: one row per domain with a semicolon-separated list of categorical items.",
        "- `transaction_item_support.csv`: support for each individual item.",
        "- `frequent_itemsets_apriori.csv` and `frequent_itemsets_fpgrowth.csv`: frequent itemsets and support counts.",
        "- `association_rules_apriori.csv` and `association_rules_fpgrowth.csv`: all rules meeting the confidence threshold, with support, confidence, lift and conviction.",
        "- `association_rules_apriori_top100.csv` and `association_rules_fpgrowth_top100.csv`: top 100 rules ranked by lift, confidence and support.",
        "- `algorithm_comparison.csv`: summary of agreement between Apriori and FP-Growth.",
        "",
    ]
    (out_dir / "association_rule_mining_report.md").write_text("\n".join(content), encoding="utf-8")


def main() -> int:
    root = project_root()
    input_path = root / "data" / "processed" / "domain_security_scan_expanded_audited.csv"
    if not input_path.exists():
        raise FileNotFoundError(
            f"Required audited dataset not found: {input_path}\n"
            "Place domain_security_scan_expanded_audited.csv in data/processed/. "
            "This script intentionally does not fall back to an unaudited dataset."
        )

    df = pd.read_csv(input_path)
    required = [
        "domain", "dns_critical_status", "spf_present", "spf_all_qualifier",
        "spf_include_count", "spf_a_count", "spf_mx_count", "spf_ip4_count",
        "spf_ip6_count", "spf_exists_count", "spf_ptr_count", "spf_multiple_records",
        "spf_redirect_present", "dmarc_present", "dmarc_policy", "dmarc_subdomain_policy",
        "dmarc_pct", "dmarc_pct_explicit", "dmarc_rua_present", "dmarc_ruf_present",
        "dmarc_adkim", "dmarc_aspf", "dns_mx_outcome", "mx_present",
        "dns_mta_sts_txt_outcome", "mta_sts_dns_present", "dns_tls_rpt_txt_outcome",
        "tls_rpt_dns_present", "dns_bimi_default_txt_outcome", "bimi_default_dns_present",
    ]
    require_columns(df, required)

    eligible = df[df["dns_critical_status"].astype(str).str.lower().eq(ELIGIBLE_STATUS)].copy()
    if eligible.empty:
        raise ValueError("No rows have dns_critical_status='observed'; refusing to mine uncertain DNS data.")
    if eligible["domain"].duplicated().any():
        raise ValueError("Duplicate domains found in eligible audited data. Resolve duplicates before mining.")

    transactions, transaction_rows = build_transactions(eligible)
    n_tx = len(transactions)
    if n_tx != len(eligible):
        raise RuntimeError(f"Transaction count ({n_tx}) does not match eligible row count ({len(eligible)}).")

    min_count = max(1, math.ceil(MIN_SUPPORT * n_tx))
    print(f"Audited dataset rows: {len(df)}")
    print(f"Eligible observed domains: {len(eligible)}")
    print(f"Transactions: {n_tx}")
    print(f"Unique transaction items: {len(set().union(*transactions))}")
    print(f"Minimum support count: {min_count}")
    print("Running Apriori...")
    apriori_start = time.perf_counter()
    a_items = apriori(transactions, min_count, MAX_ITEMSET_LENGTH)
    apriori_seconds = time.perf_counter() - apriori_start
    print(f"Apriori frequent itemsets: {len(a_items)} ({apriori_seconds:.3f}s)")
    print("Running FP-Growth...")
    fpgrowth_start = time.perf_counter()
    f_items = fp_growth(transactions, min_count, MAX_ITEMSET_LENGTH)
    fpgrowth_seconds = time.perf_counter() - fpgrowth_start
    print(f"FP-Growth frequent itemsets: {len(f_items)} ({fpgrowth_seconds:.3f}s)")

    a_rules = serialise_rules(make_rules(a_items, n_tx, MIN_CONFIDENCE))
    f_rules = serialise_rules(make_rules(f_items, n_tx, MIN_CONFIDENCE))
    out_dir = root / "reports" / "association_rule_mining"
    out_dir.mkdir(parents=True, exist_ok=True)

    transaction_rows.to_csv(out_dir / "transactions.csv", index=False)
    support_frame(transactions, n_tx).to_csv(out_dir / "transaction_item_support.csv", index=False)
    itemsets_to_frame(a_items, n_tx).to_csv(out_dir / "frequent_itemsets_apriori.csv", index=False)
    itemsets_to_frame(f_items, n_tx).to_csv(out_dir / "frequent_itemsets_fpgrowth.csv", index=False)
    a_rules.to_csv(out_dir / "association_rules_apriori.csv", index=False)
    f_rules.to_csv(out_dir / "association_rules_fpgrowth.csv", index=False)
    a_rules.head(100).to_csv(out_dir / "association_rules_apriori_top100.csv", index=False)
    f_rules.head(100).to_csv(out_dir / "association_rules_fpgrowth_top100.csv", index=False)

    a_keys, f_keys = set(a_items), set(f_items)
    all_match = a_keys == f_keys and all(a_items[k] == f_items[k] for k in a_keys)
    comparison = pd.DataFrame([{
        "algorithm_1": "Apriori",
        "algorithm_2": "FP-Growth",
        "apriori_frequent_itemsets": len(a_items),
        "fpgrowth_frequent_itemsets": len(f_items),
        "apriori_rules": len(a_rules),
        "fpgrowth_rules": len(f_rules),
        "exact_itemset_support_match": all_match,
        "min_support": MIN_SUPPORT,
        "min_confidence": MIN_CONFIDENCE,
        "max_itemset_length": MAX_ITEMSET_LENGTH,
        "apriori_runtime_seconds": apriori_seconds,
        "fpgrowth_runtime_seconds": fpgrowth_seconds,
    }])
    comparison.to_csv(out_dir / "algorithm_comparison.csv", index=False)

    write_report(
        out_dir, len(eligible), n_tx, len(set().union(*transactions)), min_count,
        a_items, f_items, a_rules, f_rules, transaction_rows, len(df), apriori_seconds, fpgrowth_seconds
    )
    print("\nAssociation Rule Mining completed.")
    print(f"Apriori rules: {len(a_rules)} | FP-Growth rules: {len(f_rules)}")
    print(f"Exact frequent itemset/support agreement: {all_match}")
    print(f"Output folder: {out_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
