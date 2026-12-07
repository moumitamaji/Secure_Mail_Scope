"""Exploratory analysis for the audited SecureMailScope pilot dataset.

Run from project root after `audit_dataset.py`:
    python scripts/eda.py

Requires pandas and matplotlib. Saves summary CSVs and charts under reports/eda/.
This script is descriptive only; it does not train a clustering model.
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data" / "processed" / "domain_security_scan_audited.csv"
OUT_DIR = ROOT / "reports" / "eda"


def main() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {CSV_PATH}. Run `python scripts/audit_dataset.py` first."
        )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CSV_PATH)

    print("=== SECUREMAILSCOPE EDA ===")
    print(f"Rows: {len(df)} | Columns: {len(df.columns)} | Unique domains: {df['domain'].nunique()}")
    print("\nColumn types:\n", df.dtypes.value_counts().to_string())

    missing = df.isna().sum().rename("missing_count").to_frame()
    missing["missing_percent"] = (missing["missing_count"] / len(df) * 100).round(1)
    missing.sort_values(["missing_count"], ascending=False).to_csv(OUT_DIR / "missing_values.csv")

    numeric = df.select_dtypes(include="number")
    numeric.describe().T.to_csv(OUT_DIR / "numeric_summary.csv")
    constant = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
    (OUT_DIR / "constant_columns.txt").write_text(
        "Columns with one unique value in this sample:\n" + "\n".join(constant) + "\n",
        encoding="utf-8",
    )

    # Live security configuration combination; unknown stays distinct from absent.
    def posture(row: pd.Series) -> str:
        if pd.isna(row.get("spf_present")) or pd.isna(row.get("dmarc_present")):
            return "Unknown (DNS error)"
        spf, dmarc = int(row["spf_present"]), int(row["dmarc_present"])
        if spf and dmarc:
            return "SPF + DMARC"
        if spf:
            return "SPF only"
        if dmarc:
            return "DMARC only"
        return "Neither detected"

    df["live_posture_group"] = df.apply(posture, axis=1)
    df["live_posture_group"].value_counts().rename_axis("posture_group").reset_index(name="domains").to_csv(
        OUT_DIR / "live_posture_counts.csv", index=False
    )

    def bar_chart(series: pd.Series, title: str, xlabel: str, filename: str) -> None:
        counts = series.value_counts(dropna=False)
        fig, ax = plt.subplots(figsize=(9, 5))
        counts.plot(kind="bar", ax=ax)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Number of domains")
        ax.tick_params(axis="x", labelrotation=25)
        fig.tight_layout()
        fig.savefig(OUT_DIR / filename, dpi=160)
        plt.close(fig)

    bar_chart(df["live_posture_group"], "Live SPF and DMARC posture groups", "Observed posture", "posture_groups.png")
    bar_chart(df.loc[df["dmarc_present"] == 1, "dmarc_policy"], "DMARC policy among detected records", "DMARC policy", "dmarc_policy.png")
    bar_chart(df.loc[df["spf_present"] == 1, "spf_all_qualifier"], "SPF all-mechanism qualifier", "SPF qualifier", "spf_qualifier.png")
    bar_chart(df["source_industry"], "Industries represented in the pilot sample", "Industry", "industry_distribution.png")

    print("\nLive posture groups:\n", df["live_posture_group"].value_counts().to_string())
    print("\nDMARC policies (detected records):\n", df.loc[df["dmarc_present"] == 1, "dmarc_policy"].value_counts().to_string())
    print("\nConstant columns in this pilot sample:\n", "\n".join(constant) if constant else "None")
    print(f"\nEDA outputs saved to: {OUT_DIR}")
    print("Reminder: 25 rows are only a pilot sample; do not fit final clustering models yet.")


if __name__ == "__main__":
    main()
