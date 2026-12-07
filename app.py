from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# -----------------------------------------------------------------------------
# SecureMailScope dashboard
# Read-only presentation of saved project outputs. No DNS queries or model runs.
# -----------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
REPORTS = PROJECT_ROOT / "reports"
DATA = PROJECT_ROOT / "data"

PAGES = [
    "Overview",
    "Dataset & Security Posture",
    "Clustering & Group Profiles",
    "Validation & Compliance",
    "Sector Dashboard",
]

PALETTE = ["#315EFB", "#11A6A6", "#F2A541", "#8B70D6", "#E06B75", "#6C8299"]
POSTURE_ORDER = [
    "SPF + DMARC",
    "SPF only",
    "DMARC only",
    "Neither",
    "Unknown (critical DNS error)",
]

STANDARD_CANDIDATES = {
    "K-Means · standard · k=8": "KMeans_standard_k8",
    "Hierarchical Ward · standard · k=8": "Ward_standard_k8",
    "DBSCAN · standard": "DBSCAN_standard_min10_eps1.8376",
}


st.set_page_config(
    page_title="SecureMailScope",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def read_csv(relative_path: str) -> pd.DataFrame | None:
    """Load a saved project CSV. Missing optional outputs return None."""
    path = PROJECT_ROOT / relative_path
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception as exc:  # Keep one bad optional file from crashing the app.
        return None


def first_csv(paths: Iterable[str]) -> tuple[pd.DataFrame | None, str | None]:
    for relative_path in paths:
        df = read_csv(relative_path)
        if df is not None:
            return df, relative_path
    return None, None


def section_title(title: str, subtitle: str | None = None) -> None:
    subtitle_html = f'<p class="section-subtitle">{subtitle}</p>' if subtitle else ""
    st.markdown(
        f'<div class="section-heading"><div class="section-kicker">SECUREMAILSCOPE WORKSPACE</div>'
        f'<h1>{title}</h1>{subtitle_html}</div>',
        unsafe_allow_html=True,
    )


def show_missing(relative_path: str) -> None:
    st.info(f"This saved output was not found: `{relative_path}`")


def show_chart(fig: go.Figure, height: int | None = None) -> None:
    if height:
        fig.update_layout(height=height)
    # Let Streamlit apply the active Light/Dark/System theme to Plotly.
    # Avoid fixed white templates and fixed text colours so charts follow the UI.
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=22, r=22, t=56, b=24),
        font=dict(family="Inter, Segoe UI, Arial, sans-serif", size=12),
        title=dict(font=dict(size=16), x=0.025, xanchor="left"),
        legend_title_text="",
    )
    st.plotly_chart(
        fig, width="stretch", theme="streamlit",
        config={"displayModeBar": False},
    )


def posture_counts() -> pd.DataFrame | None:
    return read_csv("reports/eda_final/live_posture_counts.csv")


def metadata() -> pd.DataFrame | None:
    return read_csv("reports/preprocessing_final/domain_modeling_metadata.csv")


def audited_domains() -> pd.DataFrame | None:
    return read_csv("data/processed/domain_security_scan_expanded_audited.csv")


def metric_value(df: pd.DataFrame | None, column: str, default: int = 0) -> int:
    if df is None or column not in df.columns:
        return default
    return int(pd.to_numeric(df[column], errors="coerce").fillna(0).sum())


def style_table(df: pd.DataFrame, *, height: int = 360) -> None:
    st.dataframe(df, width="stretch", hide_index=True, height=height)


def candidate_profile_chart(candidate: str, posture_df: pd.DataFrame) -> None:
    selected = posture_df[posture_df["candidate"] == candidate].copy()
    if selected.empty:
        st.info(f"No group posture profile found for `{candidate}`.")
        return

    selected["within_group_pct"] = pd.to_numeric(
        selected["within_group_pct"], errors="coerce"
    )
    pivot = (
        selected.pivot_table(
            index="group", columns="posture", values="within_group_pct", aggfunc="sum"
        )
        .fillna(0)
        .reset_index()
    )
    ordered_postures = [p for p in POSTURE_ORDER if p in pivot.columns]
    remaining = [c for c in pivot.columns if c not in ["group", *ordered_postures]]
    ordered_postures.extend(remaining)
    fig = px.bar(
        pivot,
        x="group",
        y=ordered_postures,
        barmode="stack",
        category_orders={"group": sorted(pivot["group"].tolist())},
        color_discrete_sequence=PALETTE,
        labels={"value": "Domains within group (%)", "group": "Posture group"},
        title="Security posture composition within each group",
    )
    fig.update_yaxes(title="Share of group (%)", range=[0, 100])
    show_chart(fig, height=410)


def candidate_configuration_charts(candidate: str, config_df: pd.DataFrame) -> None:
    selected = config_df[config_df["candidate"] == candidate].copy()
    if selected.empty:
        st.info("No detailed SPF/DMARC configuration profiles were found for this candidate.")
        return

    config_types = [c for c in ["SPF qualifier", "DMARC policy"] if c in selected["configuration"].unique()]
    if not config_types:
        st.info("The configuration profile does not contain the expected SPF/DMARC categories.")
        return

    cols = st.columns(len(config_types))
    for col, config_type in zip(cols, config_types):
        part = selected[selected["configuration"] == config_type]
        pivot = (
            part.pivot_table(
                index="group", columns="category", values="within_eligible_pct", aggfunc="sum"
            )
            .fillna(0)
            .reset_index()
        )
        categories = [c for c in pivot.columns if c != "group"]
        fig = px.bar(
            pivot,
            x="group",
            y=categories,
            barmode="stack",
            color_discrete_sequence=PALETTE,
            labels={"value": "Within-group share (%)", "group": "Group"},
            title=config_type,
        )
        fig.update_yaxes(title="Share (%)", range=[0, 100])
        with col:
            show_chart(fig, height=360)


def quantile_heatmap(candidate: str, crosstab: pd.DataFrame) -> None:
    subset = crosstab[crosstab["candidate"] == candidate].copy()
    if subset.empty:
        st.info(f"No compliance-quantile cross-tabulation found for `{candidate}`.")
        return
    group_col = "group"
    quantile_cols = [
        c for c in subset.columns
        if str(c).startswith("Q1") or str(c).startswith("Q2")
        or str(c).startswith("Q3") or str(c).startswith("Q4")
    ]
    if not quantile_cols:
        st.info("Expected compliance quantile columns were not found in this file.")
        return
    matrix = subset.set_index(group_col)[quantile_cols]
    matrix = matrix.apply(pd.to_numeric, errors="coerce").fillna(0)
    fig = px.imshow(
        matrix,
        text_auto=True,
        aspect="auto",
        color_continuous_scale="Blues",
        labels=dict(x="Compliance-score quantile", y="Cluster group", color="Domains"),
        title="Domains by cluster and compliance-score quantile",
    )
    show_chart(fig, height=max(360, 50 * len(matrix) + 100))


def page_overview() -> None:
    st.markdown(
        """
        <div class="hero">
          <div class="hero-kicker">EMAIL SECURITY POSTURE ANALYSIS</div>
          <div class="hero-title">🛡️ SecureMailScope</div>
          <div class="hero-subtitle">Email Security Posture Grouping Across Domains</div>
          <div class="hero-description">
            Group domains by SPF and DMARC configuration to reveal recurring security-posture
            patterns and compare the exposure profiles of each group.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    posture = posture_counts()
    meta = metadata()
    audited = audited_domains()
    candidate = read_csv("reports/final_validation/candidate_comparison.csv")

    total_domains = len(audited) if audited is not None else metric_value(posture, "domain_count")
    eligible_domains = len(meta) if meta is not None else 0
    spf_count = int(pd.to_numeric(meta["spf_present"], errors="coerce").fillna(0).sum()) if meta is not None and "spf_present" in meta else 0
    dmarc_count = int(pd.to_numeric(meta["dmarc_present"], errors="coerce").fillna(0).sum()) if meta is not None and "dmarc_present" in meta else 0
    dbscan_noise = 0
    if candidate is not None and "candidate" in candidate.columns:
        row = candidate[candidate["candidate"] == STANDARD_CANDIDATES["DBSCAN · standard"]]
        if not row.empty and "noise_domains" in row.columns:
            noise_value = pd.to_numeric(row.iloc[0]["noise_domains"], errors="coerce")
            if pd.notna(noise_value):
                dbscan_noise = int(noise_value)

    st.markdown("#### Dataset at a glance")
    cards = st.columns(5)
    metrics = [
        ("Audited domains", f"{total_domains:,}"),
        ("Clustering eligible", f"{eligible_domains:,}"),
        ("SPF present", f"{spf_count:,}"),
        ("DMARC present", f"{dmarc_count:,}"),
        ("DBSCAN noise", f"{dbscan_noise:,}"),
    ]
    for col, (label, value) in zip(cards, metrics):
        col.metric(label, value)

    left, right = st.columns([1.08, 0.92], gap="large")
    with left:
        st.markdown("#### Observed SPF / DMARC posture")
        if posture is not None and {"live_posture_eda", "domain_count"}.issubset(posture.columns):
            chart = posture.copy()
            chart["domain_count"] = pd.to_numeric(chart["domain_count"], errors="coerce").fillna(0)
            chart = chart.sort_values("domain_count", ascending=True)
            fig = px.bar(
                chart,
                x="domain_count",
                y="live_posture_eda",
                orientation="h",
                color="live_posture_eda",
                color_discrete_sequence=PALETTE,
                labels={"domain_count": "Domains", "live_posture_eda": "Observed posture"},
                title="Audited domain population",
            )
            fig.update_layout(showlegend=False)
            show_chart(fig, height=340)
        else:
            show_missing("reports/eda_final/live_posture_counts.csv")
    with right:
        st.markdown("#### Dataset source cohorts")
        cohort = read_csv("reports/eda_final/cohort_summary.csv")
        if cohort is not None and {"source_population", "domain_count"}.issubset(cohort.columns):
            fig = px.bar(
                cohort,
                x="domain_count",
                y="source_population",
                orientation="h",
                color="source_population",
                color_discrete_sequence=PALETTE,
                labels={"domain_count": "Domains", "source_population": "Source cohort"},
                title="Source population composition",
            )
            fig.update_layout(showlegend=False)
            show_chart(fig, height=340)
        else:
            show_missing("reports/eda_final/cohort_summary.csv")

    st.markdown("#### Project objectives")
    obj_cols = st.columns(3, gap="medium")
    objective_cards = [
        ("01 · Group domains", "Identify recurring SPF/DMARC configuration patterns using clustering."),
        ("02 · Interpret exposure", "Describe the security-posture composition of every discovered group."),
        ("03 · Evaluate separation", "Report cluster validity, stability and compliance-score separation."),
    ]
    for col, (heading, body) in zip(obj_cols, objective_cards):
        with col:
            st.markdown(
                f'<div class="objective-card"><div class="objective-heading">{heading}</div><div>{body}</div></div>',
                unsafe_allow_html=True,
            )
    st.markdown(
        "**Intended users:** email administrators and sector security bodies.\n\n"
        "**Workflow:** public DNS observations → SPF/DMARC feature extraction → clustering → group exposure profiles → validation → sector comparison."
    )
    st.caption(
        "Read-only research dashboard based on saved DNS observations and model outputs. "
        "It does not run new DNS queries, retrain models, certify compliance or classify domains as malicious."
    )


def page_dataset() -> None:
    section_title(
        "Dataset & Security Posture",
        "Explore the audited DNS population and the SPF/DMARC configurations used to form posture groups.",
    )
    posture = posture_counts()
    meta = metadata()

    if posture is not None and {"live_posture_eda", "domain_count"}.issubset(posture.columns):
        col1, col2 = st.columns([1.05, 0.95], gap="large")
        with col1:
            chart = posture.copy()
            chart["domain_count"] = pd.to_numeric(chart["domain_count"], errors="coerce").fillna(0)
            fig = px.bar(
                chart.sort_values("domain_count", ascending=True),
                x="domain_count",
                y="live_posture_eda",
                orientation="h",
                color="live_posture_eda",
                color_discrete_sequence=PALETTE,
                labels={"domain_count": "Domains", "live_posture_eda": "Posture"},
                title="Observed security posture",
            )
            fig.update_layout(showlegend=False)
            show_chart(fig, height=370)
        with col2:
            cohort = read_csv("reports/eda_final/cohort_summary.csv")
            if cohort is not None and {"source_population", "domain_count"}.issubset(cohort.columns):
                fig = px.pie(
                    cohort,
                    names="source_population",
                    values="domain_count",
                    hole=0.52,
                    color_discrete_sequence=PALETTE,
                    title="Source cohort distribution",
                )
                show_chart(fig, height=370)
            else:
                show_missing("reports/eda_final/cohort_summary.csv")
    else:
        show_missing("reports/eda_final/live_posture_counts.csv")

    st.markdown("#### SPF and DMARC configuration distributions")
    spf, spf_path = first_csv([
        "reports/eda_final/spf_qualifier_corrected_counts.csv",
        "reports/preprocessing_final/spf_qualifier_corrected_counts.csv",
    ])
    dmarc = read_csv("reports/eda_final/dmarc_policy_counts.csv")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        if spf is not None:
            x_col = next((c for c in ["spf_qualifier_class", "spf_qualifier_class_corrected", "spf_all_qualifier", "qualifier", "category"] if c in spf.columns), None)
            y_col = next((c for c in ["domain_count", "count"] if c in spf.columns), None)
            if x_col and y_col:
                fig = px.bar(
                    spf,
                    x=x_col,
                    y=y_col,
                    color=x_col,
                    color_discrete_sequence=PALETTE,
                    title="Corrected SPF qualifier distribution",
                    labels={x_col: "SPF qualifier", y_col: "Domains"},
                )
                fig.update_layout(showlegend=False)
                show_chart(fig, height=350)
                st.caption(f"Source: `{spf_path}`")
            else:
                st.warning("The corrected SPF file is present, but its expected count columns were not recognised.")
        elif meta is not None and "spf_qualifier_class_corrected" in meta.columns:
            derived = (
                meta["spf_qualifier_class_corrected"].fillna("missing")
                .value_counts().rename_axis("qualifier").reset_index(name="domain_count")
            )
            fig = px.bar(
                derived,
                x="qualifier",
                y="domain_count",
                color="qualifier",
                color_discrete_sequence=PALETTE,
                title="Corrected SPF qualifier distribution",
                labels={"qualifier": "SPF qualifier", "domain_count": "Eligible domains"},
            )
            fig.update_layout(showlegend=False)
            show_chart(fig, height=350)
            st.caption("Derived from the saved 992-domain modelling metadata.")
        else:
            st.info("No corrected SPF qualifier count file or corrected metadata column was found. The legacy parser output is intentionally not substituted.")
    with c2:
        if dmarc is not None and {"dmarc_policy", "domain_count"}.issubset(dmarc.columns):
            fig = px.bar(
                dmarc,
                x="dmarc_policy",
                y="domain_count",
                color="dmarc_policy",
                color_discrete_sequence=PALETTE,
                title="DMARC policy distribution",
                labels={"dmarc_policy": "DMARC policy", "domain_count": "Domains"},
            )
            fig.update_layout(showlegend=False)
            show_chart(fig, height=350)
        else:
            show_missing("reports/eda_final/dmarc_policy_counts.csv")

    st.markdown("#### Dataset and eligibility notes")
    audited = audited_domains()
    total = len(audited) if audited is not None else metric_value(posture, "domain_count")
    eligible = len(meta) if meta is not None else 0
    unknown = 0
    if posture is not None and "live_posture_eda" in posture.columns:
        unknown_rows = posture[posture["live_posture_eda"].astype(str).str.contains("Unknown", case=False, na=False)]
        unknown = metric_value(unknown_rows, "domain_count")
    a, b, c = st.columns(3)
    a.metric("Audited domains", f"{total:,}")
    b.metric("Clustering-eligible domains", f"{eligible:,}")
    c.metric("Unknown critical DNS outcomes", f"{unknown:,}")
    st.info(
        "Clustering and compliance analyses use the 992 eligible domains. "
        "The eight domains with critical DNS errors remain visible in the audited posture summary, "
        "but are excluded from the primary modelling population."
    )

    if meta is not None:
        with st.expander("Dataset fields used for interpretation"):
            fields = [
                "domain", "source_population", "source_industry", "source_country",
                "spf_present", "dmarc_present", "dmarc_policy",
                "spf_qualifier_class_corrected", "dns_critical_error_count",
            ]
            available = [c for c in fields if c in meta.columns]
            style_table(meta[available].head(12), height=300)


def page_clustering() -> None:
    section_title(
        "Clustering & Group Profiles",
        "Compare the implemented clustering approaches and interpret the SPF/DMARC posture inside each group.",
    )
    comparison = read_csv("reports/final_validation/candidate_comparison.csv")
    posture_profiles = read_csv("reports/final_validation/cluster_posture_profiles.csv")
    configuration_profiles = read_csv("reports/final_validation/cluster_configuration_profiles.csv")

    st.markdown("#### Standard-feature model comparison")
    if comparison is None:
        show_missing("reports/final_validation/candidate_comparison.csv")
    else:
        wanted = [
            "candidate", "algorithm", "n_domains", "n_clusters", "noise_pct",
            "silhouette", "davies_bouldin", "stability_mean_pairwise_ari", "metric_scope",
        ]
        available = [c for c in wanted if c in comparison.columns]
        display = comparison[available].copy()
        rename = {
            "candidate": "Candidate",
            "algorithm": "Algorithm",
            "n_domains": "Domains",
            "n_clusters": "Groups",
            "noise_pct": "Noise (%)",
            "silhouette": "Silhouette",
            "davies_bouldin": "Davies–Bouldin",
            "stability_mean_pairwise_ari": "Mean stability ARI",
            "metric_scope": "Metric scope",
        }
        display = display.rename(columns=rename)
        style_table(display, height=270)
        st.caption(
            "Silhouette values for DBSCAN are calculated on the assigned non-noise subset "
            "using a reproducible 300-row sample; they are not full-population scores."
        )

    if posture_profiles is None:
        show_missing("reports/final_validation/cluster_posture_profiles.csv")
        return

    st.markdown("#### Exposure profile by clustering approach")
    tabs = st.tabs(["K-Means", "Hierarchical Ward", "DBSCAN"])
    tab_candidates = [
        STANDARD_CANDIDATES["K-Means · standard · k=8"],
        STANDARD_CANDIDATES["Hierarchical Ward · standard · k=8"],
        STANDARD_CANDIDATES["DBSCAN · standard"],
    ]
    for tab, candidate in zip(tabs, tab_candidates):
        with tab:
            candidate_profile_chart(candidate, posture_profiles)
            if configuration_profiles is not None:
                st.markdown("**Configuration details within each group**")
                candidate_configuration_charts(candidate, configuration_profiles)
            else:
                show_missing("reports/final_validation/cluster_configuration_profiles.csv")

    st.caption(
        "Group labels are algorithm-specific. A cluster number in one algorithm is not automatically "
        "equivalent to the same number in another algorithm. Profiles describe observed configurations, "
        "not maliciousness."
    )


def page_validation() -> None:
    section_title(
        "Validation & Compliance",
        "Cluster validity, repeated-sample stability, compliance-score quantiles and separation between groups.",
    )
    comparison = read_csv("reports/final_validation/candidate_comparison.csv")
    stability = read_csv("reports/stability_analysis/stability_summary.csv")
    quantiles = read_csv("reports/compliance_baseline/score_quantile_summary.csv")
    separation = read_csv("reports/compliance_baseline/exposure_separation_statistics.csv")
    crosstab = read_csv("reports/compliance_baseline/cluster_score_quantile_crosstab.csv")

    st.markdown("#### Cluster validity and stability comparison")
    if comparison is not None:
        chart_data = comparison.copy()
        if {"candidate", "silhouette"}.issubset(chart_data.columns):
            fig = px.bar(
                chart_data,
                x="candidate",
                y="silhouette",
                color="algorithm" if "algorithm" in chart_data.columns else None,
                color_discrete_sequence=PALETTE,
                title="Silhouette comparison (read together with metric scope)",
                labels={"candidate": "Candidate", "silhouette": "Silhouette score"},
            )
            fig.update_layout(xaxis_tickangle=-22)
            show_chart(fig, height=390)
        if {"candidate", "stability_mean_pairwise_ari"}.issubset(chart_data.columns):
            fig = px.bar(
                chart_data,
                x="candidate",
                y="stability_mean_pairwise_ari",
                color="algorithm" if "algorithm" in chart_data.columns else None,
                color_discrete_sequence=PALETTE,
                title="Mean pairwise ARI across 30 repeated subsamples",
                labels={"candidate": "Candidate", "stability_mean_pairwise_ari": "Mean pairwise ARI"},
            )
            fig.update_yaxes(range=[0, 1])
            fig.update_layout(xaxis_tickangle=-22)
            show_chart(fig, height=390)
    else:
        show_missing("reports/final_validation/candidate_comparison.csv")

    if stability is not None:
        st.markdown("#### Repeated-sample stability summary")
        cols = [
            "model", "repeats", "sample_domains_per_repeat", "mean_clusters",
            "mean_noise_pct", "mean_pairwise_ari_all", "median_pairwise_ari_all",
        ]
        available = [c for c in cols if c in stability.columns]
        style_table(stability[available].rename(columns={
            "model": "Model", "repeats": "Repeats",
            "sample_domains_per_repeat": "Domains per repeat",
            "mean_clusters": "Mean groups", "mean_noise_pct": "Mean noise (%)",
            "mean_pairwise_ari_all": "Mean pairwise ARI",
            "median_pairwise_ari_all": "Median pairwise ARI",
        }), height=260)
    else:
        show_missing("reports/stability_analysis/stability_summary.csv")

    st.markdown("#### Compliance-score quantiles")
    if quantiles is not None and {"quantile_band", "domain_count"}.issubset(quantiles.columns):
        fig = px.bar(
            quantiles,
            x="quantile_band",
            y="domain_count",
            color="quantile_band",
            color_discrete_sequence=PALETTE,
            title="Eligible domains in each compliance-score quantile",
            labels={"quantile_band": "Score quantile", "domain_count": "Domains"},
        )
        fig.update_layout(showlegend=False)
        show_chart(fig, height=340)
        display_cols = [
            c for c in ["quantile_band", "domain_count", "share_pct", "score_min", "score_max"]
            if c in quantiles.columns
        ]
        style_table(quantiles[display_cols], height=220)
    else:
        show_missing("reports/compliance_baseline/score_quantile_summary.csv")

    st.markdown("#### Exposure separation between groups")
    if separation is not None:
        cols = [
            "candidate", "domains_compared", "groups_including_noise_if_any",
            "median_score_range", "between_group_eta_squared",
            "kruskal_wallis_p_value", "quantile_vs_group_cramers_v",
        ]
        available = [c for c in cols if c in separation.columns]
        style_table(separation[available].rename(columns={
            "candidate": "Candidate", "domains_compared": "Domains",
            "groups_including_noise_if_any": "Groups", "median_score_range": "Median score range",
            "between_group_eta_squared": "Eta-squared (η²)",
            "kruskal_wallis_p_value": "Kruskal–Wallis p-value",
            "quantile_vs_group_cramers_v": "Cramér's V",
        }), height=240)
    else:
        show_missing("reports/compliance_baseline/exposure_separation_statistics.csv")

    if crosstab is not None:
        st.markdown("#### Cluster membership across compliance-score quantiles")
        tabs = st.tabs(["K-Means", "Hierarchical Ward", "DBSCAN"])
        quantile_candidates = [
            "K-Means standard k=8",
            "Ward standard k=8",
            "DBSCAN standard",
        ]
        for tab, candidate in zip(tabs, quantile_candidates):
            with tab:
                quantile_heatmap(candidate, crosstab)
    else:
        show_missing("reports/compliance_baseline/cluster_score_quantile_crosstab.csv")

    st.warning(
        "The compliance score is a project-defined 0–100 baseline, not a formal certification. "
        "Its SPF/DMARC components overlap with clustering features, so exposure separation is "
        "descriptive post-hoc evidence rather than independent ground-truth validation."
    )


def industry_group_chart(candidate: str, cohort_profiles: pd.DataFrame) -> None:
    part = cohort_profiles[
        (cohort_profiles["candidate"] == candidate)
        & (cohort_profiles["metadata"] == "source_industry_top5")
    ].copy()
    if part.empty:
        st.info(f"No top-industry profile was found for `{candidate}`.")
        return
    part["within_group_pct"] = pd.to_numeric(part["within_group_pct"], errors="coerce")
    fig = px.bar(
        part,
        x="within_group_pct",
        y="group",
        color="category",
        barmode="group",
        orientation="h",
        color_discrete_sequence=PALETTE,
        title="Top five industries represented in each group",
        labels={
            "within_group_pct": "Share within group (%)",
            "group": "Cluster group",
            "category": "Industry",
        },
    )
    show_chart(fig, height=max(390, 48 * part["group"].nunique() + 100))


def page_sector() -> None:
    section_title(
        "Sector Dashboard",
        "Compare observed SPF/DMARC posture across the organisation sectors represented in the dataset.",
    )
    industry_pct = read_csv("reports/eda_final/industry_posture_percent.csv")
    industry_counts = read_csv("reports/eda_final/industry_posture_counts.csv")
    score_industry = read_csv("reports/compliance_baseline/score_by_industry.csv")

    if industry_pct is not None and "source_industry" in industry_pct.columns:
        value_cols = [c for c in POSTURE_ORDER if c in industry_pct.columns]
        if not value_cols:
            value_cols = [c for c in industry_pct.columns if c != "source_industry"]
        plot_data = industry_pct.sort_values(
            value_cols[0] if value_cols else "source_industry", ascending=True
        )
        fig = px.bar(
            plot_data,
            y="source_industry",
            x=value_cols,
            orientation="h",
            barmode="stack",
            color_discrete_sequence=PALETTE,
            title="Security posture composition by industry",
            labels={"source_industry": "Industry", "value": "Domains (%)"},
        )
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        fig.update_xaxes(title="Share within industry (%)", range=[0, 100])
        show_chart(fig, height=780)
    else:
        show_missing("reports/eda_final/industry_posture_percent.csv")

    if industry_counts is not None:
        with st.expander("Industry posture counts"):
            style_table(industry_counts, height=420)

    st.markdown("#### Compliance baseline by industry")
    if score_industry is not None:
        style_table(score_industry.rename(columns={
            "industry": "Industry",
            "domain_count": "Eligible domains",
            "mean_score": "Mean score",
            "median_score": "Median score",
            "q1_share_pct": "Q1 lowest-score share (%)",
            "q4_share_pct": "Q4 highest-score share (%)",
        }), height=480)
    else:
        show_missing("reports/compliance_baseline/score_by_industry.csv")

    cohort_profiles = read_csv("reports/final_validation/cluster_cohort_profiles.csv")
    if cohort_profiles is not None and {"candidate", "group", "metadata", "category", "within_group_pct"}.issubset(cohort_profiles.columns):
        st.markdown("#### Organisation type within posture groups")
        st.caption("Optional project extension: top-five industry categories represented within each clustering group.")
        tabs = st.tabs(["K-Means", "Hierarchical Ward", "DBSCAN"])
        for tab, candidate in zip(tabs, [
            STANDARD_CANDIDATES["K-Means · standard · k=8"],
            STANDARD_CANDIDATES["Hierarchical Ward · standard · k=8"],
            STANDARD_CANDIDATES["DBSCAN · standard"],
        ]):
            with tab:
                industry_group_chart(candidate, cohort_profiles)
    else:
        show_missing("reports/final_validation/cluster_cohort_profiles.csv")

    st.info(
        "Sector comparisons are based on the organisation-industry cohort represented in the source data. "
        "The cohort is balanced by industry in the supplied sample; these percentages should not be "
        "interpreted as real-world industry prevalence. Counts can differ between posture and compliance "
        "tables because critical DNS-error domains are excluded from the compliance baseline."
    )


def add_styles() -> None:
    st.markdown(
        """
        <style>
          /* Streamlit's menu controls Light / Dark / System. These tokens follow
             the active data-theme attribute instead of forcing a light UI. */
          :root {
            color-scheme: light;
            --sms-bg: #F5F7FB;
            --sms-surface: #FFFFFF;
            --sms-surface-soft: #F8FAFD;
            --sms-ink: #172B4D;
            --sms-text: #40516A;
            --sms-muted: #65758B;
            --sms-subtle: #718097;
            --sms-border: #E3EAF3;
            --sms-sidebar-bg: #F0F4FB;
            --sms-sidebar-hover: #E9EFF9;
            --sms-sidebar-active: #E7EEFF;
            --sms-sidebar-active-border: #D5E1FF;
            --sms-blue: #315EFB;
            --sms-blue-soft: #5977B5;
            --sms-hero-start: #EAF0FF;
            --sms-hero-mid: #F6F8FF;
            --sms-hero-end: #E8F7F7;
            --sms-card-shadow: 0 4px 14px rgba(28,48,83,.045);
            --sms-hero-shadow: 0 8px 26px rgba(33,57,99,.055);
            --sms-focus: rgba(49,94,251,.18);
          }
          html[data-theme="dark"], body[data-theme="dark"] {
            color-scheme: dark;
            --sms-bg: #0E131B;
            --sms-surface: #171F2B;
            --sms-surface-soft: #1D2735;
            --sms-ink: #E8EEF8;
            --sms-text: #CBD5E3;
            --sms-muted: #A7B4C7;
            --sms-subtle: #9AA9BD;
            --sms-border: #303D4F;
            --sms-sidebar-bg: #121A25;
            --sms-sidebar-hover: #202C3B;
            --sms-sidebar-active: #233653;
            --sms-sidebar-active-border: #395B91;
            --sms-blue: #9CB7FF;
            --sms-blue-soft: #A9BFFF;
            --sms-hero-start: #1B2A43;
            --sms-hero-mid: #1B2535;
            --sms-hero-end: #183333;
            --sms-card-shadow: 0 5px 18px rgba(0,0,0,.20);
            --sms-hero-shadow: 0 9px 28px rgba(0,0,0,.23);
            --sms-focus: rgba(130,164,255,.22);
          }

          html, body, .stApp,
          [data-testid="stAppViewContainer"],
          [data-testid="stMain"] {
            background: var(--sms-bg) !important;
            color: var(--sms-ink) !important;
          }
          .block-container {
            padding-top: 1.65rem; padding-bottom: 2.2rem;
            max-width: 1500px;
          }
          [data-testid="stHeader"] {
            background: color-mix(in srgb, var(--sms-bg) 88%, transparent) !important;
          }

          /* Sidebar and page navigation */
          [data-testid="stSidebar"] {
            background: linear-gradient(180deg, var(--sms-sidebar-bg) 0%, var(--sms-bg) 100%) !important;
            border-right: 1px solid var(--sms-border);
          }
          [data-testid="stSidebar"] .block-container { padding: 1.35rem 1rem 1.4rem; }
          .sidebar-brand {
            display: flex; align-items: center; gap: 11px;
            padding: 13px 12px 16px; margin-bottom: 13px;
            border-bottom: 1px solid var(--sms-border);
          }
          .sidebar-brand-icon {
            width: 40px; height: 40px; display: grid; place-items: center;
            border-radius: 13px; background: linear-gradient(145deg,#315EFB,#6A8BFF);
            color: #fff; font-size: 21px; box-shadow: 0 5px 14px rgba(49,94,251,.20);
          }
          .sidebar-brand-name { font-size: 17px; line-height: 1.1; font-weight: 800; color: var(--sms-ink); }
          .sidebar-brand-sub { font-size: 10px; letter-spacing: 1.1px; color: var(--sms-subtle); margin-top: 5px; font-weight: 700; }
          [data-testid="stSidebar"] [data-testid="stRadio"] > label { display: none; }
          [data-testid="stSidebar"] div[role="radiogroup"] { gap: 6px; }
          [data-testid="stSidebar"] div[role="radiogroup"] label {
            border: 1px solid transparent; border-radius: 11px;
            padding: 9px 11px; margin: 0; transition: all .15s ease;
          }
          [data-testid="stSidebar"] div[role="radiogroup"] label:hover {
            background: var(--sms-sidebar-hover); border-color: var(--sms-border);
          }
          [data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
            background: var(--sms-sidebar-active); border-color: var(--sms-sidebar-active-border);
          }
          [data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {
            color: var(--sms-blue); font-weight: 750;
          }
          [data-testid="stSidebar"] div[role="radiogroup"] label p {
            font-size: 13px; font-weight: 600; color: var(--sms-text);
          }

          /* Headings and body copy */
          .section-heading { margin: 4px 0 23px; padding: 0 0 17px; border-bottom: 1px solid var(--sms-border); }
          .section-kicker { font-size: 10px; font-weight: 800; letter-spacing: 1.55px; color: var(--sms-blue-soft); margin-bottom: 7px; }
          .section-heading h1 { margin: 0; padding: 0; color: var(--sms-ink); font-size: 30px; line-height: 1.18; font-weight: 800; letter-spacing: -.55px; }
          .section-subtitle { color: var(--sms-muted); font-size: 13.5px; line-height: 1.55; margin: 8px 0 0; max-width: 950px; }
          h1, h2, h3, h4 { color: var(--sms-ink); letter-spacing: -.2px; }
          h4 { font-size: 16px; font-weight: 750; margin-top: 1.25rem; }
          p, li, label { color: var(--sms-text); }
          [data-testid="stCaptionContainer"] p { color: var(--sms-subtle); font-size: 11.5px; }

          /* Overview hero */
          .hero {
            position: relative; overflow: hidden;
            background: linear-gradient(118deg, var(--sms-hero-start) 0%, var(--sms-hero-mid) 53%, var(--sms-hero-end) 100%);
            border: 1px solid var(--sms-border); border-radius: 20px;
            padding: 31px 34px; margin-bottom: 26px;
            box-shadow: var(--sms-hero-shadow);
          }
          .hero:after {
            content: ""; position: absolute; width: 235px; height: 235px;
            right: -75px; top: -105px; border-radius: 50%;
            background: rgba(105,143,255,.10);
          }
          .hero-kicker { font-size: 10px; letter-spacing: 1.8px; font-weight: 800; color: var(--sms-blue-soft); }
          .hero-title { font-size: 37px; line-height: 1.18; font-weight: 850; color: var(--sms-ink); margin-top: 8px; letter-spacing: -.8px; }
          .hero-subtitle { font-size: 16px; font-weight: 700; color: var(--sms-text); margin-top: 7px; }
          .hero-description { font-size: 13.5px; line-height: 1.65; color: var(--sms-muted); max-width: 850px; margin-top: 14px; }

          /* Metrics, Plotly containers and data tables */
          [data-testid="stMetric"] {
            background: var(--sms-surface); border: 1px solid var(--sms-border); border-radius: 15px;
            padding: 16px 17px; min-height: 108px; box-shadow: var(--sms-card-shadow);
          }
          [data-testid="stMetricLabel"] p { color: var(--sms-muted); font-size: 11.5px; font-weight: 650; }
          [data-testid="stMetricValue"] { color: var(--sms-ink); font-weight: 800; }
          [data-testid="stPlotlyChart"] {
            background: var(--sms-surface); border: 1px solid var(--sms-border); border-radius: 15px;
            padding: 8px 8px 2px; box-shadow: var(--sms-card-shadow);
          }
          [data-testid="stDataFrame"] {
            border: 1px solid var(--sms-border); border-radius: 13px; overflow: hidden;
            background: var(--sms-surface);
          }
          .objective-card {
            background: var(--sms-surface); border: 1px solid var(--sms-border); border-radius: 15px;
            padding: 19px 19px; min-height: 120px; color: var(--sms-muted);
            font-size: 13px; line-height: 1.55; box-shadow: var(--sms-card-shadow);
          }
          .objective-heading { font-weight: 800; color: var(--sms-ink); margin-bottom: 8px; font-size: 13.5px; }
          [data-testid="stTabs"] button { font-weight: 650; color: var(--sms-muted); }
          [data-testid="stTabs"] button[aria-selected="true"] { color: var(--sms-blue); }
          [data-testid="stAlert"] { border-radius: 12px; }
          hr { border-color: var(--sms-border); }
          .app-footer {
            display: flex; justify-content: space-between; gap: 12px; flex-wrap: wrap;
            color: var(--sms-subtle); font-size: 10.5px; padding: 10px 2px 0;
          }
          .app-footer strong { color: var(--sms-muted); font-weight: 750; }
          footer { visibility: hidden; }
          @media (max-width: 700px) {
            .block-container { padding-top: 1rem; }
            .hero { padding: 23px 21px; }
            .hero-title { font-size: 29px; }
            .section-heading h1 { font-size: 25px; }
          }
        </style>
        """,
        unsafe_allow_html=True,
    )

def main() -> None:
    add_styles()
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
              <div class="sidebar-brand-icon">🛡</div>
              <div>
                <div class="sidebar-brand-name">SecureMailScope</div>
                <div class="sidebar-brand-sub">EMAIL SECURITY ANALYSIS</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        page = st.radio("Project sections", PAGES, label_visibility="collapsed")
        st.divider()
        st.caption("Saved analysis · Read only")

    if page == "Overview":
        page_overview()
    elif page == "Dataset & Security Posture":
        page_dataset()
    elif page == "Clustering & Group Profiles":
        page_clustering()
    elif page == "Validation & Compliance":
        page_validation()
    elif page == "Sector Dashboard":
        page_sector()

    st.markdown(
        """
        <div class="app-footer">
          <span><strong>SecureMailScope</strong> · Email security posture analysis</span>
          <span>Research aid only · Not a security certification or malicious-domain detector</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
