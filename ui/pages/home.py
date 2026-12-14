"""Module A: Home Dashboard for STEELWISE AI."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from core.data_loader import FIGSHARE_METADATA
from core.predictor import load_ml_artifacts
from core.reference_grades import VERIFIED_REFERENCE_GRADES
from ui.styles import apply_steel_theme, render_hero, render_kpi_card


def render_home_page(df, navigate_cb) -> None:
    """Render Module A: Home Dashboard."""
    artifacts = load_ml_artifacts()
    report = artifacts["report"]
    best_name = report["best_model_name"]
    best_metrics = report["models"][best_name]

    render_hero(
        title="STEELWISE AI — Metallurgical Intelligence & Application Platform",
        subtitle=(
            "AI-powered steel composition analysis, Ultimate Tensile Strength (UTS) prediction, "
            "multi-property alloy comparison, and Smart Industrial Application Recommendation built on "
            "verified experimental materials science data."
        ),
        badge_text="Materials Informatics • Scikit-Learn + Plotly • Figshare DOI 10.6084/m9.figshare.7250453",
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Dataset Records",
            f"{len(df)} Steels",
            f"13 composition features ({FIGSHARE_METADATA['composition_unit']})",
        )
    with c2:
        render_kpi_card(
            "UTS Range (Verified)",
            f"{df['tensile strength'].min():.0f}–{df['tensile strength'].max():.0f} MPa",
            f"Mean {df['tensile strength'].mean():.1f} MPa • YS min {df['yield strength'].min():.0f} MPa",
        )
    with c3:
        render_kpi_card(
            f"Best Model ({best_name})",
            f"R² = {best_metrics['test_r2']:.3f}",
            f"CV R² = {best_metrics['cv_r2_mean']:.3f} • Test MAE = {best_metrics['test_mae']:.1f} MPa",
        )
    with c4:
        render_kpi_card(
            "Verified Reference Grades",
            f"{len(VERIFIED_REFERENCE_GRADES)} Standards",
            "ASM / ASTM benchmarked separately from unlabeled dataset rows",
        )

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    # Dataset scientific documentation banner
    with st.expander("Verified Figshare Dataset Documentation & Scientific Scope", expanded=False):
        col_doc1, col_doc2 = st.columns(2)
        with col_doc1:
            st.markdown(
                f"""
                - **Title:** {FIGSHARE_METADATA['title']}
                - **DOI:** [{FIGSHARE_METADATA['doi']}]({FIGSHARE_METADATA['doi_url']})
                - **Origin:** {FIGSHARE_METADATA['origin']}
                - **Records / Columns:** {FIGSHARE_METADATA['n_records']} records × {FIGSHARE_METADATA['n_columns']} columns
                """
            )
        with col_doc2:
            st.markdown(
                f"""
                - **Composition Features (13):** `c, mn, si, cr, ni, mo, v, n, nb, co, w, al, ti` in **{FIGSHARE_METADATA['composition_unit']}**
                - **Mechanical Properties:** Yield Strength & Tensile Strength in **{FIGSHARE_METADATA['strength_unit']}**; Elongation in **{FIGSHARE_METADATA['elongation_unit']}** (9 missing values)
                - **Formula Column:** {FIGSHARE_METADATA['formula_meaning']}
                """
            )
        st.info(FIGSHARE_METADATA["material_conditions"])

    # Quick Module Navigation Grid
    st.subheader("Platform Modules — Quick Navigation")
    nav_items = [
        ("Steel Grade Explorer", "Browse 312 experimental records & verified AISI/ASTM reference grades.", "Steel Grade Explorer"),
        ("AI Tensile Strength Predictor", "Predict UTS (MPa) from 13 alloying elements with OOD & neighbor checks.", "AI Tensile Strength Predictor"),
        ("Chemical Composition Analyzer", "Explore element distributions, heatmaps, and metallurgical effects.", "Chemical Composition Analyzer"),
        ("Steel Grade Comparison", "Compare multiple dataset records & commercial grades side by side.", "Steel Grade Comparison"),
        ("Composition Impact Simulator", "Simulate element adjustments & inspect ML sensitivity curves.", "Composition Impact Simulator"),
        ("Smart Industrial Recommender", "Mandatory multi-property industrial sector fit & service limitations.", "Smart Industrial Application Recommender"),
        ("Model Performance", "Inspect R², MAE, RMSE, 5-fold CV, residuals & feature importance.", "Model Performance"),
    ]
    row1 = st.columns(4)
    row2 = st.columns(3)
    for col, (label, desc, target) in zip(row1 + row2, nav_items):
        with col:
            st.markdown(
                f"""
                <div class="steel-card" style="min-height:110px;">
                    <div style="font-weight:700; color:#F8FAFC; margin-bottom:0.3rem;">{label}</div>
                    <div style="font-size:0.83rem; color:#94A3B8;">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button(f"Open {label}", key=f"home_nav_{target}", width="stretch"):
                navigate_cb(target)

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

    # Engineering-themed visualizations
    v1, v2 = st.columns([1.35, 1.0])
    with v1:
        plot_df = df.dropna(subset=["elongation"]).copy()
        fig_ashby = px.scatter(
            plot_df,
            x="elongation",
            y="tensile strength",
            color="alloy_family",
            size="yield strength",
            hover_data=["record_id", "c", "cr", "ni", "co", "mo", "yield strength"],
            labels={
                "elongation": "Elongation at Fracture (%)",
                "tensile strength": "Ultimate Tensile Strength (MPa)",
                "alloy_family": "Composition Family",
            },
        )
        apply_steel_theme(
            fig_ashby,
            title="Strength–Ductility Ashby Map (303 Records with Reported Elongation)",
            height=430,
        )
        fig_ashby.update_layout(legend=dict(orientation="h", yanchor="bottom", y=-0.42, x=0))
        st.plotly_chart(fig_ashby, width="stretch")

    with v2:
        fam_counts = df["alloy_family"].value_counts().reset_index()
        fam_counts.columns = ["Composition Family", "Count"]
        fam_counts["Short Label"] = fam_counts["Composition Family"].str.replace(
            " (Composition-Based)", "", regex=False
        )
        fig_fam = px.bar(
            fam_counts,
            x="Count",
            y="Short Label",
            orientation="h",
            color="Count",
            color_continuous_scale="Blues",
            text="Count",
        )
        apply_steel_theme(fig_fam, title="Dataset Breakdown by Alloy Chemistry", height=430)
        fig_fam.update_layout(coloraxis_showscale=False, yaxis={"categoryorder": "total ascending", "title": ""})
        st.plotly_chart(fig_fam, width="stretch")
