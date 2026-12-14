"""Module D: Chemical Composition Analyzer for STEELWISE AI."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from core.data_loader import COMPOSITION_FEATURES, ELEMENT_INFO
from ui.styles import apply_steel_theme, render_hero


def render_analyzer_page(df: pd.DataFrame) -> None:
    """Render Module D: Chemical Composition Analyzer."""
    render_hero(
        title="Chemical Composition & Metallurgical Analyzer",
        subtitle=(
            "Analyze all 13 alloying elements across 312 steels: elemental distributions, "
            "Pearson/Spearman correlation heatmaps, composition-vs-strength trends, and strengthening physics."
        ),
        badge_text="13 Elements (wt.%) • Interactive Statistical & Metallurgical Diagnostics",
    )

    # Element summary table
    summary_rows = []
    for el in COMPOSITION_FEATURES:
        info = ELEMENT_INFO[el]
        summary_rows.append(
            {
                "Element": f"{info['symbol']} ({info['name']})",
                "Min (wt.%)": round(float(df[el].min()), 3),
                "Median (wt.%)": round(float(df[el].median()), 3),
                "Mean (wt.%)": round(float(df[el].mean()), 3),
                "Max (wt.%)": round(float(df[el].max()), 3),
                "Std Dev": round(float(df[el].std()), 3),
                "Corr vs UTS (r)": round(float(df[el].corr(df["tensile strength"])), 3),
                "Primary Metallurgical Role": info["role"],
            }
        )
    st.dataframe(pd.DataFrame(summary_rows), width="stretch", height=290)

    st.markdown("---")
    c_sel1, c_sel2, c_sel3 = st.columns([1.2, 1.0, 1.0])
    with c_sel1:
        selected_el = st.selectbox(
            "Select Alloying Element to Analyze",
            COMPOSITION_FEATURES,
            format_func=lambda e: f"{ELEMENT_INFO[e]['symbol']} — {ELEMENT_INFO[e]['name']} ({e.upper()})",
            key="analyzer_element",
        )
    with c_sel2:
        target_prop = st.selectbox(
            "Mechanical Property Y-Axis",
            ["tensile strength", "yield strength", "elongation"],
            format_func=lambda p: {
                "tensile strength": "Ultimate Tensile Strength (MPa)",
                "yield strength": "Yield Strength (MPa)",
                "elongation": "Elongation (%)",
            }[p],
            key="analyzer_prop",
        )
    with c_sel3:
        corr_method = st.radio(
            "Heatmap Correlation Method",
            ["pearson", "spearman"],
            horizontal=True,
            key="analyzer_corr_method",
        )

    el_info = ELEMENT_INFO[selected_el]
    st.markdown(
        f"""
        <div class="steel-card">
            <h4 style="margin-bottom:0.3rem;">{el_info['symbol']} — {el_info['name']} ({el_info['role']})</h4>
            <p style="margin-bottom:0; color:#CBD5E1; font-size:0.92rem;">{el_info['detail']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_dist, col_scat = st.columns(2)
    with col_dist:
        fig_hist = px.histogram(
            df,
            x=selected_el,
            nbins=28,
            marginal="box",
            color_discrete_sequence=["#38BDF8"],
            labels={selected_el: f"{el_info['symbol']} Content (wt.%)"},
        )
        apply_steel_theme(
            fig_hist,
            title=f"{el_info['name']} ({el_info['symbol']}) Distribution Across 312 Steels",
            height=400,
        )
        st.plotly_chart(fig_hist, width="stretch")

    with col_scat:
        plot_df = df.dropna(subset=[target_prop]).copy()
        fig_scat = px.scatter(
            plot_df,
            x=selected_el,
            y=target_prop,
            color="alloy_family",
            hover_data=["record_id", "c", "cr", "ni", "co", "mo"],
            labels={
                selected_el: f"{el_info['symbol']} Content (wt.%)",
                target_prop: target_prop.title() + (" (%)" if target_prop == "elongation" else " (MPa)"),
            },
        )
        apply_steel_theme(
            fig_scat,
            title=f"{el_info['symbol']} (wt.%) vs. {target_prop.title()}",
            height=400,
        )
        fig_scat.update_layout(legend=dict(orientation="h", yanchor="bottom", y=-0.45, x=0))
        st.plotly_chart(fig_scat, width="stretch")

    st.subheader(f"All-Element & Mechanical Property Correlation Heatmap ({corr_method.title()})")
    corr_cols = COMPOSITION_FEATURES + ["yield strength", "tensile strength", "elongation"]
    corr_matrix = df[corr_cols].corr(method=corr_method).round(2)
    fig_heat = px.imshow(
        corr_matrix,
        text_auto=True,
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
    )
    apply_steel_theme(fig_heat, title=f"{corr_method.title()} Correlation Matrix (Composition & Mechanical Properties)", height=560)
    st.plotly_chart(fig_heat, width="stretch")
