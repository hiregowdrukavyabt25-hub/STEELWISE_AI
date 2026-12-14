"""Module G: Smart Industrial Application Recommender (Mandatory Core Feature) for STEELWISE AI."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from core.data_loader import COMPOSITION_FEATURES
from core.predictor import predict_tensile_strength
from core.recommender import SECTORS, assess_material_applications
from core.reference_grades import VERIFIED_REFERENCE_GRADES
from ui.styles import apply_steel_theme, render_hero, render_kpi_card


def render_recommender_page(df: pd.DataFrame) -> None:
    """Render Module G: Smart Industrial Application Recommender."""
    render_hero(
        title="Smart Industrial Application Recommender",
        subtitle=(
            "Multi-property metallurgical decision engine evaluating Yield Strength, UTS, Ductility (% Elongation), "
            "Cr/Mo corrosion passivity, Carbon weldability, and alloy economics across 7 industrial sectors."
        ),
        badge_text="Core Engineering Module • Multi-Property Assessment (Never UTS Alone)",
    )

    source_mode = st.radio(
        "Select Material Source to Evaluate",
        [
            "Verified Commercial Steel Grade (ASM / ASTM Reference)",
            "Experimental Dataset Record (Composition-Based Material Record)",
            "Custom / Predicted Composition Profile",
        ],
        horizontal=True,
        key="rec_source_mode",
    )

    if source_mode.startswith("Verified"):
        grade_name = st.selectbox(
            "Select Verified Commercial Grade",
            [g["grade_name"] for g in VERIFIED_REFERENCE_GRADES],
            key="rec_verified_select",
        )
        g = next(item for item in VERIFIED_REFERENCE_GRADES if item["grade_name"] == grade_name)
        report = assess_material_applications(
            composition=g["composition"],
            tensile_strength_mpa=g["tensile_strength_mpa"],
            yield_strength_mpa=g["yield_strength_mpa"],
            elongation_pct=g["elongation_pct"],
            material_label=g["grade_name"],
            is_verified_grade=True,
            verified_notes=g,
        )
        comp_display = g["composition"]
        extra_note = f"**Standard:** {g['standard']} | **Condition:** {g['condition']} | **Source:** {g['source']}"

    elif source_mode.startswith("Experimental"):
        rec_id = st.selectbox(
            "Select Dataset Record (`SW-001`–`SW-312`)",
            df["record_id"].tolist(),
            key="rec_dataset_select",
        )
        row = df[df["record_id"] == rec_id].iloc[0]
        comp_display = {el: float(row[el]) for el in COMPOSITION_FEATURES}
        el_val = float(row["elongation"]) if pd.notna(row["elongation"]) else None
        report = assess_material_applications(
            composition=comp_display,
            tensile_strength_mpa=float(row["tensile strength"]),
            yield_strength_mpa=float(row["yield strength"]),
            elongation_pct=el_val,
            material_label=f"Dataset Record {rec_id}",
            is_verified_grade=False,
        )
        extra_note = (
            f"**Formula:** `{row['formula']}` | **Verification Notice:** Composition-based dataset record — "
            "no standardized AISI grade identity is assigned."
        )
    else:
        st.markdown("**Enter or Adjust Custom Composition & Optional Known Ductility/Yield**")
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            c_val = st.number_input("C (wt.%)", 0.0, 2.0, 0.20, 0.01, key="rec_c")
            cr_val = st.number_input("Cr (wt.%)", 0.0, 25.0, 14.0, 0.2, key="rec_cr")
        with c2:
            ni_val = st.number_input("Ni (wt.%)", 0.0, 25.0, 6.0, 0.2, key="rec_ni")
            mo_val = st.number_input("Mo (wt.%)", 0.0, 12.0, 2.0, 0.1, key="rec_mo")
        with c3:
            co_val = st.number_input("Co (wt.%)", 0.0, 22.0, 0.0, 0.2, key="rec_co")
            mn_val = st.number_input("Mn (wt.%)", 0.0, 5.0, 0.5, 0.05, key="rec_mn")
        with c4:
            si_val = st.number_input("Si (wt.%)", 0.0, 5.0, 0.3, 0.05, key="rec_si")
            ti_val = st.number_input("Ti (wt.%)", 0.0, 3.0, 0.2, 0.05, key="rec_ti")
        with c5:
            al_val = st.number_input("Al (wt.%)", 0.0, 2.5, 0.1, 0.05, key="rec_al")
            el_assumed = st.number_input("Target/Known Elongation (%)", 1.0, 50.0, 12.0, 0.5, key="rec_el")

        comp_display = {
            "c": c_val,
            "mn": mn_val,
            "si": si_val,
            "cr": cr_val,
            "ni": ni_val,
            "mo": mo_val,
            "v": 0.0,
            "n": 0.0,
            "nb": 0.0,
            "co": co_val,
            "w": 0.0,
            "al": al_val,
            "ti": ti_val,
        }
        pred_uts = predict_tensile_strength(comp_display)["predicted_uts_mpa"]
        report = assess_material_applications(
            composition=comp_display,
            tensile_strength_mpa=pred_uts,
            yield_strength_mpa=None,
            elongation_pct=el_assumed,
            material_label="Custom / ML-Predicted Composition",
            is_verified_grade=False,
        )
        extra_note = (
            f"**ML-Predicted UTS:** {pred_uts:.1f} MPa (using best validated model) | "
            "Yield Strength not directly measured; user-supplied elongation used for multi-property screening."
        )

    # Display Material Identity & Multi-Property Header
    badge_cls = "badge-verified" if source_mode.startswith("Verified") else "badge-record"
    st.markdown(
        f"""
        <div class="steel-card">
            <span class="badge {badge_cls}">{report['verification_status']}</span>
            <h3 style="margin-top:0.45rem; margin-bottom:0.25rem;">{report['material_label']} — {report['metallurgical_family']}</h3>
            <p style="font-size:0.9rem; color:#CBD5E1; margin-bottom:0.25rem;">{report['summary']}</p>
            <p style="font-size:0.83rem; color:#94A3B8; margin-bottom:0;">{extra_note}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    props = report["properties"]
    ind = report["indicators"]
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card(
            "Ultimate Tensile Strength",
            f"{props['tensile_strength_mpa']:.1f} MPa",
            f"YS: {props['yield_strength_mpa']:.1f} MPa" if props["yield_strength_mpa"] else "YS: Not measured",
        )
    with m2:
        render_kpi_card(
            "Ductility (Elongation)",
            f"{props['elongation_pct']:.1f}%" if props["elongation_pct"] is not None else "Missing",
            f"YS/UTS Ratio: {ind['ys_uts_ratio']}" if ind["ys_uts_ratio"] else "Ratio unavailable",
        )
    with m3:
        render_kpi_card(
            "Corrosion Passivity (Cr / PREN)",
            f"Cr = {comp_display['cr']:.2f} wt.%",
            f"PREN ~ {ind['pren']}" if ind["pren"] is not None else "Non-stainless (Cr < 10.5 wt.%)",
        )
    with m4:
        render_kpi_card(
            "Weldability Indicator",
            f"C = {comp_display['c']:.2f} wt.%",
            f"IIW CEq ~ {ind['ceq_iiw']:.2f} (qualitative hardenability)",
        )

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)

    # Sector Score Chart + Detailed Cards
    sec_df = pd.DataFrame(
        [
            {
                "Industrial Sector": a.sector,
                "Engineering Fit Score": a.score,
                "Suitability": a.suitability,
            }
            for a in report["assessments"]
        ]
    )
    fig_sec = px.bar(
        sec_df,
        x="Engineering Fit Score",
        y="Industrial Sector",
        orientation="h",
        color="Suitability",
        text="Engineering Fit Score",
        color_discrete_map={
            "Highly Suitable": "#10B981",
            "Conditionally Suitable": "#F59E0B",
            "Limited / Not Recommended": "#F87171",
        },
    )
    apply_steel_theme(fig_sec, title="Multi-Property Industrial Sector Suitability Ranking", height=360)
    fig_sec.update_layout(yaxis={"categoryorder": "total ascending", "title": ""}, xaxis_range=[0, 108])
    st.plotly_chart(fig_sec, width="stretch")

    st.subheader("Detailed Sector-by-Sector Engineering Rationale & Limitations")
    for a in report["assessments"]:
        b_cls = (
            "badge-verified"
            if a.suitability == "Highly Suitable"
            else ("badge-warn" if a.suitability == "Conditionally Suitable" else "badge-danger")
        )
        st.markdown(
            f"""
            <div class="sector-card">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.4rem;">
                    <strong style="font-size:1.02rem;">{a.sector}</strong>
                    <span class="badge {b_cls}">{a.suitability} • Fit Score: {a.score}/100</span>
                </div>
                <div style="font-size:0.88rem; color:#E2E8F0; margin-top:0.45rem;">
                    <strong>Why Suitable / Evaluation:</strong> {a.rationale}
                </div>
                <div style="font-size:0.85rem; color:#94A3B8; margin-top:0.25rem;">
                    <strong>Representative Components:</strong> {a.example_components}
                </div>
                <div style="font-size:0.85rem; color:#FBBF24; margin-top:0.25rem;">
                    <strong>Engineering Limitations & Caveats:</strong> {a.limitations}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Quick Batch Lookup Table across all verified commercial grades
    with st.expander("Quick Matrix: Top Recommended Sectors for All Verified Commercial Grades", expanded=False):
        rows = []
        for g in VERIFIED_REFERENCE_GRADES:
            rep = assess_material_applications(
                composition=g["composition"],
                tensile_strength_mpa=g["tensile_strength_mpa"],
                yield_strength_mpa=g["yield_strength_mpa"],
                elongation_pct=g["elongation_pct"],
                material_label=g["grade_name"],
                is_verified_grade=True,
                verified_notes=g,
            )
            top_two = [a.sector for a in rep["assessments"][:2]]
            rows.append(
                {
                    "Verified Grade": g["grade_name"],
                    "Standard": g["standard"],
                    "YS (MPa)": g["yield_strength_mpa"],
                    "UTS (MPa)": g["tensile_strength_mpa"],
                    "El (%)": g["elongation_pct"],
                    "Top Recommended Sectors": " | ".join(top_two),
                    "Key Limitation": g["limitations"],
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch")
