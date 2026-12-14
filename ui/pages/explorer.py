"""Module B: Steel Grade Explorer for STEELWISE AI."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from core.data_loader import COMPOSITION_FEATURES
from core.recommender import assess_material_applications
from core.reference_grades import VERIFIED_REFERENCE_GRADES, get_reference_grades_df
from ui.styles import apply_steel_theme, render_hero


def render_explorer_page(df: pd.DataFrame) -> None:
    """Render Module B: Steel Grade Explorer."""
    render_hero(
        title="Steel Grade & Material Record Explorer",
        subtitle=(
            "Search and inspect all 312 experimental alloy records from steel_strength.csv alongside "
            "a strictly separated library of verified commercial AISI/ASTM steel grades."
        ),
        badge_text="Scientific Integrity: Unlabeled Dataset Records ≠ Standardized AISI Grades",
    )

    tab_dataset, tab_verified = st.tabs(
        [
            "Experimental Dataset Records (312 Composition-Based Steels)",
            "Verified Commercial Steel Grade Reference Library (ASM / ASTM)",
        ]
    )

    with tab_dataset:
        st.markdown(
            """
            <div class="disclaimer-box">
            <strong>Identity Notice:</strong> The <code>steel_strength.csv</code> dataset does not contain standardized
            AISI/SAE grade labels. Records below are identified strictly by Record ID (<code>SW-001</code>–<code>SW-312</code>),
            atomic formula, and composition-based metallurgical family.
            </div>
            """,
            unsafe_allow_html=True,
        )

        f1, f2, f3, f4 = st.columns([1.2, 1.4, 1.0, 1.0])
        with f1:
            query = st.text_input("Search Record ID or Formula", placeholder="e.g. SW-001 or Cr0.147")
        with f2:
            families = ["All Families"] + sorted(df["alloy_family"].unique().tolist())
            selected_fam = st.selectbox("Composition-Based Family", families)
        with f3:
            uts_min, uts_max = st.slider(
                "UTS Range (MPa)",
                min_value=int(df["tensile strength"].min()),
                max_value=int(df["tensile strength"].max()) + 1,
                value=(int(df["tensile strength"].min()), int(df["tensile strength"].max()) + 1),
            )
        with f4:
            cr_min = st.number_input("Min Cr (wt.%)", min_value=0.0, max_value=20.0, value=0.0, step=0.5)

        filtered = df[
            (df["tensile strength"] >= uts_min)
            & (df["tensile strength"] <= uts_max)
            & (df["cr"] >= cr_min)
        ].copy()
        if selected_fam != "All Families":
            filtered = filtered[filtered["alloy_family"] == selected_fam]
        if query.strip():
            q = query.strip().lower()
            filtered = filtered[
                filtered["record_id"].str.lower().str.contains(q)
                | filtered["formula"].str.lower().str.contains(q)
            ]

        st.caption(f"Showing **{len(filtered)}** of {len(df)} dataset records.")
        display_cols = [
            "record_id",
            "alloy_family",
            "c",
            "cr",
            "ni",
            "mo",
            "co",
            "al",
            "ti",
            "yield strength",
            "tensile strength",
            "elongation",
        ]
        st.dataframe(filtered[display_cols], width="stretch", height=300)

        if len(filtered) > 0:
            st.markdown("---")
            st.subheader("Inspect Record & Property-Driven Industrial Applications")
            rec_id = st.selectbox(
                "Select a Dataset Record to Inspect",
                filtered["record_id"].tolist(),
                key="explorer_selected_record",
            )
            row = df[df["record_id"] == rec_id].iloc[0]

            c_left, c_right = st.columns([1.1, 1.3])
            with c_left:
                st.markdown(
                    f"""
                    <div class="steel-card">
                        <span class="badge badge-record">Composition-Based Material Record</span>
                        <h3 style="margin-top:0.5rem;">{row['record_id']} — {row['alloy_family']}</h3>
                        <p class="mono" style="font-size:0.78rem; color:#94A3B8; word-break:break-all;">
                            Formula: {row['formula']}
                        </p>
                        <p style="margin-bottom:0.2rem;">
                            <strong>Yield Strength:</strong> {row['yield strength']:.1f} MPa &nbsp;|&nbsp;
                            <strong>UTS:</strong> {row['tensile strength']:.1f} MPa &nbsp;|&nbsp;
                            <strong>Elongation:</strong> {f"{row['elongation']:.1f}%" if pd.notna(row['elongation']) else "Missing"}
                        </p>
                        <p style="font-size:0.85rem; color:#CBD5E1; margin-bottom:0;">
                            Fe Balance: ~{row['fe_balance_wt_pct']:.2f} wt.% &nbsp;|&nbsp; YS/UTS Ratio: {row['ys_uts_ratio']:.3f}
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                comp_df = pd.DataFrame(
                    {
                        "Element": [el.upper() for el in COMPOSITION_FEATURES],
                        "wt.%": [float(row[el]) for el in COMPOSITION_FEATURES],
                    }
                )
                fig_bar = px.bar(
                    comp_df[comp_df["wt.%"] > 0],
                    x="Element",
                    y="wt.%",
                    color="wt.%",
                    color_continuous_scale="Tealgrn",
                    text_auto=".2f",
                )
                apply_steel_theme(fig_bar, title=f"{rec_id} Non-Zero Alloying Elements (wt.%)", height=300)
                fig_bar.update_layout(coloraxis_showscale=False)
                st.plotly_chart(fig_bar, width="stretch")

            with c_right:
                comp_dict = {el: float(row[el]) for el in COMPOSITION_FEATURES}
                el_val = float(row["elongation"]) if pd.notna(row["elongation"]) else None
                rec_report = assess_material_applications(
                    composition=comp_dict,
                    tensile_strength_mpa=float(row["tensile strength"]),
                    yield_strength_mpa=float(row["yield strength"]),
                    elongation_pct=el_val,
                    material_label=f"Dataset Record {rec_id}",
                    is_verified_grade=False,
                )
                st.markdown("**Smart Industrial Application Assessment (Multi-Property)**")
                for sec in rec_report["assessments"][:4]:
                    badge_cls = (
                        "badge-verified"
                        if sec.suitability == "Highly Suitable"
                        else ("badge-warn" if sec.suitability == "Conditionally Suitable" else "badge-danger")
                    )
                    st.markdown(
                        f"""
                        <div class="sector-card">
                            <div style="display:flex; justify-content:space-between; align-items:center;">
                                <strong>{sec.sector}</strong>
                                <span class="badge {badge_cls}">{sec.suitability} ({sec.score}/100)</span>
                            </div>
                            <div style="font-size:0.84rem; color:#CBD5E1; margin-top:0.35rem;">{sec.rationale}</div>
                            <div style="font-size:0.80rem; color:#FBBF24; margin-top:0.25rem;">
                                <em>Limitations:</em> {sec.limitations}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    with tab_verified:
        st.markdown(
            """
            <div class="steel-card">
                <span class="badge badge-verified">Verified Commercial Reference Grades</span>
                <p style="margin-top:0.45rem; margin-bottom:0; color:#CBD5E1; font-size:0.9rem;">
                    Documented nominal compositions and mechanical properties from ASM Metals Handbook, ASTM, and MIL-HDBK standards.
                    These serve as verified engineering benchmarks and are never conflated with unlabeled records in <code>steel_strength.csv</code>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        ref_df = get_reference_grades_df()
        st.dataframe(
            ref_df[
                [
                    "grade_name",
                    "standard",
                    "category",
                    "condition",
                    "c",
                    "cr",
                    "ni",
                    "mo",
                    "co",
                    "yield strength",
                    "tensile strength",
                    "elongation",
                ]
            ],
            width="stretch",
        )

        selected_grade_name = st.selectbox(
            "Inspect Verified Commercial Grade Details & Applications",
            [g["grade_name"] for g in VERIFIED_REFERENCE_GRADES],
            key="explorer_verified_grade",
        )
        grade_obj = next(g for g in VERIFIED_REFERENCE_GRADES if g["grade_name"] == selected_grade_name)

        g_c1, g_c2 = st.columns([1.0, 1.2])
        with g_c1:
            st.markdown(
                f"""
                <div class="steel-card">
                    <span class="badge badge-verified">Verified Standard Grade</span>
                    <h3 style="margin-top:0.4rem;">{grade_obj['grade_name']}</h3>
                    <p style="font-size:0.86rem; color:#94A3B8;">
                        <strong>Standard:</strong> {grade_obj['standard']}<br/>
                        <strong>Condition:</strong> {grade_obj['condition']}<br/>
                        <strong>Nominal Spec:</strong> {grade_obj['composition_range_note']}<br/>
                        <strong>Reference:</strong> {grade_obj['source']}
                    </p>
                    <p style="margin-bottom:0;">
                        <strong>Yield Strength:</strong> {grade_obj['yield_strength_mpa']:.0f} MPa &nbsp;|&nbsp;
                        <strong>UTS:</strong> {grade_obj['tensile_strength_mpa']:.0f} MPa &nbsp;|&nbsp;
                        <strong>Elongation:</strong> {grade_obj['elongation_pct']:.1f}%
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown("**Documented Industrial Applications:**")
            for app_item in grade_obj["verified_applications"]:
                st.markdown(f"- {app_item}")
            st.warning(f"**Known Engineering Limitations:** {grade_obj['limitations']}")

        with g_c2:
            rec_verified = assess_material_applications(
                composition=grade_obj["composition"],
                tensile_strength_mpa=grade_obj["tensile_strength_mpa"],
                yield_strength_mpa=grade_obj["yield_strength_mpa"],
                elongation_pct=grade_obj["elongation_pct"],
                material_label=grade_obj["grade_name"],
                is_verified_grade=True,
                verified_notes=grade_obj,
            )
            st.markdown("**Multi-Sector Engineering Fit Breakdown**")
            for sec in rec_verified["assessments"][:4]:
                badge_cls = (
                    "badge-verified"
                    if sec.suitability == "Highly Suitable"
                    else ("badge-warn" if sec.suitability == "Conditionally Suitable" else "badge-danger")
                )
                st.markdown(
                    f"""
                    <div class="sector-card">
                        <div style="display:flex; justify-content:space-between; align-items:center;">
                            <strong>{sec.sector}</strong>
                            <span class="badge {badge_cls}">{sec.suitability} ({sec.score}/100)</span>
                        </div>
                        <div style="font-size:0.84rem; color:#CBD5E1; margin-top:0.35rem;">{sec.rationale}</div>
                        <div style="font-size:0.80rem; color:#FBBF24; margin-top:0.25rem;">
                            <em>Limitations:</em> {sec.limitations}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
