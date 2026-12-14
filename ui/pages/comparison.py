"""Module E: Steel Grade & Material Record Comparison for STEELWISE AI."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.data_loader import COMPOSITION_FEATURES
from core.reference_grades import VERIFIED_REFERENCE_GRADES
from ui.styles import apply_steel_theme, render_hero

PALETTE = ["#38BDF8", "#10B981", "#F59E0B", "#A78BFA", "#F472B6", "#60A5FA"]


def render_comparison_page(df: pd.DataFrame) -> None:
    """Render Module E: Steel Grade Comparison."""
    render_hero(
        title="Multi-Material & Commercial Steel Comparison",
        subtitle=(
            "Compare multiple composition-based records from steel_strength.csv alongside verified "
            "commercial AISI/ASTM grades across chemical composition, strength, and ductility."
        ),
        badge_text="Side-by-Side Benchmarking • Experimental Records vs. Commercial Standards",
    )

    c1, c2 = st.columns(2)
    with c1:
        selected_records = st.multiselect(
            "Select Dataset Material Records (Composition-Based)",
            df["record_id"].tolist(),
            default=["SW-001", "SW-006"],
            key="cmp_records",
        )
    with c2:
        selected_grades = st.multiselect(
            "Select Verified Commercial Reference Grades",
            [g["grade_name"] for g in VERIFIED_REFERENCE_GRADES],
            default=["AISI 4340 (Quenched & Tempered)", "18Ni-300 Maraging (C300)"],
            key="cmp_grades",
        )

    items = []
    for rid in selected_records:
        row = df[df["record_id"] == rid].iloc[0]
        entry = {
            "Label": f"{rid} (Dataset)",
            "Source": "Experimental Dataset Record",
            "Class / Category": row["alloy_family"],
            "Yield Strength (MPa)": float(row["yield strength"]),
            "Tensile Strength (MPa)": float(row["tensile strength"]),
            "Elongation (%)": float(row["elongation"]) if pd.notna(row["elongation"]) else None,
        }
        for el in COMPOSITION_FEATURES:
            entry[el.upper()] = float(row[el])
        items.append(entry)

    for gname in selected_grades:
        g = next(item for item in VERIFIED_REFERENCE_GRADES if item["grade_name"] == gname)
        entry = {
            "Label": g["grade_name"],
            "Source": f"Verified Standard ({g['standard']})",
            "Class / Category": g["category"],
            "Yield Strength (MPa)": float(g["yield_strength_mpa"]),
            "Tensile Strength (MPa)": float(g["tensile_strength_mpa"]),
            "Elongation (%)": float(g["elongation_pct"]),
        }
        for el in COMPOSITION_FEATURES:
            entry[el.upper()] = float(g["composition"][el])
        items.append(entry)

    if len(items) < 2:
        st.info("Select at least two materials (dataset records and/or verified grades) to compare.")
        return

    cmp_df = pd.DataFrame(items)
    st.subheader("Side-by-Side Mechanical & Composition Table")
    st.dataframe(cmp_df, width="stretch")

    g1, g2 = st.columns(2)
    with g1:
        fig_mech = go.Figure()
        fig_mech.add_trace(
            go.Bar(
                name="Yield Strength (MPa)",
                x=cmp_df["Label"],
                y=cmp_df["Yield Strength (MPa)"],
                marker_color="#60A5FA",
                text=[f"{v:.0f}" for v in cmp_df["Yield Strength (MPa)"]],
                textposition="auto",
            )
        )
        fig_mech.add_trace(
            go.Bar(
                name="Ultimate Tensile Strength (MPa)",
                x=cmp_df["Label"],
                y=cmp_df["Tensile Strength (MPa)"],
                marker_color="#38BDF8",
                text=[f"{v:.0f}" for v in cmp_df["Tensile Strength (MPa)"]],
                textposition="auto",
            )
        )
        apply_steel_theme(fig_mech, title="Yield Strength vs. Tensile Strength Comparison (MPa)", height=410)
        fig_mech.update_layout(barmode="group")
        st.plotly_chart(fig_mech, width="stretch")

    with g2:
        # Normalized radar chart of key alloying elements
        radar_els = ["C", "MN", "SI", "CR", "NI", "MO", "CO", "V", "AL", "TI"]
        max_vals = {el: max(float(cmp_df[el].max()), 0.01) for el in radar_els}
        fig_radar = go.Figure()
        for idx, row in cmp_df.iterrows():
            r_vals = [float(row[el]) / max_vals[el] for el in radar_els]
            r_vals.append(r_vals[0])
            theta_vals = radar_els + [radar_els[0]]
            fig_radar.add_trace(
                go.Scatterpolar(
                    r=r_vals,
                    theta=theta_vals,
                    fill="toself",
                    name=row["Label"],
                    line_color=PALETTE[idx % len(PALETTE)],
                    opacity=0.65,
                )
            )
        apply_steel_theme(fig_radar, title="Relative Alloying Profile (Normalized per Element)", height=410)
        fig_radar.update_layout(
            polar=dict(
                bgcolor="rgba(8, 14, 26, 0.7)",
                radialaxis=dict(visible=True, range=[0, 1.05], gridcolor="rgba(148,163,184,0.2)"),
                angularaxis=dict(gridcolor="rgba(148,163,184,0.2)"),
            )
        )
        st.plotly_chart(fig_radar, width="stretch")

    # Strength vs Elongation scatter
    valid_el = cmp_df.dropna(subset=["Elongation (%)"])
    if len(valid_el) > 0:
        fig_sd = go.Figure()
        for idx, row in valid_el.iterrows():
            fig_sd.add_trace(
                go.Scatter(
                    x=[row["Elongation (%)"]],
                    y=[row["Tensile Strength (MPa)"]],
                    mode="markers+text",
                    text=[row["Label"]],
                    textposition="top center",
                    marker=dict(size=15, color=PALETTE[idx % len(PALETTE)], line=dict(width=1.5, color="#F8FAFC")),
                    name=row["Label"],
                )
            )
        apply_steel_theme(fig_sd, title="Strength–Ductility Trade-Off Across Selected Materials", height=360)
        fig_sd.update_xaxes(title="Elongation (%)")
        fig_sd.update_yaxes(title="Ultimate Tensile Strength (MPa)")
        st.plotly_chart(fig_sd, width="stretch")
