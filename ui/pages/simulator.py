"""Module F: Composition Impact Simulator for STEELWISE AI."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.data_loader import COMPOSITION_FEATURES, ELEMENT_INFO
from core.predictor import (
    load_ml_artifacts,
    predict_tensile_strength,
    run_element_sweep,
    validate_composition,
)
from ui.styles import apply_steel_theme, render_hero, render_kpi_card


def render_simulator_page(df: pd.DataFrame) -> None:
    """Render Module F: Composition Impact Simulator."""
    artifacts = load_ml_artifacts()
    report = artifacts["report"]
    stats = report["feature_stats"]

    render_hero(
        title="Composition Impact & What-If Sensitivity Simulator",
        subtitle=(
            "Modify alloying elements relative to a real baseline alloy and observe the ML model's predicted "
            "change in Ultimate Tensile Strength (MPa), along with 1D elemental sensitivity curves."
        ),
        badge_text="Statistical ML Sensitivity Analysis • Not an Experimental Metallurgical Guarantee",
    )

    st.markdown(
        """
        <div class="disclaimer-box">
            <strong>Scientific Disclaimer:</strong> Hypothetical element sweeps below reflect statistical patterns learned
            by the machine learning model from 312 alloys while holding other variables constant. They do <strong>not</strong>
            model phase diagrams, thermodynamic equilibrium, heat-treatment kinetics, or experimental laboratory trials.
        </div>
        """,
        unsafe_allow_html=True,
    )

    c_base1, c_base2 = st.columns([1.2, 1.0])
    with c_base1:
        base_rec_id = st.selectbox(
            "Select Baseline Experimental Record",
            df["record_id"].tolist(),
            index=0,
            key="sim_base_record",
        )
    with c_base2:
        sim_model = st.selectbox(
            "Simulation Model",
            list(report["models"].keys()),
            index=list(report["models"].keys()).index(report["best_model_name"]),
            key="sim_model_name",
        )

    base_row = df[df["record_id"] == base_rec_id].iloc[0]
    base_comp = {el: float(base_row[el]) for el in COMPOSITION_FEATURES}
    base_pred = predict_tensile_strength(base_comp, model_name=sim_model)["predicted_uts_mpa"]

    st.markdown("**Adjust Alloying Elements (wt.%)**")
    modified_comp = dict(base_comp)

    slider_cols = st.columns(4)
    for idx, el in enumerate(COMPOSITION_FEATURES):
        el_min = 0.0
        el_max = max(float(stats[el]["max"]), float(base_comp[el]) + 0.5)
        step_val = 0.01 if el_max <= 1.0 else (0.05 if el_max <= 5.0 else 0.10)
        with slider_cols[idx % 4]:
            modified_comp[el] = st.slider(
                f"{ELEMENT_INFO[el]['symbol']} ({ELEMENT_INFO[el]['name']})",
                min_value=float(el_min),
                max_value=float(round(el_max, 2)),
                value=float(base_comp[el]),
                step=float(step_val),
                key=f"sim_slider_{base_rec_id}_{el}",
            )

    val_mod = validate_composition(modified_comp)
    if not val_mod["is_valid"]:
        for err in val_mod["errors"]:
            st.error(err)
        return
    if val_mod["warnings"]:
        for warn in val_mod["warnings"]:
            st.warning(warn)

    mod_pred = predict_tensile_strength(modified_comp, model_name=sim_model)["predicted_uts_mpa"]
    delta_uts = mod_pred - base_pred
    delta_pct = (delta_uts / base_pred * 100.0) if base_pred > 0 else 0.0

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            f"Baseline Actual ({base_rec_id})",
            f"{base_row['tensile strength']:.1f} MPa",
            f"Model Baseline Pred: {base_pred:.1f} MPa",
        )
    with k2:
        render_kpi_card(
            "Modified Predicted UTS",
            f"{mod_pred:.1f} MPa",
            f"Model: {sim_model}",
        )
    with k3:
        sign = "+" if delta_uts >= 0 else ""
        render_kpi_card(
            "Predicted Δ UTS",
            f"{sign}{delta_uts:.1f} MPa",
            f"{sign}{delta_pct:.2f}% vs. baseline prediction",
        )
    with k4:
        render_kpi_card(
            "Modified Fe Balance",
            f"{val_mod['fe_balance_wt_pct']:.2f} wt.%",
            f"Total Alloying: {val_mod['total_alloy_wt_pct']:.2f} wt.%",
        )

    g1, g2 = st.columns([1.0, 1.3])
    with g1:
        fig_comp = go.Figure(
            go.Bar(
                x=["Actual Baseline", "Baseline ML Pred", "Modified ML Pred"],
                y=[float(base_row["tensile strength"]), base_pred, mod_pred],
                text=[
                    f"{base_row['tensile strength']:.1f} MPa",
                    f"{base_pred:.1f} MPa",
                    f"{mod_pred:.1f} MPa",
                ],
                textposition="outside",
                marker_color=["#94A3B8", "#60A5FA", "#10B981" if delta_uts >= 0 else "#F59E0B"],
            )
        )
        apply_steel_theme(fig_comp, title="Original vs. Modified Predicted Tensile Strength", height=390)
        fig_comp.update_layout(
            yaxis_range=[0, max(float(base_row["tensile strength"]), base_pred, mod_pred) * 1.18]
        )
        st.plotly_chart(fig_comp, width="stretch")

    with g2:
        sweep_el = st.selectbox(
            "1D Elemental Sensitivity Sweep Curve",
            COMPOSITION_FEATURES,
            index=COMPOSITION_FEATURES.index("ti") if "ti" in COMPOSITION_FEATURES else 0,
            format_func=lambda e: f"{ELEMENT_INFO[e]['symbol']} — {ELEMENT_INFO[e]['name']}",
            key="sim_sweep_el",
        )
        s_min = float(stats[sweep_el]["min"])
        s_max = float(stats[sweep_el]["max"])
        sweep_df = run_element_sweep(
            modified_comp,
            element=sweep_el,
            min_val=s_min,
            max_val=s_max,
            steps=40,
            model_name=sim_model,
        )
        fig_sweep = go.Figure()
        fig_sweep.add_trace(
            go.Scatter(
                x=sweep_df[sweep_el],
                y=sweep_df["predicted_uts_mpa"],
                mode="lines",
                line=dict(color="#38BDF8", width=3),
                name="Model Sensitivity Curve",
            )
        )
        fig_sweep.add_trace(
            go.Scatter(
                x=[modified_comp[sweep_el]],
                y=[mod_pred],
                mode="markers",
                marker=dict(size=12, color="#F59E0B", line=dict(width=1.5, color="#F8FAFC")),
                name="Current Modified Point",
            )
        )
        apply_steel_theme(
            fig_sweep,
            title=f"Predicted UTS vs. {ELEMENT_INFO[sweep_el]['name']} ({ELEMENT_INFO[sweep_el]['symbol']} wt.%)",
            height=345,
        )
        fig_sweep.update_xaxes(title=f"{ELEMENT_INFO[sweep_el]['symbol']} (wt.%)")
        fig_sweep.update_yaxes(title="Predicted UTS (MPa)")
        st.plotly_chart(fig_sweep, width="stretch")
