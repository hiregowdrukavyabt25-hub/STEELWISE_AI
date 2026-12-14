"""Module C: AI Tensile Strength Predictor for STEELWISE AI."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.data_loader import COMPOSITION_FEATURES, ELEMENT_INFO, classify_composition_family
from core.predictor import (
    find_nearest_dataset_records,
    load_ml_artifacts,
    predict_tensile_strength,
    validate_composition,
)
from core.reference_grades import VERIFIED_REFERENCE_GRADES
from ui.styles import apply_steel_theme, render_hero, render_kpi_card


def render_predictor_page(df: pd.DataFrame) -> None:
    """Render Module C: AI Tensile Strength Predictor."""
    artifacts = load_ml_artifacts()
    report = artifacts["report"]

    render_hero(
        title="AI Ultimate Tensile Strength (UTS) Predictor",
        subtitle=(
            "Predict Ultimate Tensile Strength (MPa) strictly from the 13 chemical composition features (wt.%). "
            "Includes physical validation, training-domain checks, all-model consensus, and nearest experimental records."
        ),
        badge_text="Zero Data Leakage • Composition-Only Features (No Yield Strength or Elongation Inputs)",
    )

    # Preset loader bar
    st.subheader("1. Load Preset Composition or Enter Custom Alloy (wt.%)")
    p1, p2, p3 = st.columns([1.1, 1.3, 1.0])

    if "pred_comp" not in st.session_state:
        first_row = df.iloc[0]
        st.session_state["pred_comp"] = {el: float(first_row[el]) for el in COMPOSITION_FEATURES}
        st.session_state["pred_source_label"] = f"Dataset Record {first_row['record_id']} (Actual UTS: {first_row['tensile strength']:.1f} MPa)"

    def _apply_preset(comp_dict: dict[str, float], label: str) -> None:
        st.session_state["pred_comp"] = comp_dict
        st.session_state["pred_source_label"] = label
        for el in COMPOSITION_FEATURES:
            st.session_state[f"input_{el}"] = float(comp_dict[el])

    with p1:
        selected_rec = st.selectbox(
            "Dataset Record Preset",
            df["record_id"].tolist(),
            key="pred_dataset_select",
        )
        if st.button("Load Dataset Record", width="stretch", key="btn_load_ds"):
            row = df[df["record_id"] == selected_rec].iloc[0]
            _apply_preset(
                {el: float(row[el]) for el in COMPOSITION_FEATURES},
                f"Dataset Record {selected_rec} (Actual Measured UTS: {row['tensile strength']:.1f} MPa)",
            )
            st.rerun()

    with p2:
        selected_ref = st.selectbox(
            "Verified Commercial Grade Preset",
            [g["grade_name"] for g in VERIFIED_REFERENCE_GRADES],
            key="pred_ref_select",
        )
        if st.button("Load Commercial Grade Composition", width="stretch", key="btn_load_ref"):
            g = next(item for item in VERIFIED_REFERENCE_GRADES if item["grade_name"] == selected_ref)
            _apply_preset(
                {el: float(g["composition"][el]) for el in COMPOSITION_FEATURES},
                f"{g['grade_name']} (Handbook UTS: {g['tensile_strength_mpa']:.0f} MPa — {g['condition']})",
            )
            st.rerun()

    with p3:
        model_choice = st.selectbox(
            "ML Model",
            list(report["models"].keys()),
            index=list(report["models"].keys()).index(report["best_model_name"]),
            key="pred_model_choice",
        )
        st.caption(f"Loaded: **{st.session_state['pred_source_label']}**")

    # 13 element inputs organized cleanly
    st.markdown("**Chemical Composition Inputs (wt.%)**")
    comp_inputs: dict[str, float] = {}
    cols_row1 = st.columns(5)
    cols_row2 = st.columns(4)
    cols_row3 = st.columns(4)
    all_cols = cols_row1 + cols_row2 + cols_row3

    stats = report["feature_stats"]
    for idx, el in enumerate(COMPOSITION_FEATURES):
        widget_key = f"input_{el}"
        if widget_key not in st.session_state:
            st.session_state[widget_key] = float(st.session_state["pred_comp"].get(el, 0.0))
        with all_cols[idx]:
            info = ELEMENT_INFO[el]
            comp_inputs[el] = st.number_input(
                f"{info['symbol']} ({info['name']}) [wt.%]",
                min_value=0.0,
                max_value=35.0,
                step=0.01 if el in {"c", "n", "nb", "v", "ti", "al"} else 0.10,
                format="%.3f" if el in {"c", "n"} else "%.2f",
                help=f"Dataset range: {stats[el]['min']:.2f}–{stats[el]['max']:.2f} wt.% | {info['role']}",
                key=widget_key,
            )

    st.session_state["pred_comp"] = comp_inputs

    validation = validate_composition(comp_inputs)

    if not validation["is_valid"]:
        for err in validation["errors"]:
            st.error(err)
        return

    if validation["warnings"]:
        for warn in validation["warnings"]:
            st.warning(warn)

    # Run prediction
    pred_res = predict_tensile_strength(comp_inputs, model_name=model_choice)
    pred_uts = pred_res["predicted_uts_mpa"]
    family = classify_composition_family(comp_inputs)

    st.markdown("---")
    st.subheader("2. Predicted Tensile Strength & Domain Verification")

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            f"Predicted UTS ({pred_res['model_used']})",
            f"{pred_uts:.1f} MPa",
            f"Model Test MAE: ±{pred_res['model_test_mae_mpa']:.1f} MPa",
        )
    with k2:
        render_kpi_card(
            "Estimated Fe Balance",
            f"{validation['fe_balance_wt_pct']:.2f} wt.%",
            f"Total Alloying: {validation['total_alloy_wt_pct']:.2f} wt.%",
        )
    with k3:
        domain_text = "In Training Domain" if validation["in_training_domain"] else "Extrapolation Caution"
        render_kpi_card(
            "Domain Applicability",
            domain_text,
            "All 312 training rows are 1019–2570 MPa high-alloy steels",
        )
    with k4:
        render_kpi_card(
            "Inferred Chemistry Class",
            family.replace(" (Composition-Based)", ""),
            "Composition-based metallurgical grouping",
        )

    c_chart, c_neighbors = st.columns([1.0, 1.35])
    with c_chart:
        all_preds = pred_res["all_model_predictions_mpa"]
        pred_df = pd.DataFrame(
            {
                "Algorithm": list(all_preds.keys()),
                "Predicted UTS (MPa)": list(all_preds.values()),
            }
        )
        fig_models = go.Figure(
            go.Bar(
                x=pred_df["Algorithm"],
                y=pred_df["Predicted UTS (MPa)"],
                text=[f"{v:.1f} MPa" for v in pred_df["Predicted UTS (MPa)"]],
                textposition="outside",
                marker_color=["#64748B", "#60A5FA", "#38BDF8"],
            )
        )
        apply_steel_theme(fig_models, title="Cross-Model Prediction Comparison (MPa)", height=340)
        fig_models.update_layout(yaxis_range=[0, max(pred_df["Predicted UTS (MPa)"].max() * 1.18, 500)])
        st.plotly_chart(fig_models, width="stretch")

    with c_neighbors:
        st.markdown("**Top 3 Nearest Experimental Records in `steel_strength.csv`**")
        neighbors = find_nearest_dataset_records(comp_inputs, top_k=3)
        st.dataframe(
            neighbors[
                [
                    "record_id",
                    "feature_distance",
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
        st.info(
            "**Model Limitations:** Predictions depend solely on elemental weight percentages. Real tensile strength "
            "depends strongly on heat treatment (austenitizing/solutionizing, quenching, aging temperature/time), "
            "thermomechanical processing, and microstructure. Furthermore, because `steel_strength.csv` contains only "
            "ultra-high-strength alloy steels (UTS 1019–2570 MPa), predictions for low-carbon mild steels or annealed "
            "austenitic stainless steels are out-of-distribution extrapolations."
        )
