"""Module H: Model Performance & Diagnostics for STEELWISE AI."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core.predictor import load_ml_artifacts
from ui.styles import apply_steel_theme, render_hero, render_kpi_card


def render_performance_page(df: pd.DataFrame) -> None:
    """Render Module H: Model Performance."""
    artifacts = load_ml_artifacts()
    report = artifacts["report"]
    models_data = report["models"]
    best_name = report["best_model_name"]

    render_hero(
        title="Machine Learning Model Performance & Diagnostics",
        subtitle=(
            "Reproducible evaluation of Linear Regression, Random Forest, and Gradient Boosting "
            "using 5-fold cross-validation on the training split (n=249) and strict holdout test evaluation (n=63)."
        ),
        badge_text=f"Selected Best Model (5-Fold CV): {best_name}",
    )

    best_m = models_data[best_name]
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Best Validated Model", best_name, "Selected by 5-fold CV R²")
    with k2:
        render_kpi_card("Holdout Test R²", f"{best_m['test_r2']:.4f}", f"CV R² = {best_m['cv_r2_mean']:.4f} ± {best_m['cv_r2_std']:.4f}")
    with k3:
        render_kpi_card("Holdout Test MAE", f"{best_m['test_mae']:.2f} MPa", f"CV MAE = {best_m['cv_mae_mean']:.2f} MPa")
    with k4:
        render_kpi_card("Holdout Test RMSE", f"{best_m['test_rmse']:.2f} MPa", f"CV RMSE = {best_m['cv_rmse_mean']:.2f} MPa")

    st.subheader("1. Algorithm Comparison Table (Zero Data Leakage)")
    comp_rows = []
    for name, m in models_data.items():
        comp_rows.append(
            {
                "Algorithm": name + (" (Selected)" if name == best_name else ""),
                "5-Fold CV R²": round(m["cv_r2_mean"], 4),
                "CV R² Std": round(m["cv_r2_std"], 4),
                "5-Fold CV MAE (MPa)": round(m["cv_mae_mean"], 2),
                "5-Fold CV RMSE (MPa)": round(m["cv_rmse_mean"], 2),
                "Test R²": round(m["test_r2"], 4),
                "Test MAE (MPa)": round(m["test_mae"], 2),
                "Test RMSE (MPa)": round(m["test_rmse"], 2),
            }
        )
    comp_df = pd.DataFrame(comp_rows)
    st.dataframe(comp_df, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        fig_r2 = go.Figure()
        names = list(models_data.keys())
        fig_r2.add_trace(
            go.Bar(
                name="5-Fold CV R²",
                x=names,
                y=[models_data[n]["cv_r2_mean"] for n in names],
                marker_color="#60A5FA",
                text=[f"{models_data[n]['cv_r2_mean']:.3f}" for n in names],
                textposition="outside",
            )
        )
        fig_r2.add_trace(
            go.Bar(
                name="Holdout Test R²",
                x=names,
                y=[models_data[n]["test_r2"] for n in names],
                marker_color="#38BDF8",
                text=[f"{models_data[n]['test_r2']:.3f}" for n in names],
                textposition="outside",
            )
        )
        apply_steel_theme(fig_r2, title="Model R² Comparison (CV vs. Test)", height=360)
        fig_r2.update_layout(barmode="group", yaxis_range=[0, 1.05])
        st.plotly_chart(fig_r2, width="stretch")

    with c2:
        fig_err = go.Figure()
        fig_err.add_trace(
            go.Bar(
                name="Test MAE (MPa)",
                x=names,
                y=[models_data[n]["test_mae"] for n in names],
                marker_color="#10B981",
                text=[f"{models_data[n]['test_mae']:.1f}" for n in names],
                textposition="outside",
            )
        )
        fig_err.add_trace(
            go.Bar(
                name="Test RMSE (MPa)",
                x=names,
                y=[models_data[n]["test_rmse"] for n in names],
                marker_color="#F59E0B",
                text=[f"{models_data[n]['test_rmse']:.1f}" for n in names],
                textposition="outside",
            )
        )
        apply_steel_theme(fig_err, title="Test Error Comparison — MAE & RMSE (MPa)", height=360)
        fig_err.update_layout(barmode="group", yaxis_range=[0, max(models_data[n]["test_rmse"] for n in names) * 1.18])
        st.plotly_chart(fig_err, width="stretch")

    st.markdown("---")
    inspected_model = st.selectbox(
        "Inspect Detailed Residual & Feature Diagnostics for Algorithm",
        list(models_data.keys()),
        index=list(models_data.keys()).index(best_name),
        key="perf_model_select",
    )
    m_detail = models_data[inspected_model]
    diag_df = pd.DataFrame(
        {
            "Actual UTS (MPa)": m_detail["y_test"],
            "Predicted UTS (MPa)": m_detail["y_pred_test"],
            "Residual (Actual - Pred, MPa)": m_detail["residuals_test"],
        }
    )

    d1, d2 = st.columns(2)
    with d1:
        min_v = min(diag_df["Actual UTS (MPa)"].min(), diag_df["Predicted UTS (MPa)"].min()) - 50
        max_v = max(diag_df["Actual UTS (MPa)"].max(), diag_df["Predicted UTS (MPa)"].max()) + 50
        fig_avp = px.scatter(
            diag_df,
            x="Actual UTS (MPa)",
            y="Predicted UTS (MPa)",
            color="Residual (Actual - Pred, MPa)",
            color_continuous_scale="RdBu_r",
        )
        fig_avp.add_trace(
            go.Scatter(
                x=[min_v, max_v],
                y=[min_v, max_v],
                mode="lines",
                line=dict(dash="dash", color="#CBD5E1"),
                name="Ideal y = x",
            )
        )
        apply_steel_theme(fig_avp, title=f"{inspected_model}: Actual vs. Predicted UTS (Test Set)", height=410)
        st.plotly_chart(fig_avp, width="stretch")

    with d2:
        fig_res = px.scatter(
            diag_df,
            x="Predicted UTS (MPa)",
            y="Residual (Actual - Pred, MPa)",
            color_discrete_sequence=["#38BDF8"],
        )
        fig_res.add_hline(y=0, line_dash="dash", line_color="#F59E0B")
        apply_steel_theme(fig_res, title=f"{inspected_model}: Residuals vs. Predicted UTS", height=410)
        st.plotly_chart(fig_res, width="stretch")

    f1, f2 = st.columns(2)
    with f1:
        fig_rhist = px.histogram(
            diag_df,
            x="Residual (Actual - Pred, MPa)",
            nbins=20,
            color_discrete_sequence=["#60A5FA"],
        )
        apply_steel_theme(fig_rhist, title="Test Residual Distribution (MPa)", height=360)
        st.plotly_chart(fig_rhist, width="stretch")

    with f2:
        perm_items = [
            {
                "Element": el.upper(),
                "Permutation Importance (Δ R²)": vals["mean"],
                "Std": vals["std"],
            }
            for el, vals in m_detail["permutation_importance"].items()
        ]
        perm_df = pd.DataFrame(perm_items).sort_values("Permutation Importance (Δ R²)", ascending=True)
        fig_imp = px.bar(
            perm_df,
            x="Permutation Importance (Δ R²)",
            y="Element",
            orientation="h",
            error_x="Std",
            color="Permutation Importance (Δ R²)",
            color_continuous_scale="Blues",
        )
        apply_steel_theme(fig_imp, title=f"{inspected_model}: Permutation Feature Importance (Test Set)", height=360)
        fig_imp.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig_imp, width="stretch")

    st.info(
        "**Model Limitations & Scientific Interpretation:**\n"
        "1. **Non-linear metallurgy:** Linear Regression achieves lower accuracy (Test R² = 0.415) because precipitation "
        "hardening (e.g., Ti/Al/Mo/Co maraging interactions) and carbide saturation are inherently non-linear.\n"
        "2. **Missing processing history:** `steel_strength.csv` (n = 312) omits austenitizing temperature, cooling rate, "
        "tempering/aging schedule, and grain size, creating irreducible variance (~68 MPa MAE) among identical or similar chemistries.\n"
        "3. **Domain boundary:** All 312 steels span 1019–2570 MPa UTS; models must not be extrapolated blindly to low-carbon structural steels."
    )
