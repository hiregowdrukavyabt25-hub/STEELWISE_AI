"""
STEELWISE AI — Main Streamlit Application Entrypoint.
"""

from __future__ import annotations

import streamlit as st

from core.data_loader import load_dataset
from core.predictor import load_ml_artifacts
from ml.train_pipeline import ARTIFACTS_DIR, train_and_evaluate
from ui.pages.analyzer import render_analyzer_page
from ui.pages.comparison import render_comparison_page
from ui.pages.explorer import render_explorer_page
from ui.pages.home import render_home_page
from ui.pages.performance import render_performance_page
from ui.pages.predictor_page import render_predictor_page
from ui.pages.recommender_page import render_recommender_page
from ui.pages.simulator import render_simulator_page
from ui.styles import inject_custom_css

st.set_page_config(
    page_title="STEELWISE AI | Steel Analysis, Tensile Prediction & Application Recommender",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODULES = [
    "Home Dashboard",
    "Steel Grade Explorer",
    "AI Tensile Strength Predictor",
    "Chemical Composition Analyzer",
    "Steel Grade Comparison",
    "Composition Impact Simulator",
    "Smart Industrial Application Recommender",
    "Model Performance",
]


@st.cache_data(show_spinner=False)
def get_cached_dataset():
    return load_dataset()


@st.cache_resource(show_spinner=False)
def ensure_and_load_artifacts():
    if not (ARTIFACTS_DIR / "best_model.joblib").exists():
        train_and_evaluate()
    return load_ml_artifacts()


def navigate_to(page_name: str) -> None:
    st.session_state["pending_page"] = page_name
    st.rerun()


def main() -> None:
    inject_custom_css()

    try:
        df = get_cached_dataset()
        artifacts = ensure_and_load_artifacts()
        report = artifacts["report"]
    except Exception as exc:
        st.error(f"Startup error while loading dataset or ML artifacts: {exc}")
        st.stop()

    if "sidebar_nav_radio" not in st.session_state:
        st.session_state["sidebar_nav_radio"] = MODULES[0]

    if "pending_page" in st.session_state:
        st.session_state["sidebar_nav_radio"] = st.session_state.pop("pending_page")

    with st.sidebar:
        st.markdown(
            """
            <div style="padding:0.4rem 0 0.8rem 0; border-bottom:1px solid rgba(148,163,184,0.2); margin-bottom:0.8rem;">
                <div style="font-family:'Space Grotesk',sans-serif; font-size:1.45rem; font-weight:700; color:#F8FAFC;">
                    STEELWISE <span style="color:#38BDF8;">AI</span>
                </div>
                <div style="font-size:0.78rem; color:#94A3B8; margin-top:0.15rem;">
                    Materials Informatics & Industrial Selector
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        selected_page = st.radio(
            "Navigation Modules",
            MODULES,
            key="sidebar_nav_radio",
        )
        st.session_state["active_page"] = selected_page

        best_name = report["best_model_name"]
        best_r2 = report["models"][best_name]["test_r2"]
        best_mae = report["models"][best_name]["test_mae"]

        st.markdown("---")
        st.markdown(
            f"""
            <div class="steel-card" style="padding:0.75rem 0.9rem; font-size:0.80rem;">
                <div style="color:#94A3B8; text-transform:uppercase; letter-spacing:0.06em; font-weight:600;">
                    System Status
                </div>
                <div style="color:#E2E8F0; margin-top:0.35rem;">
                    <strong>Dataset:</strong> {len(df)} verified records<br/>
                    <strong>Best Model:</strong> {best_name}<br/>
                    <strong>Test R²:</strong> {best_r2:.3f} &nbsp;|&nbsp; <strong>MAE:</strong> {best_mae:.1f} MPa
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption("Figshare DOI: 10.6084/m9.figshare.7250453")

    page = st.session_state["active_page"]

    if page == "Home Dashboard":
        render_home_page(df, navigate_to)
    elif page == "Steel Grade Explorer":
        render_explorer_page(df)
    elif page == "AI Tensile Strength Predictor":
        render_predictor_page(df)
    elif page == "Chemical Composition Analyzer":
        render_analyzer_page(df)
    elif page == "Steel Grade Comparison":
        render_comparison_page(df)
    elif page == "Composition Impact Simulator":
        render_simulator_page(df)
    elif page == "Smart Industrial Application Recommender":
        render_recommender_page(df)
    elif page == "Model Performance":
        render_performance_page(df)

    st.markdown("---")
    st.caption(
        "STEELWISE AI • Built on real experimental data (steel_strength.csv, n=312, Citrine/Figshare DOI 10.6084/m9.figshare.7250453). "
        "Dataset records are composition-based and never assigned unverified AISI grade names."
    )


if __name__ == "__main__":
    main()
