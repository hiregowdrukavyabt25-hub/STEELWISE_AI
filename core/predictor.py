"""
ML prediction, input validation, out-of-distribution diagnostics, nearest-neighbor
lookup, and composition sweep utilities for STEELWISE AI.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from core.data_loader import COMPOSITION_FEATURES, load_dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


def load_ml_artifacts(artifacts_dir: Path = ARTIFACTS_DIR) -> dict[str, Any]:
    """Load persisted best model, all models, feature scaler, and JSON report."""
    best_model = joblib.load(artifacts_dir / "best_model.joblib")
    all_models = joblib.load(artifacts_dir / "all_models.joblib")
    feature_scaler = joblib.load(artifacts_dir / "feature_scaler.joblib")
    with open(artifacts_dir / "model_report.json", "r", encoding="utf-8") as f:
        report = json.load(f)
    return {
        "best_model": best_model,
        "all_models": all_models,
        "feature_scaler": feature_scaler,
        "report": report,
    }


def validate_composition(composition: dict[str, float]) -> dict[str, Any]:
    """
    Validate user-supplied chemical composition (wt.%) for physical plausibility
    and check whether it lies inside the steel_strength.csv training domain.
    """
    errors: list[str] = []
    warnings: list[str] = []

    total_alloy = 0.0
    for el in COMPOSITION_FEATURES:
        val = composition.get(el, 0.0)
        if val is None or np.isnan(val):
            errors.append(f"Element '{el.upper()}' cannot be NaN.")
            continue
        if val < 0.0:
            errors.append(f"Element '{el.upper()}' cannot be negative ({val:.3f} wt.%).")
        total_alloy += float(val)

    if total_alloy > 60.0:
        errors.append(
            f"Total alloying additions ({total_alloy:.2f} wt.%) exceed 60 wt.%, which is outside ferrous steel alloys (Fe balance < 40 wt.%)."
        )
    elif total_alloy > 100.0:
        errors.append(f"Total element sum ({total_alloy:.2f} wt.%) exceeds 100 wt.%.")

    artifacts = load_ml_artifacts()
    stats = artifacts["report"]["feature_stats"]

    ood_elements: list[str] = []
    for el in COMPOSITION_FEATURES:
        val = float(composition.get(el, 0.0))
        el_min = stats[el]["min"]
        el_max = stats[el]["max"]
        if val < el_min or val > el_max:
            ood_elements.append(f"{el.upper()}={val:.2f}% (dataset range {el_min:.2f}–{el_max:.2f}%)")

    if ood_elements:
        warnings.append(
            "Out-of-range element values relative to training dataset: " + "; ".join(ood_elements[:5])
            + ("..." if len(ood_elements) > 5 else "")
        )

    # Check whether composition is low-alloy/mild steel (all 312 training rows have Cr+Ni+Co >= 7.02%)
    cr_ni_co = float(composition.get("cr", 0.0)) + float(composition.get("ni", 0.0)) + float(composition.get("co", 0.0))
    if cr_ni_co < 5.0:
        warnings.append(
            f"Cr+Ni+Co = {cr_ni_co:.2f} wt.% (< 7.02 wt.% minimum in steel_strength.csv). "
            "Because the training set exclusively spans high-alloy / ultra-high-strength steels (1019–2570 MPa), "
            "predictions for plain-carbon or low-alloy steels represent statistical extrapolation."
        )

    return {
        "is_valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "total_alloy_wt_pct": round(total_alloy, 3),
        "fe_balance_wt_pct": round(max(0.0, 100.0 - total_alloy), 3),
        "in_training_domain": len(ood_elements) == 0 and cr_ni_co >= 5.0,
    }


def predict_tensile_strength(
    composition: dict[str, float],
    model_name: str | None = None,
) -> dict[str, Any]:
    """Predict Ultimate Tensile Strength (MPa) using the selected or best validated pipeline."""
    artifacts = load_ml_artifacts()
    report = artifacts["report"]
    all_models = artifacts["all_models"]

    chosen_name = model_name or report["best_model_name"]
    model = all_models[chosen_name]

    row_df = pd.DataFrame(
        [{el: float(composition.get(el, 0.0)) for el in COMPOSITION_FEATURES}],
        columns=COMPOSITION_FEATURES,
    )
    predicted_uts = float(model.predict(row_df)[0])

    all_preds = {
        name: float(mdl.predict(row_df)[0])
        for name, mdl in all_models.items()
    }

    return {
        "model_used": chosen_name,
        "predicted_uts_mpa": predicted_uts,
        "all_model_predictions_mpa": all_preds,
        "unit": "MPa",
        "model_cv_r2": report["models"][chosen_name]["cv_r2_mean"],
        "model_test_mae_mpa": report["models"][chosen_name]["test_mae"],
        "model_test_rmse_mpa": report["models"][chosen_name]["test_rmse"],
    }


def find_nearest_dataset_records(
    composition: dict[str, float],
    top_k: int = 3,
) -> pd.DataFrame:
    """Find the top-k closest experimental records in steel_strength.csv by standardized Euclidean distance."""
    df = load_dataset()
    artifacts = load_ml_artifacts()
    scaler = artifacts["feature_scaler"]

    X_all = scaler.transform(df[COMPOSITION_FEATURES])
    query_df = pd.DataFrame(
        [{el: float(composition.get(el, 0.0)) for el in COMPOSITION_FEATURES}],
        columns=COMPOSITION_FEATURES,
    )
    X_q = scaler.transform(query_df)

    dists = np.linalg.norm(X_all - X_q, axis=1)
    df_out = df.copy()
    df_out["feature_distance"] = np.round(dists, 3)
    return df_out.nsmallest(top_k, "feature_distance").reset_index(drop=True)


def run_element_sweep(
    base_composition: dict[str, float],
    element: str,
    min_val: float,
    max_val: float,
    steps: int = 35,
    model_name: str | None = None,
) -> pd.DataFrame:
    """Sweep one alloying element across [min_val, max_val] holding others constant."""
    artifacts = load_ml_artifacts()
    chosen_name = model_name or artifacts["report"]["best_model_name"]
    model = artifacts["all_models"][chosen_name]

    vals = np.linspace(min_val, max_val, steps)
    rows = []
    for v in vals:
        comp = {el: float(base_composition.get(el, 0.0)) for el in COMPOSITION_FEATURES}
        comp[element] = float(v)
        rows.append(comp)
    sweep_df = pd.DataFrame(rows, columns=COMPOSITION_FEATURES)
    preds = model.predict(sweep_df)

    return pd.DataFrame(
        {
            element: vals,
            "predicted_uts_mpa": preds,
        }
    )
