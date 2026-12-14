"""
Reproducible ML training and evaluation pipeline for STEELWISE AI.

Trains Linear Regression, Random Forest Regression, and Gradient Boosting Regression
to predict Ultimate Tensile Strength (MPa) strictly from the 13 chemical composition
features (wt.%) in steel_strength.csv, preventing data leakage.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "steel_strength.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

COMPOSITION_FEATURES = [
    "c",
    "mn",
    "si",
    "cr",
    "ni",
    "mo",
    "v",
    "n",
    "nb",
    "co",
    "w",
    "al",
    "ti",
]
TARGET_COLUMN = "tensile strength"
RANDOM_STATE = 42


def build_candidate_pipelines() -> dict[str, Pipeline]:
    """Return unfitted scikit-learn pipelines for the three required model families."""
    return {
        "Linear Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("regressor", LinearRegression()),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "regressor",
                    RandomForestRegressor(
                        n_estimators=400,
                        max_depth=None,
                        min_samples_split=2,
                        min_samples_leaf=1,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Gradient Boosting": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "regressor",
                    GradientBoostingRegressor(
                        n_estimators=300,
                        learning_rate=0.05,
                        max_depth=3,
                        subsample=0.85,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def train_and_evaluate(
    data_path: Path = DATA_PATH,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> dict[str, Any]:
    """Train, cross-validate, evaluate on holdout test set, and persist artifacts."""
    df = pd.read_csv(data_path)
    X = df[COMPOSITION_FEATURES].copy()
    y = df[TARGET_COLUMN].copy()

    # Reproducible 80/20 split; scaler and models never see test data before evaluation.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "r2": "r2",
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
    }

    pipelines = build_candidate_pipelines()
    model_results: dict[str, dict[str, Any]] = {}
    fitted_models: dict[str, Pipeline] = {}

    for name, pipe in pipelines.items():
        cv_scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            return_train_score=False,
        )
        pipe.fit(X_train, y_train)
        y_pred_test = pipe.predict(X_test)
        y_pred_train = pipe.predict(X_train)

        test_r2 = float(r2_score(y_test, y_pred_test))
        test_mae = float(mean_absolute_error(y_test, y_pred_test))
        test_rmse = float(root_mean_squared_error(y_test, y_pred_test))

        train_r2 = float(r2_score(y_train, y_pred_train))
        train_mae = float(mean_absolute_error(y_train, y_pred_train))
        train_rmse = float(root_mean_squared_error(y_train, y_pred_train))

        perm = permutation_importance(
            pipe,
            X_test,
            y_test,
            n_repeats=20,
            random_state=RANDOM_STATE,
            scoring="r2",
        )
        perm_importance = {
            feat: {
                "mean": float(perm.importances_mean[i]),
                "std": float(perm.importances_std[i]),
            }
            for i, feat in enumerate(COMPOSITION_FEATURES)
        }

        reg = pipe.named_steps["regressor"]
        native_importance: dict[str, float] = {}
        if hasattr(reg, "feature_importances_"):
            native_importance = {
                feat: float(reg.feature_importances_[i])
                for i, feat in enumerate(COMPOSITION_FEATURES)
            }
        elif hasattr(reg, "coef_"):
            native_importance = {
                feat: float(reg.coef_[i])
                for i, feat in enumerate(COMPOSITION_FEATURES)
            }

        model_results[name] = {
            "cv_r2_mean": float(np.mean(cv_scores["test_r2"])),
            "cv_r2_std": float(np.std(cv_scores["test_r2"])),
            "cv_mae_mean": float(-np.mean(cv_scores["test_mae"])),
            "cv_mae_std": float(np.std(-cv_scores["test_mae"])),
            "cv_rmse_mean": float(-np.mean(cv_scores["test_rmse"])),
            "cv_rmse_std": float(np.std(-cv_scores["test_rmse"])),
            "train_r2": train_r2,
            "train_mae": train_mae,
            "train_rmse": train_rmse,
            "test_r2": test_r2,
            "test_mae": test_mae,
            "test_rmse": test_rmse,
            "y_test": [float(v) for v in y_test.tolist()],
            "y_pred_test": [float(v) for v in y_pred_test.tolist()],
            "test_indices": [int(i) for i in X_test.index.tolist()],
            "residuals_test": [float(a - p) for a, p in zip(y_test, y_pred_test)],
            "permutation_importance": perm_importance,
            "native_importance": native_importance,
        }
        fitted_models[name] = pipe

    # Select best model by 5-fold CV R2 (tie-break by lower CV RMSE) to avoid test leakage.
    best_model_name = max(
        model_results.keys(),
        key=lambda m: (model_results[m]["cv_r2_mean"], -model_results[m]["cv_rmse_mean"]),
    )

    # Fit a scaler on full training features for nearest-neighbor similarity lookup.
    nn_scaler = StandardScaler().fit(X)
    feature_stats = {
        feat: {
            "min": float(X[feat].min()),
            "p05": float(X[feat].quantile(0.05)),
            "median": float(X[feat].median()),
            "mean": float(X[feat].mean()),
            "p95": float(X[feat].quantile(0.95)),
            "max": float(X[feat].max()),
            "std": float(X[feat].std()),
        }
        for feat in COMPOSITION_FEATURES
    }

    report: dict[str, Any] = {
        "dataset_path": str(data_path.name),
        "n_records": int(len(df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "features": COMPOSITION_FEATURES,
        "target": TARGET_COLUMN,
        "target_unit": "MPa",
        "feature_unit": "wt.%",
        "cv_folds": 5,
        "random_state": RANDOM_STATE,
        "best_model_name": best_model_name,
        "models": model_results,
        "feature_stats": feature_stats,
        "target_stats": {
            "min": float(y.min()),
            "mean": float(y.mean()),
            "median": float(y.median()),
            "max": float(y.max()),
            "std": float(y.std()),
        },
    }

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted_models[best_model_name], artifacts_dir / "best_model.joblib")
    joblib.dump(fitted_models, artifacts_dir / "all_models.joblib")
    joblib.dump(nn_scaler, artifacts_dir / "feature_scaler.joblib")
    with open(artifacts_dir / "model_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


if __name__ == "__main__":
    summary = train_and_evaluate()
    print(f"Best model selected via 5-fold CV: {summary['best_model_name']}")
    for m_name, metrics in summary["models"].items():
        print(
            f"{m_name:18s} | CV R2={metrics['cv_r2_mean']:.4f} (+/-{metrics['cv_r2_std']:.4f}) | "
            f"Test R2={metrics['test_r2']:.4f} | Test MAE={metrics['test_mae']:.2f} MPa | "
            f"Test RMSE={metrics['test_rmse']:.2f} MPa"
        )
