"""Nested grouped comparison of compact Raman regressors.

Spectra are first summarized within each exact DLS diameter, so each of the
45 diameter levels contributes one equally weighted observation.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

import analyze_microgel_raman as analysis


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "ramanbench" / "microgel_size_rb_global" / "data" / "train-00000-of-00001.parquet"
MANIFEST = ROOT / "cv_fold_manifest.json"
OUTPUT = ROOT / "results"
SEED = 42
OUTER_FOLDS = 5
INNER_FOLDS = 4
N_BOOTSTRAP = 2000


def build_grouped_views() -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    wavenumbers, spectra, targets = analysis.read_dataset(DATA)
    views: dict[str, np.ndarray] = {}
    for name, bounds in (
        ("low", analysis.LOW),
        ("fingerprint", analysis.FINGERPRINT),
        ("fusion", None),
        ("contiguous_100_1850", (100.0, 1850.0)),
    ):
        if name == "fusion":
            _, low_features = analysis.envelope_summary_view(
                spectra, wavenumbers, analysis.LOW
            )
            _, fingerprint_features = analysis.envelope_summary_view(
                spectra, wavenumbers, analysis.FINGERPRINT
            )
            sample_features = np.concatenate(
                [low_features, fingerprint_features], axis=1
            )
        else:
            if bounds is None:
                raise ValueError(f"Missing spectral bounds for {name}.")
            _, sample_features = analysis.envelope_summary_view(
                spectra, wavenumbers, bounds
            )
        views[name] = sample_features
    return views, targets, spectra


def group_mean_predictions(
    groups: np.ndarray, predictions: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    unique_groups = np.unique(groups)
    means = np.asarray(
        [predictions[groups == group].mean() for group in unique_groups]
    )
    return unique_groups, means


def candidates(n_features: int, n_train: int, seed: int) -> list[tuple[str, dict[str, Any], Any]]:
    result: list[tuple[str, dict[str, Any], Any]] = []
    for components in (2, 4, 8):
        count = min(components, n_features, n_train - 1)
        if count > 0:
            params = {"n_components": count}
            result.append(
                (
                    "PLS",
                    params,
                    make_pipeline(
                        StandardScaler(),
                        PLSRegression(n_components=count, scale=False, max_iter=1000),
                    ),
                )
            )
    for alpha in (0.1, 1.0, 10.0):
        result.append(
            (
                "Ridge",
                {"alpha": alpha},
                make_pipeline(StandardScaler(), Ridge(alpha=alpha)),
            )
        )
    for c_value in (10.0, 100.0):
        epsilon = 20.0
        result.append(
            (
                "RBF-SVR",
                {"C": c_value, "epsilon": epsilon, "gamma": "scale"},
                make_pipeline(
                    StandardScaler(),
                    SVR(C=c_value, epsilon=epsilon, gamma="scale", kernel="rbf"),
                ),
            )
        )
    for max_features in (0.5, 1.0):
        leaf = 2
        params = {"max_features": max_features, "min_samples_leaf": leaf}
        result.append(
            (
                "RandomForest",
                params,
                RandomForestRegressor(
                    n_estimators=75,
                    max_features=max_features,
                    min_samples_leaf=leaf,
                    random_state=seed,
                    n_jobs=1,
                ),
            )
        )
        result.append(
            (
                "ExtraTrees",
                params,
                ExtraTreesRegressor(
                    n_estimators=75,
                    max_features=max_features,
                    min_samples_leaf=leaf,
                    random_state=seed,
                    n_jobs=1,
                ),
            )
        )
    for learning_rate, leaf_nodes in itertools.product((0.03, 0.1), (7, 15)):
        params = {"learning_rate": learning_rate, "max_leaf_nodes": leaf_nodes}
        result.append(
            (
                "HistGradientBoosting",
                params,
                HistGradientBoostingRegressor(
                    learning_rate=learning_rate,
                    max_leaf_nodes=leaf_nodes,
                    max_iter=100,
                    l2_regularization=1.0,
                    random_state=seed,
                ),
            )
        )
    return result


def bootstrap_delta(
    y: np.ndarray, prediction: np.ndarray, baseline: np.ndarray
) -> dict[str, float]:
    rng = np.random.default_rng(SEED)
    observed = float(
        np.sqrt(mean_squared_error(y, prediction))
        - np.sqrt(mean_squared_error(y, baseline))
    )
    deltas = np.empty(N_BOOTSTRAP)
    for index in range(N_BOOTSTRAP):
        sampled = rng.integers(0, len(y), size=len(y))
        deltas[index] = (
            np.sqrt(mean_squared_error(y[sampled], prediction[sampled]))
            - np.sqrt(mean_squared_error(y[sampled], baseline[sampled]))
        )
    return {
        "delta_rmse_nm": observed,
        "delta_ci_low_nm": float(np.quantile(deltas, 0.025)),
        "delta_ci_high_nm": float(np.quantile(deltas, 0.975)),
        "bootstrap_replicates": N_BOOTSTRAP,
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    analysis.ACTIVE_FOLD_MAP = analysis.load_fold_manifest(MANIFEST)
    views, groups, raw_spectra = build_grouped_views()
    splits = analysis.grouped_splits(groups, OUTER_FOLDS)
    predictions = np.full(len(groups), np.nan)
    selected_rows: list[dict[str, Any]] = []

    for outer_fold, (train, test) in enumerate(splits, start=1):
        inner = analysis.grouped_splits(
            groups[train],
            min(INNER_FOLDS, len(np.unique(groups[train]))),
        )
        best_score = float("inf")
        best: tuple[str, str, dict[str, Any]] | None = None
        for view_name, features in views.items():
            for model_name, params, estimator in candidates(
                features.shape[1], len(train), SEED + outer_fold
            ):
                fold_scores = []
                for inner_train_rel, inner_valid_rel in inner:
                    inner_train = train[inner_train_rel]
                    inner_valid = train[inner_valid_rel]
                    estimator.fit(features[inner_train], groups[inner_train])
                    prediction = estimator.predict(features[inner_valid]).reshape(-1)
                    _, group_prediction = group_mean_predictions(
                        groups[inner_valid], prediction
                    )
                    group_targets, _ = group_mean_predictions(
                        groups[inner_valid], groups[inner_valid]
                    )
                    fold_scores.append(
                        float(
                            np.sqrt(
                                mean_squared_error(group_targets, group_prediction)
                            )
                        )
                    )
                score = float(np.mean(fold_scores))
                if score < best_score:
                    best_score = score
                    best = (view_name, model_name, params)
        if best is None:
            raise RuntimeError(f"No candidate was selected for outer fold {outer_fold}.")

        view_name, model_name, params = best
        estimator = next(
            candidate
            for name, candidate_params, candidate in candidates(
                views[view_name].shape[1], len(train), SEED + outer_fold
            )
            if name == model_name and candidate_params == params
        )
        estimator.fit(views[view_name][train], groups[train])
        predictions[test] = estimator.predict(views[view_name][test]).reshape(-1)
        n_test_groups = len(np.unique(groups[test]))
        selected_rows.append(
            {
                "outer_fold": outer_fold,
                "model": model_name,
                "view": view_name,
                "parameters": json.dumps(params, sort_keys=True),
                "inner_rmse_nm": best_score,
                "n_train_spectra": len(train),
                "n_test_spectra": len(test),
                "n_train_groups": len(np.unique(groups[train])),
                "n_test_groups": n_test_groups,
            }
        )
        print(
            f"Completed outer fold {outer_fold}/{OUTER_FOLDS}: "
            f"{model_name} on {view_name}, inner RMSE={best_score:.2f} nm",
            flush=True,
        )

    # Evaluate the adaptive PLS baseline on the same held-out diameter groups.
    wavenumbers, _, raw_targets = analysis.read_dataset(DATA)
    baseline_spectrum_prediction = analysis.nested_adaptive_contiguous_summary(
        raw_spectra, wavenumbers, raw_targets, raw_targets
    )[1]
    group_targets, group_prediction = group_mean_predictions(groups, predictions)
    baseline_targets, baseline_group_prediction = group_mean_predictions(
        raw_targets, baseline_spectrum_prediction
    )
    if not np.array_equal(group_targets, baseline_targets):
        raise ValueError("Selected model and PLS baseline produced different groups.")

    metrics = analysis.metrics(group_targets, group_prediction)
    bootstrap_rows = []
    rng = np.random.default_rng(SEED)
    for _ in range(N_BOOTSTRAP):
        sampled = rng.integers(0, len(group_targets), size=len(group_targets))
        bootstrap_rows.append(
            analysis.metrics(group_targets[sampled], group_prediction[sampled])
        )
    intervals = pd.DataFrame(bootstrap_rows).quantile([0.025, 0.975])
    comparison = bootstrap_delta(
        group_targets, group_prediction, baseline_group_prediction
    )

    pd.DataFrame(selected_rows).to_csv(
        OUTPUT / "grouped_regressor_selection.csv", index=False
    )
    pd.DataFrame(
        {
            "diameter_nm": group_targets,
            "prediction_nm": group_prediction,
            "baseline_adaptive_pls_prediction_nm": baseline_group_prediction,
            "residual_nm": group_prediction - group_targets,
        }
    ).to_csv(OUTPUT / "grouped_regressor_predictions.csv", index=False)
    summary = {
        "unit": "equal-weight mean of out-of-fold predictions per exact DLS diameter",
        "n_spectra": int(len(raw_targets)),
        "n_diameter_groups": int(len(group_targets)),
        "models": [
            "PLS",
            "Ridge",
            "RBF-SVR",
            "RandomForest",
            "ExtraTrees",
            "HistGradientBoosting",
        ],
        "views": list(views),
        "nested_selected_model_metrics": metrics,
        "nested_selected_model_rmse_ci_nm": {
            "low": float(intervals.loc[0.025, "rmse_nm"]),
            "high": float(intervals.loc[0.975, "rmse_nm"]),
        },
        "adaptive_pls_group_mean_prediction_metrics": analysis.metrics(
            group_targets, baseline_group_prediction
        ),
        "paired_delta_rmse_vs_adaptive_pls_group_bootstrap": comparison,
        "outer_fold_selections": selected_rows,
        "selection_note": (
            "Each outer fold selected both feature view and regressor only within "
            "its training groups; outer predictions were not used for tuning."
        ),
    }
    (OUTPUT / "grouped_regressor_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
