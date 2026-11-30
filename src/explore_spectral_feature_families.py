"""Explore broad-range and scale-aware Raman features under nested grouped CV."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.cross_decomposition import PLSRegression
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
PREVIOUS_PREDICTIONS = OUTPUT / "grouped_regressor_predictions.csv"
SEED = 42
OUTER_FOLDS = 5
INNER_FOLDS = 4
N_BOOTSTRAP = 2000


def _summary(
    spectra: np.ndarray,
    wavenumbers: np.ndarray,
    bounds: tuple[float, float],
    n_bins: int,
) -> np.ndarray:
    return analysis.envelope_summary_view(
        spectra, wavenumbers, bounds, n_bins=n_bins
    )[1]


def _derivative_summary(
    spectra: np.ndarray, wavenumbers: np.ndarray, n_bins: int
) -> np.ndarray:
    mask = (wavenumbers >= 100.0) & (wavenumbers <= 3425.0)
    wn = wavenumbers[mask]
    signal = spectra[:, mask]
    derivative = savgol_filter(
        signal,
        window_length=11,
        polyorder=2,
        deriv=1,
        delta=float(np.median(np.diff(wn))),
        axis=1,
    )
    edges = np.linspace(0, derivative.shape[1], n_bins + 1, dtype=int)
    columns = []
    for left, right in zip(edges[:-1], edges[1:]):
        local = derivative[:, left:right]
        columns.extend([local.mean(axis=1), local.std(axis=1)])
    return np.column_stack(columns)


def _regional_moments(
    spectra: np.ndarray, wavenumbers: np.ndarray
) -> np.ndarray:
    bounds = ((100.0, 800.0), (800.0, 1850.0), (1850.0, 3425.0))
    features = []
    total_area = np.zeros(len(spectra))
    region_values = []
    for low, high in bounds:
        mask = (wavenumbers >= low) & (wavenumbers < high)
        wn = wavenumbers[mask]
        signal = spectra[:, mask]
        magnitude = np.abs(signal)
        weight = np.maximum(magnitude.sum(axis=1), np.finfo(float).eps)
        centroid = (magnitude * wn).sum(axis=1) / weight
        spread = np.sqrt(
            (magnitude * (wn - centroid[:, None]) ** 2).sum(axis=1) / weight
        )
        area = analysis._trapezoid(magnitude, wn, axis=1)
        total_area += area
        region_values.append(
            [
                area,
                analysis._trapezoid(signal, wn, axis=1),
                signal.mean(axis=1),
                signal.std(axis=1),
                np.quantile(magnitude, 0.9, axis=1),
                np.ptp(signal, axis=1),
                centroid,
                spread,
            ]
        )
    for values in region_values:
        features.extend(values)
    for values in region_values:
        features.append(
            np.divide(
                values[0],
                np.maximum(total_area, np.finfo(float).eps),
            )
        )
    return np.column_stack(features)


def build_feature_families() -> tuple[dict[str, np.ndarray], np.ndarray]:
    wavenumbers, spectra, targets = analysis.read_dataset(DATA)
    features = {
        "baseline_100_1850_summary24": _summary(
            spectra, wavenumbers, (100.0, 1850.0), 24
        ),
        "global_100_3425_summary48": _summary(
            spectra, wavenumbers, (100.0, 3425.0), 48
        ),
        "split_100_1850_plus_1850_3425": np.concatenate(
            [
                _summary(spectra, wavenumbers, (100.0, 1850.0), 24),
                _summary(spectra, wavenumbers, (1850.0, 3425.0), 24),
            ],
            axis=1,
        ),
        "high_1850_3425_summary24": _summary(
            spectra, wavenumbers, (1850.0, 3425.0), 24
        ),
        "relative_global_summary48": _summary(
            spectra
            / np.maximum(
                np.abs(spectra[:, (wavenumbers >= 100.0) & (wavenumbers <= 3425.0)]).sum(
                    axis=1, keepdims=True
                ),
                np.finfo(float).eps,
            ),
            wavenumbers,
            (100.0, 3425.0),
            48,
        ),
        "global_derivative_summary48": _derivative_summary(
            spectra, wavenumbers, 48
        ),
        "regional_moments_and_area_ratios": _regional_moments(
            spectra, wavenumbers
        ),
    }
    return features, targets


def candidates(
    n_features: int, n_train: int, seed: int
) -> list[tuple[str, dict[str, Any], Any]]:
    result: list[tuple[str, dict[str, Any], Any]] = []
    for components in (2, 4, 8):
        count = min(components, n_features, n_train - 1)
        result.append(
            (
                "PLS",
                {"n_components": count},
                make_pipeline(
                    StandardScaler(),
                    PLSRegression(n_components=count, scale=False, max_iter=1000),
                ),
            )
        )
    for alpha in (0.1, 1.0, 10.0, 100.0):
        result.append(
            (
                "Ridge",
                {"alpha": alpha},
                make_pipeline(StandardScaler(), Ridge(alpha=alpha)),
            )
        )
    for c_value in (10.0, 100.0):
        result.append(
            (
                "RBF-SVR",
                {"C": c_value, "epsilon": 20.0, "gamma": "scale"},
                make_pipeline(
                    StandardScaler(),
                    SVR(
                        C=c_value,
                        epsilon=20.0,
                        gamma="scale",
                        kernel="rbf",
                    ),
                ),
            )
        )
    return result


def group_mean_predictions(
    groups: np.ndarray, predictions: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    unique_groups = np.unique(groups)
    means = np.asarray(
        [predictions[groups == group].mean() for group in unique_groups]
    )
    return unique_groups, means


def paired_bootstrap_delta(
    targets: np.ndarray, prediction: np.ndarray, reference: np.ndarray
) -> dict[str, float]:
    rng = np.random.default_rng(SEED)
    observed = float(
        np.sqrt(mean_squared_error(targets, prediction))
        - np.sqrt(mean_squared_error(targets, reference))
    )
    deltas = np.empty(N_BOOTSTRAP)
    for index in range(N_BOOTSTRAP):
        sample = rng.integers(0, len(targets), size=len(targets))
        deltas[index] = (
            np.sqrt(mean_squared_error(targets[sample], prediction[sample]))
            - np.sqrt(mean_squared_error(targets[sample], reference[sample]))
        )
    return {
        "delta_rmse_nm": observed,
        "ci_low_nm": float(np.quantile(deltas, 0.025)),
        "ci_high_nm": float(np.quantile(deltas, 0.975)),
        "bootstrap_replicates": N_BOOTSTRAP,
    }


def metric_interval(
    targets: np.ndarray, prediction: np.ndarray
) -> dict[str, float]:
    rng = np.random.default_rng(SEED)
    rows = []
    for _ in range(N_BOOTSTRAP):
        sample = rng.integers(0, len(targets), size=len(targets))
        rows.append(analysis.metrics(targets[sample], prediction[sample]))
    quantiles = pd.DataFrame(rows).quantile([0.025, 0.975])
    return {
        "rmse_low_nm": float(quantiles.loc[0.025, "rmse_nm"]),
        "rmse_high_nm": float(quantiles.loc[0.975, "rmse_nm"]),
    }


def main() -> None:
    analysis.ACTIVE_FOLD_MAP = analysis.load_fold_manifest(MANIFEST)
    feature_families, groups = build_feature_families()
    splits = analysis.grouped_splits(groups, OUTER_FOLDS)
    predictions = np.full(len(groups), np.nan)
    selections = []

    for outer_fold, (train, test) in enumerate(splits, start=1):
        inner = analysis.grouped_splits(
            groups[train],
            min(INNER_FOLDS, len(np.unique(groups[train]))),
        )
        best_score = float("inf")
        best: tuple[str, str, dict[str, Any]] | None = None
        for feature_name, matrix in feature_families.items():
            for model_name, params, estimator in candidates(
                matrix.shape[1], len(train), SEED + outer_fold
            ):
                fold_scores = []
                for inner_train_rel, inner_valid_rel in inner:
                    inner_train = train[inner_train_rel]
                    inner_valid = train[inner_valid_rel]
                    estimator.fit(matrix[inner_train], groups[inner_train])
                    prediction = estimator.predict(matrix[inner_valid]).reshape(-1)
                    group_targets, group_prediction = group_mean_predictions(
                        groups[inner_valid], prediction
                    )
                    fold_scores.append(
                        float(
                            np.sqrt(
                                mean_squared_error(
                                    group_targets, group_prediction
                                )
                            )
                        )
                    )
                score = float(np.mean(fold_scores))
                if score < best_score:
                    best_score = score
                    best = (feature_name, model_name, params)
        if best is None:
            raise RuntimeError(f"No candidate selected for outer fold {outer_fold}.")
        feature_name, model_name, params = best
        estimator = next(
            estimator
            for candidate_name, candidate_params, estimator in candidates(
                feature_families[feature_name].shape[1],
                len(train),
                SEED + outer_fold,
            )
            if candidate_name == model_name and candidate_params == params
        )
        estimator.fit(feature_families[feature_name][train], groups[train])
        predictions[test] = estimator.predict(
            feature_families[feature_name][test]
        ).reshape(-1)
        selections.append(
            {
                "outer_fold": outer_fold,
                "feature_family": feature_name,
                "model": model_name,
                "parameters": json.dumps(params, sort_keys=True),
                "inner_group_rmse_nm": best_score,
                "n_test_groups": len(np.unique(groups[test])),
            }
        )
        print(
            f"Completed outer fold {outer_fold}/{OUTER_FOLDS}: "
            f"{feature_name} + {model_name}, inner RMSE={best_score:.2f} nm",
            flush=True,
        )

    target_groups, group_prediction = group_mean_predictions(groups, predictions)
    wavenumbers, spectra, raw_targets = analysis.read_dataset(DATA)
    baseline_prediction = analysis.nested_adaptive_contiguous_summary(
        spectra, wavenumbers, raw_targets, raw_targets
    )[1]
    baseline_groups, baseline_group_prediction = group_mean_predictions(
        raw_targets, baseline_prediction
    )
    previous = pd.read_csv(PREVIOUS_PREDICTIONS)
    previous = previous.sort_values("diameter_nm")
    if not (
        np.array_equal(target_groups, baseline_groups)
        and np.array_equal(
            target_groups, previous["diameter_nm"].to_numpy(dtype=float)
        )
    ):
        raise ValueError("Reference predictions do not match the held-out groups.")
    previous_prediction = previous["prediction_nm"].to_numpy(dtype=float)
    metrics = analysis.metrics(target_groups, group_prediction)
    summary = {
        "unit": "equal-weight mean of out-of-fold predictions per exact DLS diameter",
        "n_spectra": int(len(raw_targets)),
        "n_diameter_groups": int(len(target_groups)),
        "feature_families": {
            name: int(matrix.shape[1]) for name, matrix in feature_families.items()
        },
        "models": ["PLS", "Ridge", "RBF-SVR"],
        "nested_selected_metrics": metrics,
        "nested_selected_rmse_interval_nm": metric_interval(
            target_groups, group_prediction
        ),
        "adaptive_pls_reference_metrics": analysis.metrics(
            target_groups, baseline_group_prediction
        ),
        "adaptive_pls_paired_delta": paired_bootstrap_delta(
            target_groups, group_prediction, baseline_group_prediction
        ),
        "previous_compact_model_selection_metrics": analysis.metrics(
            target_groups, previous_prediction
        ),
        "previous_compact_model_paired_delta": paired_bootstrap_delta(
            target_groups, group_prediction, previous_prediction
        ),
        "outer_fold_selections": selections,
        "feature_selection_note": (
            "Feature family and estimator were selected only in inner grouped CV; "
            "outer predictions were not used for selection."
        ),
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(selections).to_csv(
        OUTPUT / "spectral_feature_family_selection.csv", index=False
    )
    pd.DataFrame(
        {
            "diameter_nm": target_groups,
            "prediction_nm": group_prediction,
            "adaptive_pls_prediction_nm": baseline_group_prediction,
            "previous_model_prediction_nm": previous_prediction,
            "residual_nm": group_prediction - target_groups,
        }
    ).to_csv(OUTPUT / "spectral_feature_family_predictions.csv", index=False)
    (OUTPUT / "spectral_feature_family_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
