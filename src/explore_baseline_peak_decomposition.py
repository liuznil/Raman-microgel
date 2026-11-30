"""Test baseline-retaining Raman features with nested diameter-grouped CV."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.linalg import solve_banded
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import analyze_microgel_raman as analysis


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "ramanbench" / "microgel_size_raw_global" / "data" / "train-00000-of-00001.parquet"
MANIFEST = ROOT / "cv_fold_manifest.json"
OUTPUT = ROOT / "results"
PREVIOUS_PREDICTIONS = OUTPUT / "grouped_regressor_predictions.csv"
SEED = 42
OUTER_FOLDS = 5
INNER_FOLDS = 4
N_BOOTSTRAP = 2000
ASYLS_LAMBDAS = (1e6, 1e8)
ASYLS_ASYMMETRY = 0.01
N_BINS = 48


def _penalty_bands(n_points: int) -> np.ndarray:
    if n_points < 4:
        raise ValueError("AsLS requires at least four spectral points.")
    main = np.r_[1.0, 5.0, np.full(n_points - 4, 6.0), 5.0, 1.0]
    off_one = np.r_[-2.0, np.full(n_points - 3, -4.0), -2.0]
    off_two = np.ones(n_points - 2)
    bands = np.zeros((5, n_points))
    bands[0, 2:] = off_two
    bands[1, 1:] = off_one
    bands[2] = main
    bands[3, :-1] = off_one
    bands[4, :-2] = off_two
    return bands


def asls_baseline(
    signal: np.ndarray,
    penalty_bands: np.ndarray,
    smoothness: float,
    asymmetry: float = ASYLS_ASYMMETRY,
    max_iterations: int = 15,
    tolerance: float = 1e-3,
) -> np.ndarray:
    weights = np.ones(signal.size)
    baseline = signal.copy()
    for _ in range(max_iterations):
        system = smoothness * penalty_bands
        system[2] += weights
        updated = solve_banded(
            (2, 2),
            system,
            weights * signal,
            overwrite_ab=True,
            check_finite=False,
        )
        new_weights = np.where(signal > updated, asymmetry, 1.0 - asymmetry)
        relative_change = np.linalg.norm(updated - baseline) / (
            np.linalg.norm(baseline) + np.finfo(float).eps
        )
        baseline = updated
        weights = new_weights
        if relative_change < tolerance:
            break
    if not np.isfinite(baseline).all():
        raise FloatingPointError("AsLS produced a non-finite baseline.")
    return baseline


def build_decomposition_views() -> tuple[dict[str, np.ndarray], np.ndarray]:
    wavenumbers, spectra, targets = analysis.read_dataset(DATA)
    mask = (wavenumbers >= 100.0) & (wavenumbers <= 3425.0)
    wn = wavenumbers[mask]
    raw = spectra[:, mask]
    penalty = _penalty_bands(raw.shape[1])
    views: dict[str, np.ndarray] = {}

    for smoothness in ASYLS_LAMBDAS:
        baseline = np.vstack(
            [
                asls_baseline(
                    spectrum,
                    penalty,
                    smoothness,
                )
                for spectrum in raw
            ]
        )
        residual = raw - baseline
        positive_peaks = np.maximum(residual, 0.0)
        baseline_features = analysis.envelope_summary_view(
            baseline, wn, (100.0, 3425.0), n_bins=N_BINS
        )[1]
        residual_features = analysis.envelope_summary_view(
            residual, wn, (100.0, 3425.0), n_bins=N_BINS
        )[1]
        peak_features = analysis.envelope_summary_view(
            positive_peaks, wn, (100.0, 3425.0), n_bins=N_BINS
        )[1]
        tag = f"asls_lambda_{smoothness:.0e}"
        views[f"{tag}_baseline_only"] = baseline_features
        views[f"{tag}_signed_residual_only"] = residual_features
        views[f"{tag}_positive_peaks_only"] = peak_features
        views[f"{tag}_baseline_plus_signed_residual"] = np.concatenate(
            [baseline_features, residual_features], axis=1
        )
        views[f"{tag}_baseline_plus_positive_peaks"] = np.concatenate(
            [baseline_features, peak_features], axis=1
        )
    return views, targets


def candidates(n_features: int, n_train: int) -> list[tuple[str, dict[str, Any], Any]]:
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


def rmse_interval(targets: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    rng = np.random.default_rng(SEED)
    values = np.empty(N_BOOTSTRAP)
    for index in range(N_BOOTSTRAP):
        sample = rng.integers(0, len(targets), size=len(targets))
        values[index] = np.sqrt(
            mean_squared_error(targets[sample], prediction[sample])
        )
    return {
        "low_nm": float(np.quantile(values, 0.025)),
        "high_nm": float(np.quantile(values, 0.975)),
    }


def main() -> None:
    analysis.ACTIVE_FOLD_MAP = analysis.load_fold_manifest(MANIFEST)
    views, groups = build_decomposition_views()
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
        for view_name, matrix in views.items():
            for model_name, params, estimator in candidates(
                matrix.shape[1], len(train)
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
                    best = (view_name, model_name, params)
        if best is None:
            raise RuntimeError(f"No candidate selected for outer fold {outer_fold}.")
        view_name, model_name, params = best
        estimator = next(
            estimator
            for candidate_name, candidate_params, estimator in candidates(
                views[view_name].shape[1], len(train)
            )
            if candidate_name == model_name and candidate_params == params
        )
        estimator.fit(views[view_name][train], groups[train])
        predictions[test] = estimator.predict(views[view_name][test]).reshape(-1)
        selections.append(
            {
                "outer_fold": outer_fold,
                "selected_view": view_name,
                "model": model_name,
                "parameters": json.dumps(params, sort_keys=True),
                "inner_group_rmse_nm": best_score,
                "n_test_groups": len(np.unique(groups[test])),
            }
        )
        print(
            f"Completed outer fold {outer_fold}/{OUTER_FOLDS}: "
            f"{view_name} + {model_name}, inner RMSE={best_score:.2f} nm",
            flush=True,
        )

    target_groups, group_prediction = group_mean_predictions(groups, predictions)
    previous = pd.read_csv(PREVIOUS_PREDICTIONS).sort_values("diameter_nm")
    if not np.array_equal(
        target_groups, previous["diameter_nm"].to_numpy(dtype=float)
    ):
        raise ValueError("Reference predictions do not match the held-out groups.")
    previous_prediction = previous["prediction_nm"].to_numpy(dtype=float)
    adaptive_prediction = previous[
        "baseline_adaptive_pls_prediction_nm"
    ].to_numpy(dtype=float)
    summary = {
        "unit": "equal-weight mean of out-of-fold predictions per exact DLS diameter",
        "n_spectra": int(len(groups)),
        "n_diameter_groups": int(len(target_groups)),
        "asls_parameters": {
            "smoothness_candidates": list(ASYLS_LAMBDAS),
            "asymmetry": ASYLS_ASYMMETRY,
            "max_iterations": 15,
            "convergence_tolerance": 1e-3,
            "summary_bins_per_channel": N_BINS,
        },
        "candidate_feature_views": list(views),
        "nested_selected_metrics": analysis.metrics(
            target_groups, group_prediction
        ),
        "nested_selected_rmse_interval": rmse_interval(
            target_groups, group_prediction
        ),
        "paired_delta_vs_previous_compact_selector": paired_bootstrap_delta(
            target_groups, group_prediction, previous_prediction
        ),
        "paired_delta_vs_adaptive_pls": paired_bootstrap_delta(
            target_groups, group_prediction, adaptive_prediction
        ),
        "outer_fold_selections": selections,
        "interpretation_note": (
            "This tests whether retaining estimated baseline and peak-residual "
            "channels improves prediction; it does not validate a physical "
            "baseline/peak assignment."
        ),
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(selections).to_csv(
        OUTPUT / "baseline_peak_selection.csv", index=False
    )
    pd.DataFrame(
        {
            "diameter_nm": target_groups,
            "prediction_nm": group_prediction,
            "previous_model_prediction_nm": previous_prediction,
            "adaptive_pls_prediction_nm": adaptive_prediction,
            "residual_nm": group_prediction - target_groups,
        }
    ).to_csv(OUTPUT / "baseline_peak_predictions.csv", index=False)
    (OUTPUT / "baseline_peak_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
