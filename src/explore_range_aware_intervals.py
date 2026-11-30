"""Evaluate group-level prediction intervals under contiguous size-range holdout."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

import analyze_microgel_raman as analysis
import compare_grouped_regressors as regressors
from explore_size_range_applicability import (
    contiguous_grouped_splits,
    score_group_predictions,
)


ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "results"
OUTER_BLOCKS = 5
INNER_BLOCKS = 3
CALIBRATION_GROUPS = 9
ALPHAS = (0.2, 0.1)


def conformal_radius(scores: np.ndarray, alpha: float) -> float:
    """Return the finite-sample split-conformal absolute-error quantile."""
    ordered = np.sort(np.asarray(scores, dtype=float))
    rank = math.ceil((len(ordered) + 1) * (1.0 - alpha))
    if rank > len(ordered):
        return float("inf")
    return float(ordered[rank - 1])


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    views, groups, _ = regressors.build_grouped_views()
    unique_groups = np.sort(np.unique(groups))
    rng = np.random.default_rng(regressors.SEED)
    prediction_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []

    for outer_fold, (outer_train, outer_test) in enumerate(
        contiguous_grouped_splits(groups, OUTER_BLOCKS), start=1
    ):
        outer_train_groups = np.sort(np.unique(groups[outer_train]))
        if len(outer_train_groups) <= CALIBRATION_GROUPS:
            raise ValueError("Too few outer-training groups for calibration.")
        calibration_groups = np.sort(
            rng.choice(
                outer_train_groups,
                size=CALIBRATION_GROUPS,
                replace=False,
            )
        )
        calibration_mask = np.isin(groups[outer_train], calibration_groups)
        proper_train = outer_train[~calibration_mask]
        calibration = outer_train[calibration_mask]
        proper_groups = np.sort(np.unique(groups[proper_train]))

        inner_splits = contiguous_grouped_splits(
            groups[proper_train],
            min(INNER_BLOCKS, len(proper_groups)),
        )
        best_score = float("inf")
        best: tuple[str, str, dict[str, Any]] | None = None

        for view_name, features in views.items():
            candidates = regressors.candidates(
                features.shape[1], len(proper_train), regressors.SEED + outer_fold
            )
            for model_name, params, estimator in candidates:
                inner_targets = []
                inner_predictions = []
                for inner_train_rel, inner_valid_rel in inner_splits:
                    inner_train = proper_train[inner_train_rel]
                    inner_valid = proper_train[inner_valid_rel]
                    estimator.fit(features[inner_train], groups[inner_train])
                    point_predictions = estimator.predict(
                        features[inner_valid]
                    ).reshape(-1)
                    target_groups, group_predictions, _ = score_group_predictions(
                        groups[inner_valid], point_predictions
                    )
                    inner_targets.append(target_groups)
                    inner_predictions.append(group_predictions)
                score = float(
                    np.sqrt(
                        mean_squared_error(
                            np.concatenate(inner_targets),
                            np.concatenate(inner_predictions),
                        )
                    )
                )
                if score < best_score:
                    best_score = score
                    best = (view_name, model_name, params)

        if best is None:
            raise RuntimeError(f"No candidate selected for outer fold {outer_fold}.")

        view_name, model_name, params = best
        estimator = next(
            candidate
            for name, candidate_params, candidate in regressors.candidates(
                views[view_name].shape[1],
                len(proper_train),
                regressors.SEED + outer_fold,
            )
            if name == model_name and candidate_params == params
        )
        estimator.fit(views[view_name][proper_train], groups[proper_train])
        calibration_point_predictions = estimator.predict(
            views[view_name][calibration]
        ).reshape(-1)
        calibration_targets, calibration_predictions, _ = score_group_predictions(
            groups[calibration], calibration_point_predictions
        )
        calibration_scores = np.abs(calibration_predictions - calibration_targets)
        test_point_predictions = estimator.predict(
            views[view_name][outer_test]
        ).reshape(-1)
        test_groups, test_predictions, _ = score_group_predictions(
            groups[outer_test], test_point_predictions
        )
        calibration_radii = {
            alpha: conformal_radius(calibration_scores, alpha) for alpha in ALPHAS
        }
        outside_training_range = (test_groups < proper_groups.min()) | (
            test_groups > proper_groups.max()
        )
        point_errors = test_predictions - test_groups
        fold_record: dict[str, Any] = {
            "outer_fold": outer_fold,
            "heldout_min_nm": float(test_groups.min()),
            "heldout_max_nm": float(test_groups.max()),
            "n_test_groups": int(len(test_groups)),
            "n_proper_training_groups": int(len(proper_groups)),
            "n_calibration_groups": int(len(calibration_targets)),
            "outside_proper_training_range_groups": int(
                outside_training_range.sum()
            ),
            "model": model_name,
            "view": view_name,
            "parameters": json.dumps(params, sort_keys=True),
            "inner_block_rmse_nm": best_score,
            "point_rmse_nm": float(np.sqrt(np.mean(np.square(point_errors)))),
            "point_bias_nm": float(point_errors.mean()),
            "calibration_mae_nm": float(
                mean_absolute_error(calibration_targets, calibration_predictions)
            ),
        }
        for alpha, radius in calibration_radii.items():
            label = f"{int((1.0 - alpha) * 100)}"
            lower = test_predictions - radius
            upper = test_predictions + radius
            covered = (test_groups >= lower) & (test_groups <= upper)
            fold_record[f"nominal_{label}_coverage"] = float(1.0 - alpha)
            fold_record[f"radius_{label}_nm"] = radius
            fold_record[f"observed_{label}_coverage"] = float(covered.mean())
            fold_record[f"mean_width_{label}_nm"] = float(np.mean(upper - lower))
        fold_rows.append(fold_record)

        for index, (target, prediction) in enumerate(
            zip(test_groups, test_predictions)
        ):
            point_outside = (
                prediction < proper_groups.min()
                or prediction > proper_groups.max()
            )
            row: dict[str, Any] = {
                "outer_fold": outer_fold,
                "diameter_nm": float(target),
                "prediction_nm": float(prediction),
                "residual_nm": float(prediction - target),
                "abs_error_nm": float(abs(prediction - target)),
                "proper_training_min_nm": float(proper_groups.min()),
                "proper_training_max_nm": float(proper_groups.max()),
                "outside_proper_training_range": bool(
                    outside_training_range[index]
                ),
                "point_prediction_outside_training_range": bool(point_outside),
                "model": model_name,
                "view": view_name,
                "calibration_group_count": int(len(calibration_targets)),
            }
            for alpha, radius in calibration_radii.items():
                label = f"{int((1.0 - alpha) * 100)}"
                row[f"lower_{label}_nm"] = float(prediction - radius)
                row[f"upper_{label}_nm"] = float(prediction + radius)
                row[f"covered_{label}"] = bool(
                    target >= prediction - radius and target <= prediction + radius
                )
                row[f"interval_crosses_training_boundary_{label}"] = bool(
                    prediction - radius < proper_groups.min()
                    or prediction + radius > proper_groups.max()
                )
            prediction_rows.append(row)

        print(
            f"Completed interval outer fold {outer_fold}/{OUTER_BLOCKS}: "
            f"{model_name} on {view_name}, "
            f"calibration MAE={fold_record['calibration_mae_nm']:.2f} nm",
            flush=True,
        )

    predictions = pd.DataFrame(prediction_rows).sort_values("diameter_nm")
    fold_summary = pd.DataFrame(fold_rows)
    residuals = predictions["residual_nm"].to_numpy(dtype=float)
    outside = predictions["outside_proper_training_range"].to_numpy(dtype=bool)
    metrics: dict[str, Any] = {
        "n_spectra": int(len(groups)),
        "n_diameter_groups": int(len(unique_groups)),
        "point_rmse_nm": float(np.sqrt(np.mean(np.square(residuals)))),
        "point_mae_nm": float(np.mean(np.abs(residuals))),
        "point_bias_nm": float(np.mean(residuals)),
        "outside_range_groups": int(outside.sum()),
        "outer_fold_selections": fold_rows,
        "intervals": {},
    }
    for alpha in ALPHAS:
        label = f"{int((1.0 - alpha) * 100)}"
        covered = predictions[f"covered_{label}"].to_numpy(dtype=bool)
        warning = predictions[
            f"interval_crosses_training_boundary_{label}"
        ].to_numpy(dtype=bool)
        widths = (
            predictions[f"upper_{label}_nm"].to_numpy(dtype=float)
            - predictions[f"lower_{label}_nm"].to_numpy(dtype=float)
        )
        true_outside = outside
        true_inside = ~outside
        true_positive = int(np.sum(warning & true_outside))
        false_negative = int(np.sum(~warning & true_outside))
        false_positive = int(np.sum(warning & true_inside))
        true_negative = int(np.sum(~warning & true_inside))
        metrics["intervals"][label] = {
            "nominal_coverage": float(1.0 - alpha),
            "observed_group_coverage": float(covered.mean()),
            "observed_edge_group_coverage": (
                float(covered[outside].mean()) if outside.any() else None
            ),
            "observed_in_range_group_coverage": (
                float(covered[~outside].mean()) if (~outside).any() else None
            ),
            "mean_width_nm": float(widths.mean()),
            "median_width_nm": float(np.median(widths)),
            "support_boundary_warning": {
                "rule": (
                    "Flag if the prediction interval extends below or above "
                    "the proper-training diameter range."
                ),
                "true_positive": true_positive,
                "false_positive": false_positive,
                "false_negative": false_negative,
                "true_negative": true_negative,
                "sensitivity": (
                    float(true_positive / (true_positive + false_negative))
                    if true_positive + false_negative
                    else None
                ),
                "specificity": (
                    float(true_negative / (true_negative + false_positive))
                    if true_negative + false_positive
                    else None
                ),
            },
            "calibration_radius_by_fold_nm": fold_summary[
                f"radius_{label}_nm"
            ].tolist(),
        }
    metrics["interpretation_note"] = (
        "Intervals are split-conformal at the diameter-group level under "
        "exchangeability. Contiguous held-out ranges intentionally violate that "
        "assumption when they are outside the training range, so measured coverage "
        "is a stress test, not a coverage guarantee."
    )

    predictions.to_csv(
        OUTPUT / "range_aware_interval_predictions.csv", index=False
    )
    fold_summary.to_csv(OUTPUT / "range_aware_interval_selection.csv", index=False)
    (OUTPUT / "range_aware_interval_summary.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
