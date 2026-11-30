"""Exploratory spectral-domain warnings on the existing range stress test."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

import compare_grouped_regressors as regressors
from explore_range_aware_intervals import (
    CALIBRATION_GROUPS,
    OUTER_BLOCKS,
    conformal_radius,
)
from explore_size_range_applicability import contiguous_grouped_splits


ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "results"
N_COMPONENTS = 5
ERROR_THRESHOLD_NM = 50.0
CALIBRATION_RANK = 8


def spectral_scores(
    train: np.ndarray, calibration: np.ndarray, test: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Fit scaling and PCA on proper training groups; score calibration and test."""
    scaler = StandardScaler().fit(train)
    train_scaled = scaler.transform(train)
    pca = PCA(n_components=N_COMPONENTS, svd_solver="full").fit(train_scaled)
    if np.any(pca.explained_variance_ <= 0):
        raise ValueError("PCA contains a non-positive retained variance.")

    def score(data: np.ndarray) -> np.ndarray:
        scaled = scaler.transform(data)
        coordinates = pca.transform(scaled)
        leverage = np.sum(coordinates**2 / pca.explained_variance_, axis=1)
        residual = scaled - pca.inverse_transform(coordinates)
        q_residual = np.sum(residual**2, axis=1)
        return np.column_stack((leverage, q_residual))

    return score(calibration), score(test)


def warning_thresholds(scores: np.ndarray) -> np.ndarray:
    """Use the eighth ordered score among nine independent calibration groups."""
    if scores.shape != (CALIBRATION_GROUPS, 2):
        raise ValueError("Expected nine calibration groups and two scores.")
    return np.sort(scores, axis=0)[CALIBRATION_RANK - 1]


def summarize(frame: pd.DataFrame, column: str) -> dict:
    warning = frame[column].to_numpy(dtype=bool)
    errors = frame["abs_error_nm"].to_numpy(dtype=float)
    high_error = errors > ERROR_THRESHOLD_NM
    result = {}
    for label, mask in (("flagged", warning), ("unflagged", ~warning)):
        subset = errors[mask]
        result[label] = {
            "n": int(len(subset)),
            "mae_nm": float(subset.mean()) if len(subset) else None,
            "rmse_nm": float(np.sqrt(np.mean(subset**2))) if len(subset) else None,
            "errors_over_50_nm": int(np.sum(subset > ERROR_THRESHOLD_NM)),
        }
    result["high_error_sensitivity"] = (
        float(np.mean(warning[high_error])) if high_error.any() else None
    )
    result["low_error_specificity"] = (
        float(np.mean(~warning[~high_error])) if (~high_error).any() else None
    )
    return result


def main() -> None:
    views, groups, _ = regressors.build_grouped_views()
    features = views["contiguous_100_1850"]
    rng = np.random.default_rng(regressors.SEED)
    existing = pd.read_csv(OUTPUT / "range_aware_interval_predictions.csv")
    selections = pd.read_csv(OUTPUT / "range_aware_interval_selection.csv")
    if existing.duplicated(["outer_fold", "diameter_nm"]).any():
        raise ValueError("Duplicate group predictions in the interval results.")
    rows = []
    fold_details = []

    for fold, (outer_train, outer_test) in enumerate(
        contiguous_grouped_splits(groups, OUTER_BLOCKS), start=1
    ):
        outer_groups = np.sort(np.unique(groups[outer_train]))
        calibration_groups = np.sort(
            rng.choice(outer_groups, size=CALIBRATION_GROUPS, replace=False)
        )
        training_groups = np.setdiff1d(outer_groups, calibration_groups)
        test_groups = np.sort(np.unique(groups[outer_test]))

        def means(group_values: np.ndarray) -> np.ndarray:
            return np.stack([features[groups == group].mean(axis=0) for group in group_values])

        calibration_scores, test_scores = spectral_scores(
            means(training_groups), means(calibration_groups), means(test_groups)
        )
        thresholds = warning_thresholds(calibration_scores)
        fold_existing = existing[existing["outer_fold"] == fold].sort_values("diameter_nm")
        if not np.array_equal(fold_existing["diameter_nm"].to_numpy(), test_groups):
            raise ValueError(f"Existing predictions do not match test groups in fold {fold}.")
        if not (
            np.all(fold_existing["proper_training_min_nm"] == training_groups.min())
            and np.all(fold_existing["proper_training_max_nm"] == training_groups.max())
        ):
            raise ValueError(f"Proper-training boundaries differ in fold {fold}.")
        selection = selections.loc[selections["outer_fold"] == fold]
        if len(selection) != 1:
            raise ValueError(f"Expected exactly one model selection for fold {fold}.")
        selected = selection.iloc[0]
        params = json.loads(selected["parameters"])
        view = views[selected["view"]]
        estimator = next(
            candidate
            for name, candidate_params, candidate in regressors.candidates(
                view.shape[1], int(np.isin(groups, training_groups).sum()),
                regressors.SEED + fold,
            )
            if name == selected["model"] and candidate_params == params
        )
        training_mask = np.isin(groups, training_groups)
        calibration_mask = np.isin(groups, calibration_groups)
        estimator.fit(view[training_mask], groups[training_mask])
        calibration_targets, calibration_predictions = regressors.group_mean_predictions(
            groups[calibration_mask], estimator.predict(view[calibration_mask]).reshape(-1)
        )
        _, reproduced_predictions = regressors.group_mean_predictions(
            groups[outer_test], estimator.predict(view[outer_test]).reshape(-1)
        )
        calibration_errors = np.abs(calibration_targets - calibration_predictions)
        if not (
            np.allclose(reproduced_predictions, fold_existing["prediction_nm"], rtol=1e-8, atol=1e-6)
            and np.isclose(conformal_radius(calibration_errors, 0.2), selected["radius_80_nm"], rtol=1e-8, atol=1e-6)
            and np.isclose(conformal_radius(calibration_errors, 0.1), selected["radius_90_nm"], rtol=1e-8, atol=1e-6)
        ):
            raise ValueError(f"Existing model predictions or calibration radii differ in fold {fold}.")
        fold_details.append({
            "outer_fold": fold,
            "proper_training_groups_nm": training_groups.tolist(),
            "calibration_groups_nm": calibration_groups.tolist(),
            "leverage_threshold": float(thresholds[0]),
            "q_threshold": float(thresholds[1]),
        })
        for (_, prediction), target, scores in zip(
            fold_existing.iterrows(), test_groups, test_scores
        ):
            leverage_warning, q_warning = scores > thresholds
            rows.append({
                "outer_fold": fold,
                "diameter_nm": float(target),
                "prediction_nm": float(prediction["prediction_nm"]),
                "abs_error_nm": float(prediction["abs_error_nm"]),
                "outside_proper_training_range": bool(prediction["outside_proper_training_range"]),
                "range_warning_80": bool(prediction["interval_crosses_training_boundary_80"]),
                "leverage": float(scores[0]),
                "q_residual": float(scores[1]),
                "leverage_warning": bool(leverage_warning),
                "q_warning": bool(q_warning),
                "spectral_warning": bool(leverage_warning or q_warning),
            })

    predictions = pd.DataFrame(rows).sort_values("diameter_nm")
    if len(predictions) != len(np.unique(groups)):
        raise ValueError("Not every target group has exactly one test prediction.")
    predictions["combined_warning"] = (
        predictions["spectral_warning"] | predictions["range_warning_80"]
    )
    summary = {
        "protocol": (
            "Exploratory fixed 100-1850 cm-1 RB envelope-summary representation; "
            "group mean features; proper-training StandardScaler and five-component "
            "PCA; separate nine-group calibration set with eighth order-statistic "
            "thresholds for each score; contiguous held-out predictions from the "
            "existing split-conformal stress test. No guarantee under range shift."
        ),
        "error_threshold_nm": ERROR_THRESHOLD_NM,
        "folds": fold_details,
        "all_groups": {
            name: summarize(predictions, name)
            for name in ("leverage_warning", "q_warning", "spectral_warning", "range_warning_80", "combined_warning")
        },
        "in_range_groups": summarize(
            predictions[~predictions["outside_proper_training_range"]], "spectral_warning"
        ),
        "outside_range_groups": summarize(
            predictions[predictions["outside_proper_training_range"]], "spectral_warning"
        ),
        "quadrants": {},
        "score_error_spearman": {},
    }
    for spectral in (False, True):
        for boundary in (False, True):
            mask = (predictions["spectral_warning"] == spectral) & (
                predictions["range_warning_80"] == boundary
            )
            subset = predictions[mask]
            summary["quadrants"][f"spectral_{int(spectral)}_range_{int(boundary)}"] = {
                "n": int(len(subset)),
                "mae_nm": float(subset["abs_error_nm"].mean()) if len(subset) else None,
            }
    for name in ("leverage", "q_residual"):
        normalized = predictions[name].to_numpy() / np.asarray(
            [fold_details[fold - 1][f"{'leverage' if name == 'leverage' else 'q'}_threshold"]
             for fold in predictions["outer_fold"]]
        )
        summary["score_error_spearman"][name] = float(
            spearmanr(normalized, predictions["abs_error_nm"]).statistic
        )
    predictions.to_csv(OUTPUT / "spectral_applicability_predictions.csv", index=False)
    (OUTPUT / "spectral_applicability_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in summary.items() if key != "folds"}, indent=2))


if __name__ == "__main__":
    main()
