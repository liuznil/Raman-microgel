"""Nested validation of Raman size prediction across contiguous diameter ranges."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_squared_error

import analyze_microgel_raman as analysis
import compare_grouped_regressors as regressors


ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "results"
OUTER_BLOCKS = 5
INNER_BLOCKS = 4
N_BOOTSTRAP = 2000


def contiguous_grouped_splits(
    groups: np.ndarray,
    n_splits: int,
    reference_groups: np.ndarray | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split sorted unique target groups into contiguous held-out blocks."""
    unique_groups = np.sort(np.unique(groups))
    if n_splits < 2 or n_splits > len(unique_groups):
        raise ValueError("n_splits must be between 2 and the number of groups.")

    splits = []
    ordered_reference = (
        unique_groups
        if reference_groups is None
        else np.sort(np.unique(reference_groups))
    )
    test_group_blocks = [
        np.intersect1d(block, unique_groups)
        for block in np.array_split(ordered_reference, n_splits)
    ]
    test_group_blocks = [block for block in test_group_blocks if len(block)]
    if len(test_group_blocks) != n_splits:
        raise ValueError("The reference range produced an empty validation block.")
    heldout_groups = np.concatenate(test_group_blocks)
    if not np.array_equal(np.sort(heldout_groups), unique_groups):
        raise RuntimeError("Contiguous blocks do not cover groups exactly once.")

    for test_groups in test_group_blocks:
        test = np.flatnonzero(np.isin(groups, test_groups))
        train = np.flatnonzero(~np.isin(groups, test_groups))
        if np.intersect1d(groups[train], groups[test]).size:
            raise RuntimeError("A target group appears in both train and test.")
        splits.append((train, test))
    return splits


def score_group_predictions(
    groups: np.ndarray, predictions: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    target_groups, group_predictions = regressors.group_mean_predictions(
        groups, predictions
    )
    group_targets, _ = regressors.group_mean_predictions(groups, groups)
    score = float(np.sqrt(mean_squared_error(group_targets, group_predictions)))
    return target_groups, group_predictions, score


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    views, groups, _ = regressors.build_grouped_views()
    unique_groups = np.sort(np.unique(groups))
    predictions = np.full(len(unique_groups), np.nan)
    nearest_train_gaps = np.full(len(unique_groups), np.nan)
    prediction_rows: list[dict[str, Any]] = []
    selection_rows: list[dict[str, Any]] = []

    outer_splits = contiguous_grouped_splits(groups, OUTER_BLOCKS)
    for outer_fold, (train, test) in enumerate(outer_splits, start=1):
        inner_splits = contiguous_grouped_splits(
            groups[train],
            min(INNER_BLOCKS, len(np.unique(groups[train]))),
            reference_groups=unique_groups,
        )
        best_score = float("inf")
        best: tuple[str, str, dict[str, Any]] | None = None

        for view_name, features in views.items():
            candidates = regressors.candidates(
                features.shape[1], len(train), regressors.SEED + outer_fold
            )
            for model_name, params, estimator in candidates:
                inner_targets = []
                inner_predictions = []
                for inner_train_rel, inner_valid_rel in inner_splits:
                    inner_train = train[inner_train_rel]
                    inner_valid = train[inner_valid_rel]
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
                views[view_name].shape[1], len(train), regressors.SEED + outer_fold
            )
            if name == model_name and candidate_params == params
        )
        estimator.fit(views[view_name][train], groups[train])
        point_predictions = estimator.predict(views[view_name][test]).reshape(-1)
        test_groups, group_predictions, _ = score_group_predictions(
            groups[test], point_predictions
        )
        train_groups = np.unique(groups[train])
        nearest_gaps = np.asarray(
            [np.min(np.abs(train_groups - group)) for group in test_groups]
        )
        group_indices = np.searchsorted(unique_groups, test_groups)
        predictions[group_indices] = group_predictions
        nearest_train_gaps[group_indices] = nearest_gaps
        outside_range = (test_groups < train_groups.min()) | (
            test_groups > train_groups.max()
        )
        residuals = group_predictions - test_groups
        selection_rows.append(
            {
                "outer_fold": outer_fold,
                "heldout_min_nm": float(test_groups.min()),
                "heldout_max_nm": float(test_groups.max()),
                "n_test_groups": int(len(test_groups)),
                "outside_training_range_groups": int(outside_range.sum()),
                "max_nearest_training_gap_nm": float(nearest_gaps.max()),
                "model": model_name,
                "view": view_name,
                "parameters": json.dumps(params, sort_keys=True),
                "inner_block_rmse_nm": best_score,
                "outer_rmse_nm": float(np.sqrt(np.mean(np.square(residuals)))),
                "outer_bias_nm": float(residuals.mean()),
            }
        )
        for group, prediction, gap in zip(
            test_groups, group_predictions, nearest_gaps
        ):
            prediction_rows.append(
                {
                    "outer_fold": outer_fold,
                    "diameter_nm": float(group),
                    "prediction_nm": float(prediction),
                    "residual_nm": float(prediction - group),
                    "abs_error_nm": float(abs(prediction - group)),
                    "nearest_train_diameter_gap_nm": float(gap),
                    "outside_training_range": bool(
                        group < train_groups.min() or group > train_groups.max()
                    ),
                    "model": model_name,
                    "view": view_name,
                }
            )
        print(
            f"Completed contiguous outer fold {outer_fold}/{OUTER_BLOCKS}: "
            f"{model_name} on {view_name}, "
            f"outer RMSE={selection_rows[-1]['outer_rmse_nm']:.2f} nm",
            flush=True,
        )

    if np.isnan(predictions).any() or np.isnan(nearest_train_gaps).any():
        raise RuntimeError("Some diameter groups lack an outer-fold prediction.")

    residuals = predictions - unique_groups
    records = pd.DataFrame(prediction_rows).sort_values("diameter_nm")
    edge = records["outer_fold"].isin([1, OUTER_BLOCKS]).to_numpy()
    interior = ~edge
    baseline_path = OUTPUT / "grouped_regressor_predictions.csv"
    baseline = pd.read_csv(baseline_path).sort_values("diameter_nm")
    if not np.array_equal(
        unique_groups, baseline["diameter_nm"].to_numpy(dtype=float)
    ):
        raise ValueError("Blocked and interleaved predictions use different groups.")
    baseline_predictions = baseline["prediction_nm"].to_numpy(dtype=float)
    observed_delta = float(
        np.sqrt(np.mean(np.square(residuals)))
        - np.sqrt(np.mean(np.square(baseline_predictions - unique_groups)))
    )
    rng = np.random.default_rng(regressors.SEED)
    bootstrap_deltas = np.empty(N_BOOTSTRAP)
    for index in range(N_BOOTSTRAP):
        sampled = rng.integers(0, len(unique_groups), size=len(unique_groups))
        bootstrap_deltas[index] = (
            np.sqrt(np.mean(np.square(residuals[sampled])))
            - np.sqrt(
                np.mean(
                    np.square(
                        baseline_predictions[sampled] - unique_groups[sampled]
                    )
                )
            )
        )

    summary = {
        "unit": "equal-weight mean of out-of-fold predictions per exact DLS diameter",
        "validation": (
            "Outer folds hold out contiguous sorted diameter blocks. Within each "
            "outer training set, model and feature view are selected using inner "
            "contiguous-block validation."
        ),
        "n_spectra": int(len(groups)),
        "n_diameter_groups": int(len(unique_groups)),
        "n_outer_blocks": OUTER_BLOCKS,
        "n_inner_blocks": INNER_BLOCKS,
        "blocked_metrics": analysis.metrics(unique_groups, predictions),
        "edge_blocks": {
            "folds": [1, OUTER_BLOCKS],
            "n_groups": int(edge.sum()),
            "rmse_nm": float(
                np.sqrt(np.mean(np.square(records.loc[edge, "residual_nm"])))
            ),
            "bias_nm": float(records.loc[edge, "residual_nm"].mean()),
        },
        "interior_blocks": {
            "folds": list(range(2, OUTER_BLOCKS)),
            "n_groups": int(interior.sum()),
            "rmse_nm": float(
                np.sqrt(np.mean(np.square(records.loc[interior, "residual_nm"])))
            ),
            "bias_nm": float(records.loc[interior, "residual_nm"].mean()),
        },
        "abs_error_vs_nearest_training_diameter_gap_spearman": float(
            spearmanr(
                nearest_train_gaps,
                np.abs(residuals),
            ).statistic
        ),
        "descriptive_delta_rmse_vs_interleaved_nested_nm": {
            "delta_nm": observed_delta,
            "bootstrap_ci_low_nm": float(np.quantile(bootstrap_deltas, 0.025)),
            "bootstrap_ci_high_nm": float(np.quantile(bootstrap_deltas, 0.975)),
            "bootstrap_replicates": N_BOOTSTRAP,
            "note": (
                "Descriptive paired group bootstrap only; blocked and interleaved "
                "validation estimate different prediction tasks."
            ),
        },
        "outer_fold_selections": selection_rows,
        "interpretation_note": (
            "This estimates performance when an entire contiguous size interval "
            "is absent from training; it is not directly comparable to random or "
            "interleaved grouped validation as an estimate of interpolation."
        ),
    }

    records.to_csv(OUTPUT / "size_range_applicability_predictions.csv", index=False)
    pd.DataFrame(selection_rows).to_csv(
        OUTPUT / "size_range_applicability_selection.csv", index=False
    )
    (OUTPUT / "size_range_applicability_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
