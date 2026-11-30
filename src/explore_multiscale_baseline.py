"""Explore a scale-separated Raman continuum representation for microgel size."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

import analyze_microgel_raman as analysis
import explore_baseline_peak_decomposition as baseline_tools


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "ramanbench" / "microgel_size_raw_global" / "data" / "train-00000-of-00001.parquet"
MANIFEST = ROOT / "cv_fold_manifest.json"
OUTPUT = ROOT / "results"
PREVIOUS_PREDICTIONS = OUTPUT / "grouped_regressor_predictions.csv"
SMOOTHNESS_LEVELS = (1e4, 1e6, 1e8)
ASYMMETRY = baseline_tools.ASYLS_ASYMMETRY
N_BINS = baseline_tools.N_BINS
OUTER_FOLDS = baseline_tools.OUTER_FOLDS
INNER_FOLDS = baseline_tools.INNER_FOLDS
N_BOOTSTRAP = baseline_tools.N_BOOTSTRAP


def build_scale_channels() -> tuple[dict[str, np.ndarray], np.ndarray]:
    wavenumbers, spectra, targets = analysis.read_dataset(DATA)
    region = (wavenumbers >= 100.0) & (wavenumbers <= 3425.0)
    wn = wavenumbers[region]
    raw = spectra[:, region]
    penalty = baseline_tools._penalty_bands(raw.shape[1])
    baselines: dict[float, np.ndarray] = {}

    for smoothness in SMOOTHNESS_LEVELS:
        baselines[smoothness] = np.vstack(
            [
                baseline_tools.asls_baseline(
                    spectrum,
                    penalty,
                    smoothness,
                    asymmetry=ASYMMETRY,
                )
                for spectrum in raw
            ]
        )

    channels = {
        "very_smooth_continuum": baselines[1e8],
        "broad_continuum": baselines[1e6] - baselines[1e8],
        "intermediate_continuum": baselines[1e4] - baselines[1e6],
        "narrow_residual": raw - baselines[1e4],
    }
    if not all(np.isfinite(values).all() for values in channels.values()):
        raise FloatingPointError("Multiscale AsLS decomposition produced non-finite values.")
    if not np.allclose(sum(channels.values()), raw, rtol=1e-10, atol=1e-10):
        raise RuntimeError("Multiscale channels do not reconstruct the raw spectrum.")

    channel_features = {
        name: analysis.envelope_summary_view(
            values, wn, (100.0, 3425.0), n_bins=N_BINS
        )[1]
        for name, values in channels.items()
    }
    return channel_features, targets


def build_candidate_views(
    channels: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    names = tuple(channels)
    views: dict[str, np.ndarray] = {}
    for count in range(1, len(names) + 1):
        for selected in itertools.combinations(names, count):
            name = "+".join(selected)
            views[name] = np.concatenate(
                [channels[channel] for channel in selected], axis=1
            )
    return views


def nested_grouped_predictions(
    views: dict[str, np.ndarray], targets: np.ndarray
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    analysis.ACTIVE_FOLD_MAP = analysis.load_fold_manifest(MANIFEST)
    splits = analysis.grouped_splits(targets, OUTER_FOLDS)
    predictions = np.full(len(targets), np.nan)
    selections: list[dict[str, Any]] = []

    for outer_fold, (train, test) in enumerate(splits, start=1):
        inner = analysis.grouped_splits(
            targets[train], min(INNER_FOLDS, len(np.unique(targets[train])))
        )
        best_score = float("inf")
        best: tuple[str, str, dict[str, Any]] | None = None

        for view_name, matrix in views.items():
            for model_name, params, estimator in baseline_tools.candidates(
                matrix.shape[1], len(train)
            ):
                fold_scores = []
                for inner_train_rel, inner_valid_rel in inner:
                    inner_train = train[inner_train_rel]
                    inner_valid = train[inner_valid_rel]
                    estimator.fit(matrix[inner_train], targets[inner_train])
                    predicted = estimator.predict(matrix[inner_valid]).reshape(-1)
                    group_targets, group_predictions = (
                        baseline_tools.group_mean_predictions(
                            targets[inner_valid], predicted
                        )
                    )
                    fold_scores.append(
                        float(
                            np.sqrt(
                                mean_squared_error(
                                    group_targets, group_predictions
                                )
                            )
                        )
                    )
                score = float(np.mean(fold_scores))
                if score < best_score:
                    best_score = score
                    best = (view_name, model_name, params)

        if best is None:
            raise RuntimeError(f"No candidate selected in outer fold {outer_fold}.")
        view_name, model_name, params = best
        estimator = next(
            model
            for candidate_name, candidate_params, model in baseline_tools.candidates(
                views[view_name].shape[1], len(train)
            )
            if candidate_name == model_name and candidate_params == params
        )
        estimator.fit(views[view_name][train], targets[train])
        predictions[test] = estimator.predict(views[view_name][test]).reshape(-1)
        selections.append(
            {
                "outer_fold": outer_fold,
                "selected_channels": view_name,
                "model": model_name,
                "parameters": json.dumps(params, sort_keys=True),
                "inner_group_rmse_nm": best_score,
                "n_test_groups": len(np.unique(targets[test])),
            }
        )
        print(
            f"Completed outer fold {outer_fold}/{OUTER_FOLDS}: "
            f"{view_name} + {model_name}, inner RMSE={best_score:.2f} nm",
            flush=True,
        )
    if not np.isfinite(predictions).all():
        raise FloatingPointError("Nested validation left missing predictions.")
    return predictions, selections


def main() -> None:
    channel_features, targets = build_scale_channels()
    views = build_candidate_views(channel_features)
    predictions, selections = nested_grouped_predictions(views, targets)
    target_groups, group_predictions = baseline_tools.group_mean_predictions(
        targets, predictions
    )

    previous = pd.read_csv(PREVIOUS_PREDICTIONS).sort_values("diameter_nm")
    if not np.array_equal(
        target_groups, previous["diameter_nm"].to_numpy(dtype=float)
    ):
        raise ValueError("Reference predictions do not match the held-out groups.")
    compact_predictions = previous["prediction_nm"].to_numpy(dtype=float)
    adaptive_predictions = previous[
        "baseline_adaptive_pls_prediction_nm"
    ].to_numpy(dtype=float)

    summary = {
        "unit": "equal-weight mean of out-of-fold predictions per exact DLS diameter",
        "n_spectra": int(len(targets)),
        "n_diameter_groups": int(len(target_groups)),
        "decomposition": (
            "b_1e8 + (b_1e6 - b_1e8) + (b_1e4 - b_1e6) + (x - b_1e4)"
        ),
        "asls_parameters": {
            "smoothness_levels": list(SMOOTHNESS_LEVELS),
            "asymmetry": ASYMMETRY,
            "max_iterations": 15,
            "convergence_tolerance": 1e-3,
            "summary_bins_per_channel": N_BINS,
        },
        "candidate_channel_views": list(views),
        "nested_selected_metrics": analysis.metrics(
            target_groups, group_predictions
        ),
        "nested_selected_rmse_interval": baseline_tools.rmse_interval(
            target_groups, group_predictions
        ),
        "paired_delta_vs_compact_selector": baseline_tools.paired_bootstrap_delta(
            target_groups, group_predictions, compact_predictions
        ),
        "paired_delta_vs_adaptive_pls": baseline_tools.paired_bootstrap_delta(
            target_groups, group_predictions, adaptive_predictions
        ),
        "outer_fold_selections": selections,
        "interpretation_note": (
            "The decomposition separates smoothness scales for predictive testing; "
            "its components are not identified as physical scattering, fluorescence, "
            "or Raman peaks."
        ),
    }

    OUTPUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(selections).to_csv(
        OUTPUT / "multiscale_baseline_selection.csv", index=False
    )
    pd.DataFrame(
        {
            "diameter_nm": target_groups,
            "prediction_nm": group_predictions,
            "compact_selector_prediction_nm": compact_predictions,
            "adaptive_pls_prediction_nm": adaptive_predictions,
            "residual_nm": group_predictions - target_groups,
        }
    ).to_csv(OUTPUT / "multiscale_baseline_predictions.csv", index=False)
    (OUTPUT / "multiscale_baseline_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
