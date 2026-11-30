"""Explore compact low-wavenumber descriptors under nested grouped validation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import analyze_microgel_raman as analysis
import compare_grouped_regressors as regressors
from explore_baseline_peak_decomposition import _penalty_bands, asls_baseline
from explore_size_range_applicability import contiguous_grouped_splits
from explore_spectral_feature_families import paired_bootstrap_delta


ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "results"
PEAK_CENTERS = (375, 418, 447, 578, 750)
PEAK_HALF_WINDOW = 10.0
ALPHAS = (0.1, 1.0, 10.0, 100.0)


def signed_moments(wavenumbers: np.ndarray, signal: np.ndarray) -> tuple[float, float, float]:
    """Signed area, centroid and spread; undefined spread is recorded as NaN."""
    area = float(analysis._trapezoid(signal, wavenumbers))
    if not np.isfinite(area) or area <= 0:
        raise ValueError("Signed low-wavenumber area must be finite and positive.")
    centroid = float(analysis._trapezoid(wavenumbers * signal, wavenumbers) / area)
    variance = float(
        analysis._trapezoid((wavenumbers - centroid) ** 2 * signal, wavenumbers) / area
    )
    return area, centroid, float(np.sqrt(variance)) if variance >= 0 else np.nan


def peak_features(wavenumbers: np.ndarray, signal: np.ndarray) -> tuple[float, float]:
    """Signed local peak area and interpolated FWHM, or NaN if not bracketed."""
    if len(wavenumbers) < 11 or not np.all(np.diff(wavenumbers) > 0):
        raise ValueError("Peak window requires at least 11 increasing wavenumbers.")
    smoothed = savgol_filter(signal, 11, 2)
    baseline = np.interp(wavenumbers, [wavenumbers[0], wavenumbers[-1]], [smoothed[0], smoothed[-1]])
    residual = smoothed - baseline
    area = float(analysis._trapezoid(residual, wavenumbers))
    peak = int(np.argmax(residual))
    height = residual[peak]
    numerical_zero = 100 * np.finfo(float).eps * max(1.0, float(np.max(np.abs(smoothed))))
    if height <= numerical_zero or peak == 0 or peak == len(residual) - 1:
        return area, np.nan
    half = height / 2.0
    left = np.flatnonzero(residual[:peak] <= half)
    right = np.flatnonzero(residual[peak + 1:] <= half)
    if not len(left) or not len(right):
        return area, np.nan
    i = int(left[-1])
    j = int(peak + 1 + right[0])
    x_left = np.interp(half, residual[i:i + 2], wavenumbers[i:i + 2])
    x_right = np.interp(half, residual[j - 1:j + 1][::-1], wavenumbers[j - 1:j + 1][::-1])
    return area, float(x_right - x_left)


def extract_features(
    wavenumbers: np.ndarray, spectra: np.ndarray
) -> pd.DataFrame:
    low = (wavenumbers >= 100.0) & (wavenumbers <= 800.0)
    fingerprint = (wavenumbers >= 800.0) & (wavenumbers <= 1850.0)
    full = (wavenumbers >= 100.0) & (wavenumbers <= 3425.0)
    w_full = wavenumbers[full]
    penalty = _penalty_bands(int(full.sum()))
    rows = []
    for spectrum in spectra:
        area, centroid, spread = signed_moments(wavenumbers[low], spectrum[low])
        fp_area = float(analysis._trapezoid(spectrum[fingerprint], wavenumbers[fingerprint]))
        if not np.isfinite(fp_area) or fp_area <= 0:
            raise ValueError("Fingerprint area must be finite and positive.")
        scale = area + fp_area
        if scale <= 0:
            raise ValueError("Combined area must be positive for normalization.")
        baseline = asls_baseline(spectrum[full], penalty, 1e8)
        local_mask = (w_full >= 100.0) & (w_full <= 800.0)
        z = (w_full[local_mask] - 450.0) / 350.0
        quadratic, linear, _ = np.polyfit(z, baseline[local_mask], 2)
        row = {
            "area_raw": area,
            "centroid": centroid,
            "spread": spread,
            "low_fingerprint_area_ratio": area / fp_area,
            "baseline_slope_raw": linear / 350.0,
            "baseline_curvature_raw": 2.0 * quadratic / 350.0**2,
            "area_normalized": area / scale,
            "baseline_slope_normalized": linear / (350.0 * scale),
            "baseline_curvature_normalized": 2.0 * quadratic / (350.0**2 * scale),
        }
        for center in PEAK_CENTERS:
            mask = (wavenumbers >= center - PEAK_HALF_WINDOW) & (wavenumbers <= center + PEAK_HALF_WINDOW)
            peak_area, width = peak_features(wavenumbers[mask], spectrum[mask])
            row[f"peak_{center}_area_raw"] = peak_area
            row[f"peak_{center}_area_normalized"] = peak_area / scale
            row[f"peak_{center}_fwhm"] = width
        rows.append(row)
    return pd.DataFrame(rows)


def candidate_views(features: pd.DataFrame) -> dict[str, list[str]]:
    common = [name for name in features if not name.endswith(("_raw", "_normalized"))]
    raw = common + [name for name in features if name.endswith("_raw")]
    normalized = common + [name for name in features if name.endswith("_normalized")]
    return {"raw": raw, "normalized": normalized, "combined": list(features.columns)}


def estimator(alpha: float):
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
        StandardScaler(),
        Ridge(alpha=alpha),
    )


def nested_predictions(
    features: pd.DataFrame, groups: np.ndarray, blocked: bool
) -> tuple[np.ndarray, list[dict]]:
    views = candidate_views(features)
    if blocked:
        splits = contiguous_grouped_splits(groups, regressors.OUTER_FOLDS)
    else:
        splits = analysis.grouped_splits(groups, regressors.OUTER_FOLDS)
    predictions = np.full(len(groups), np.nan)
    selections = []
    for fold, (train, test) in enumerate(splits, 1):
        if blocked:
            inner = contiguous_grouped_splits(
                groups[train], regressors.INNER_FOLDS, reference_groups=groups
            )
        else:
            inner = analysis.grouped_splits(groups[train], regressors.INNER_FOLDS)
        best_score = float("inf")
        best = None
        for name, columns in views.items():
            x = features[columns].to_numpy(dtype=float)
            for alpha in ALPHAS:
                inner_targets, inner_predictions = [], []
                for inner_train, inner_valid in inner:
                    model = estimator(alpha)
                    model.fit(x[train[inner_train]], groups[train[inner_train]])
                    targets, prediction = regressors.group_mean_predictions(
                        groups[train[inner_valid]], model.predict(x[train[inner_valid]])
                    )
                    inner_targets.extend(targets)
                    inner_predictions.extend(prediction)
                score = float(np.sqrt(np.mean((np.asarray(inner_predictions) - np.asarray(inner_targets)) ** 2)))
                if score < best_score:
                    best_score, best = score, (name, alpha)
        if best is None:
            raise RuntimeError(f"No model selected for fold {fold}.")
        name, alpha = best
        x = features[views[name]].to_numpy(dtype=float)
        model = estimator(alpha).fit(x[train], groups[train])
        predictions[test] = model.predict(x[test])
        selections.append({"outer_fold": fold, "view": name, "alpha": alpha, "inner_group_rmse_nm": best_score})
        print(f"{'Blocked' if blocked else 'Grouped'} fold {fold}: {name}, alpha={alpha}, inner RMSE={best_score:.2f} nm", flush=True)
    if not np.isfinite(predictions).all():
        raise RuntimeError("Not every spectrum received a finite outer-fold prediction.")
    return predictions, selections


def main() -> None:
    analysis.ACTIVE_FOLD_MAP = analysis.load_fold_manifest(regressors.MANIFEST)
    wavenumbers, spectra, groups = analysis.read_dataset(
        ROOT / "ramanbench" / "microgel_size_raw_global" / "data" / "train-00000-of-00001.parquet"
    )
    features = extract_features(wavenumbers, spectra)
    if np.isinf(features.to_numpy()).any():
        raise ValueError("Extracted features contain infinite values.")
    predictions, selections = nested_predictions(features, groups, blocked=False)
    blocked_predictions, blocked_selections = nested_predictions(features, groups, blocked=True)
    targets, group_predictions = regressors.group_mean_predictions(groups, predictions)
    blocked_targets, blocked_group_predictions = regressors.group_mean_predictions(groups, blocked_predictions)
    if not np.array_equal(targets, blocked_targets):
        raise ValueError("Grouped and blocked predictions have different targets.")
    group_features = features.copy()
    group_features.insert(0, "diameter_nm", groups)
    group_features = group_features.groupby("diameter_nm", as_index=False).mean()
    associations = []
    for name in features.columns:
        valid = group_features[name].notna()
        rho = spearmanr(group_features.loc[valid, "diameter_nm"], group_features.loc[valid, name]).statistic
        associations.append({
            "feature": name,
            "valid_groups": int(valid.sum()),
            "missing_spectra": int(features[name].isna().sum()),
            "spearman_rho": float(rho) if np.isfinite(rho) else None,
        })
    reference = pd.read_csv(OUTPUT / "grouped_regressor_predictions.csv").sort_values("diameter_nm")
    if not np.array_equal(targets, reference["diameter_nm"].to_numpy(dtype=float)):
        raise ValueError("Reference predictions do not match diameter groups.")
    blocked_reference = pd.read_csv(OUTPUT / "size_range_applicability_predictions.csv").sort_values("diameter_nm")
    if not np.array_equal(targets, blocked_reference["diameter_nm"].to_numpy(dtype=float)):
        raise ValueError("Blocked reference predictions do not match diameter groups.")
    edge = blocked_reference["outside_training_range"].to_numpy(dtype=bool)
    summary = {
        "protocol": (
            "Post-hoc low-wavenumber features; 5 outer exact-diameter grouped folds, "
            "4 inner grouped folds selecting raw/area-normalized/combined and Ridge alpha. "
            "Median imputation, missingness indicators and scaling fitted in training folds. "
            "Errors use means of held-out spectral predictions per diameter group; "
            "contiguous evaluation uses contiguous outer and inner splits."
        ),
        "parameters": {
            "data": str(Path("ramanbench") / "microgel_size_raw_global" / "data" / "train-00000-of-00001.parquet"),
            "fold_manifest": regressors.MANIFEST.name,
            "low_bounds_cm-1": [100.0, 800.0],
            "fingerprint_bounds_cm-1": [800.0, 1850.0],
            "normalization": "Sum of signed trapezoidal low and fingerprint areas per spectrum",
            "baseline_bounds_cm-1": [100.0, 3425.0],
            "asls_smoothness": 1e8,
            "asls_asymmetry": 0.01,
            "baseline_polynomial_center_cm-1": 450.0,
            "savgol_window_points": 11,
            "savgol_polynomial_order": 2,
            "ridge_alphas": list(ALPHAS),
            "bootstrap_replicates": 2000,
            "bootstrap_seed": 42,
        },
        "n_spectra": int(len(groups)),
        "n_groups": int(len(targets)),
        "spectra_with_negative_low_intensity": int(
            (spectra[:, (wavenumbers >= 100.0) & (wavenumbers <= 800.0)].min(axis=1) < 0).sum()
        ),
        "peak_windows_cm-1": [[c - PEAK_HALF_WINDOW, c + PEAK_HALF_WINDOW] for c in PEAK_CENTERS],
        "selection": selections,
        "nested_metrics": analysis.metrics(targets, group_predictions),
        "paired_delta_vs_compact_selector": paired_bootstrap_delta(
            targets, group_predictions, reference["prediction_nm"].to_numpy(dtype=float)
        ),
        "blocked_selection": blocked_selections,
        "blocked_metrics": analysis.metrics(targets, blocked_group_predictions),
        "blocked_edge_rmse_nm": float(np.sqrt(np.mean((blocked_group_predictions[edge] - targets[edge]) ** 2))),
        "blocked_interior_rmse_nm": float(np.sqrt(np.mean((blocked_group_predictions[~edge] - targets[~edge]) ** 2))),
        "blocked_paired_delta_vs_compact_selector": paired_bootstrap_delta(
            targets, blocked_group_predictions, blocked_reference["prediction_nm"].to_numpy(dtype=float)
        ),
        "feature_associations": associations,
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    features.insert(0, "diameter_nm", groups)
    features.to_csv(OUTPUT / "low_wavenumber_features.csv", index=False)
    group_features.drop(columns="diameter_nm").corr(method="spearman").to_csv(
        OUTPUT / "low_wavenumber_feature_correlations.csv"
    )
    pd.DataFrame({"diameter_nm": targets, "prediction_nm": group_predictions}).to_csv(
        OUTPUT / "low_wavenumber_predictions.csv", index=False
    )
    pd.DataFrame({
        "diameter_nm": targets, "prediction_nm": blocked_group_predictions,
        "outside_training_range": edge,
    }).to_csv(OUTPUT / "low_wavenumber_blocked_predictions.csv", index=False)
    (OUTPUT / "low_wavenumber_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
