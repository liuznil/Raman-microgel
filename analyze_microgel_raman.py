"""Reproducible analysis for microgel-size Raman regression.

The analysis treats repeated spectra at the same DLS diameter as one group.
This avoids reporting replicate interpolation as independent generalization.
It evaluates the supplied benchmark variants and additionally extracts
low-wavenumber and fingerprint views from each global spectrum so that the
physical hypothesis is tested against measured wavenumber ranges.

Usage
-----
    python analyze_microgel_raman.py --data-root /path/to/ramanbench \
        --out microgel_raman_results
    python plot_microgel_raman_figures.py --results microgel_raman_results \
        --out microgel_raman_figures

Every random operation uses the fixed ``SEED`` below, so repeated runs with the
same package versions reproduce the tabulated results. Package versions and all
protocol parameters are written to ``environment.json`` and
``analysis_parameters.json`` in the output directory.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from importlib import metadata
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.ndimage import maximum_filter1d
from scipy.signal import savgol_filter
from sklearn.dummy import DummyRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DEFAULT_ROOT = Path(__file__).resolve().parent / "ramanbench"
LOW = (100.0, 799.9)
FINGERPRINT = (800.0, 1850.0)
GLOBAL = (100.0, 3425.0)

# Protocol constants (reported in the Materials and methods section).
SEED = 42
N_OUTER_FOLDS = 5
N_INNER_FOLDS = 4
FIXED_COMPONENTS = 12
COMPONENT_GRID = (2, 4, 6, 8, 12)
N_BINS = 24
SAVGOL_WINDOW = 11
SAVGOL_POLYORDER = 2
ENVELOPE_WINDOW = 31
N_BOOTSTRAP = 1000
IMPORTANCE_REPEATS = 3
TOP_FRACTION = 0.2


def _trapezoid(y: np.ndarray, x: np.ndarray, axis: int = -1) -> np.ndarray:
    """``np.trapezoid`` (NumPy >= 2.0) with a fallback to ``np.trapz``."""
    integrate = getattr(np, "trapezoid", None) or np.trapz
    return integrate(y, x, axis=axis)


def read_dataset(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    table = pq.read_table(path)
    names = np.asarray([float(c) for c in table.column_names if c != "target"])
    order = np.argsort(names)
    feature_names = [c for c in table.column_names if c != "target"]
    x = np.asarray(table.select(feature_names).to_pandas(), dtype=np.float64)[:, order]
    y = np.asarray(table["target"], dtype=np.float64)
    return names[order], x, y


def metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    err = pred - y
    return {
        "rmse_nm": float(np.sqrt(mean_squared_error(y, pred))),
        "mae_nm": float(mean_absolute_error(y, pred)),
        "r2": float(r2_score(y, pred)),
        "bias_nm": float(err.mean()),
        "max_abs_error_nm": float(np.abs(err).max()),
    }


def grouped_pls(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_components: int = FIXED_COMPONENTS,
) -> tuple[dict[str, float], pd.DataFrame, np.ndarray]:
    """Fit PLS in grouped CV and return aggregate metrics and predictions."""
    n_splits = min(N_OUTER_FOLDS, len(np.unique(groups)))
    cv = GroupKFold(n_splits=n_splits)
    prediction = np.full(y.shape, np.nan, dtype=float)
    fold_rows: list[dict[str, float]] = []
    for fold, (train, test) in enumerate(cv.split(x, y, groups), start=1):
        components = min(n_components, x.shape[1], len(train) - 1)
        model = make_pipeline(
            StandardScaler(with_mean=True, with_std=True),
            PLSRegression(n_components=components, scale=False, max_iter=1000),
        )
        model.fit(x[train], y[train])
        prediction[test] = model.predict(x[test]).ravel()
        fold_rows.append({"fold": fold, **metrics(y[test], prediction[test])})
    result = metrics(y, prediction)
    residuals = pd.DataFrame({"target_nm": y, "prediction_nm": prediction})
    residuals["residual_nm"] = prediction - y
    residuals["abs_error_nm"] = np.abs(residuals["residual_nm"])
    residuals["size_bin"] = pd.cut(
        y,
        bins=[-np.inf, 300, 380, 430, np.inf],
        labels=["small_<300", "mid_300_380", "large_380_430", "very_large_>430"],
    )
    residuals["fold"] = np.nan
    for fold, (_, test) in enumerate(cv.split(x, y, groups), start=1):
        residuals.loc[test, "fold"] = fold
    residuals.attrs["fold_metrics"] = fold_rows
    return result, residuals, prediction


def grouped_estimator_cv(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    estimator: object,
) -> tuple[dict[str, float], np.ndarray]:
    """Evaluate a standardized estimator with the same grouped-CV protocol."""
    n_splits = min(N_OUTER_FOLDS, len(np.unique(groups)))
    cv = GroupKFold(n_splits=n_splits)
    prediction = np.full(y.shape, np.nan, dtype=float)
    for train, test in cv.split(x, y, groups):
        model = make_pipeline(StandardScaler(), estimator)
        model.fit(x[train], y[train])
        prediction[test] = model.predict(x[test]).ravel()
    return metrics(y, prediction), prediction


def nested_grouped_pls(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    component_grid: tuple[int, ...] = COMPONENT_GRID,
) -> tuple[dict[str, float], np.ndarray, list[int]]:
    """Nested grouped CV: inner folds select components, outer folds estimate performance."""
    unique_groups = np.unique(groups)
    outer = GroupKFold(n_splits=min(N_OUTER_FOLDS, len(unique_groups)))
    prediction = np.full(y.shape, np.nan, dtype=float)
    chosen: list[int] = []
    for train, test in outer.split(x, y, groups):
        inner_groups = groups[train]
        inner = GroupKFold(n_splits=min(N_INNER_FOLDS, len(np.unique(inner_groups))))
        scores: dict[int, list[float]] = {c: [] for c in component_grid}
        for inner_train_rel, inner_val_rel in inner.split(x[train], y[train], inner_groups):
            inner_train = train[inner_train_rel]
            inner_val = train[inner_val_rel]
            for requested in component_grid:
                components = min(requested, x.shape[1], len(inner_train) - 1)
                model = make_pipeline(
                    StandardScaler(),
                    PLSRegression(n_components=components, scale=False, max_iter=1000),
                )
                model.fit(x[inner_train], y[inner_train])
                pred = model.predict(x[inner_val]).ravel()
                scores[requested].append(np.sqrt(mean_squared_error(y[inner_val], pred)))
        selected = min(component_grid, key=lambda c: np.mean(scores[c]))
        chosen.append(selected)
        components = min(selected, x.shape[1], len(train) - 1)
        model = make_pipeline(
            StandardScaler(),
            PLSRegression(n_components=components, scale=False, max_iter=1000),
        )
        model.fit(x[train], y[train])
        prediction[test] = model.predict(x[test]).ravel()
    return metrics(y, prediction), prediction, chosen


def grouped_bootstrap_metrics(
    y: np.ndarray,
    prediction: np.ndarray,
    groups: np.ndarray,
    n_bootstrap: int = N_BOOTSTRAP,
    random_state: int = SEED,
) -> pd.DataFrame:
    """Bootstrap complete particle-size groups around fixed nested-CV predictions."""
    rng = np.random.default_rng(random_state)
    unique = np.unique(groups)
    rows: list[dict[str, float]] = []
    for _ in range(n_bootstrap):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([np.flatnonzero(groups == group) for group in sampled])
        rows.append(metrics(y[indices], prediction[indices]))
    return pd.DataFrame(rows)


def permutation_test(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    observed_rmse: float,
    n_permutations: int = 1000,
    random_state: int = SEED,
) -> pd.DataFrame:
    """Permute diameter labels between groups while keeping replicate labels intact."""
    rng = np.random.default_rng(random_state)
    unique_groups = np.unique(groups)
    group_targets = np.asarray([y[groups == group][0] for group in unique_groups])
    for group, target in zip(unique_groups, group_targets):
        if not np.all(y[groups == group] == target):
            raise ValueError("Each validation group must contain one target value.")
    rows: list[dict[str, float]] = []
    for permutation in range(n_permutations):
        shuffled_group_targets = rng.permutation(group_targets)
        target_by_group = dict(zip(unique_groups, shuffled_group_targets))
        shuffled = np.asarray([target_by_group[group] for group in groups])
        result, _, _ = grouped_pls(x, shuffled, groups)
        rows.append(
            {
                "permutation": permutation,
                "permutation_unit": "diameter_group",
                "rmse_nm": result["rmse_nm"],
                "r2": result["r2"],
            }
        )
    rows.append(
        {
            "permutation": -1,
            "permutation_unit": "observed",
            "rmse_nm": observed_rmse,
            "r2": np.nan,
        }
    )
    return pd.DataFrame(rows)


def masked_views(
    x: np.ndarray, wavenumbers: np.ndarray, intervals: Iterable[tuple[float, float]]
) -> np.ndarray:
    masked = x.copy()
    for low, high in intervals:
        masked[:, (wavenumbers >= low) & (wavenumbers < high)] = 0.0
    return masked


def region(x: np.ndarray, wavenumbers: np.ndarray, bounds: tuple[float, float]) -> np.ndarray:
    mask = (wavenumbers >= bounds[0]) & (wavenumbers <= bounds[1])
    return x[:, mask]


def envelope_view(
    x: np.ndarray,
    wavenumbers: np.ndarray,
    bounds: tuple[float, float],
    window_points: int = ENVELOPE_WINDOW,
    stride: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Create compact upper-envelope features without using the target."""
    mask = (wavenumbers >= bounds[0]) & (wavenumbers <= bounds[1])
    wn = wavenumbers[mask]
    signal = np.nan_to_num(x[:, mask], nan=0.0, posinf=0.0, neginf=0.0)
    if signal.shape[1] < 5:
        raise ValueError("The selected spectral region is too short for envelope extraction.")
    smooth_window = min(SAVGOL_WINDOW, signal.shape[1] if signal.shape[1] % 2 else signal.shape[1] - 1)
    smooth = savgol_filter(signal, window_length=smooth_window, polyorder=SAVGOL_POLYORDER, axis=1)
    envelope = maximum_filter1d(smooth, size=window_points, axis=1, mode="nearest")
    sampled = np.arange(0, signal.shape[1], stride)
    # Retain both envelope amplitude and local signal-to-envelope shape.
    ratio = np.divide(
        signal,
        np.maximum(np.abs(envelope), np.finfo(float).eps),
        out=np.zeros_like(signal),
        where=np.abs(envelope) > np.finfo(float).eps,
    )
    features = np.concatenate([envelope[:, sampled], ratio[:, sampled]], axis=1)
    return np.concatenate([wn[sampled], wn[sampled]]), features


def envelope_summary_view(
    x: np.ndarray,
    wavenumbers: np.ndarray,
    bounds: tuple[float, float],
    n_bins: int = N_BINS,
) -> tuple[np.ndarray, np.ndarray]:
    """Summarize envelope and spectral shape in bins for small-sample regression."""
    mask = (wavenumbers >= bounds[0]) & (wavenumbers <= bounds[1])
    wn = wavenumbers[mask]
    signal = np.nan_to_num(x[:, mask], nan=0.0, posinf=0.0, neginf=0.0)
    smooth_window = min(SAVGOL_WINDOW, signal.shape[1] if signal.shape[1] % 2 else signal.shape[1] - 1)
    smooth = savgol_filter(signal, window_length=smooth_window, polyorder=SAVGOL_POLYORDER, axis=1)
    envelope = maximum_filter1d(smooth, size=ENVELOPE_WINDOW, axis=1, mode="nearest")
    edges = np.linspace(0, signal.shape[1], n_bins + 1, dtype=int)
    features: list[np.ndarray] = []
    labels: list[float] = []
    for left, right in zip(edges[:-1], edges[1:]):
        if right <= left:
            continue
        local_wn = wn[left:right]
        local_signal = signal[:, left:right]
        local_envelope = envelope[:, left:right]
        width = max(float(local_wn[-1] - local_wn[0]), np.finfo(float).eps)
        features.extend(
            [
                local_signal.mean(axis=1),
                local_signal.std(axis=1),
                local_signal.max(axis=1),
                local_envelope.mean(axis=1),
                _trapezoid(local_envelope, local_wn, axis=1) / width,
                (local_signal * local_wn).sum(axis=1)
                / np.maximum(local_signal.sum(axis=1), np.finfo(float).eps),
            ]
        )
        labels.extend([float(local_wn.mean())] * 6)
    return np.asarray(labels), np.column_stack(features)


def make_views(root: Path) -> tuple[dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], dict]:
    """Load supplied datasets and measured spectral views."""
    views: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    inventory: dict[str, dict] = {}
    paths = sorted(root.glob("microgel_size_*/data/*.parquet"))
    if not paths:
        raise FileNotFoundError(
            f"No microgel_size_*/data/*.parquet files found under {root}. "
            "Download the RWTH Aachen dataset (doi:10.18154/RWTH-2023-05604) and pass --data-root."
        )
    for path in paths:
        name = path.parent.parent.name.removeprefix("microgel_size_")
        wn, x, y = read_dataset(path)
        views[name] = (wn, x, y)
        inventory[name] = {
            "rows": int(len(y)),
            "features": int(x.shape[1]),
            "wavenumber_min": float(wn.min()),
            "wavenumber_max": float(wn.max()),
            "target_min_nm": float(y.min()),
            "target_max_nm": float(y.max()),
            "target_levels": int(np.unique(y).size),
        }

    # The supplied SNV/MM global files are paired with LF/RB preprocessing
    # variants; use the LF global versions as the canonical aliases for
    # cross-preprocessing comparisons.
    for alias, source in (("snv_global", "snv_lf_global"), ("mm_global", "mm_lf_global")):
        if source in views:
            views[alias] = views[source]

    # Global files provide the physically meaningful low/fingerprint views.
    for preprocessing in ("raw", "snv", "mm", "lf", "rb"):
        key = f"{preprocessing}_global"
        if key not in views:
            continue
        wn, x, y = views[key]
        low = region(x, wn, LOW)
        fingerprint = region(x, wn, FINGERPRINT)
        views[f"{preprocessing}_measured_low"] = (wn[(wn >= LOW[0]) & (wn <= LOW[1])], low, y)
        views[f"{preprocessing}_measured_fingerprint"] = (
            wn[(wn >= FINGERPRINT[0]) & (wn <= FINGERPRINT[1])],
            fingerprint,
            y,
        )
        views[f"{preprocessing}_fusion"] = (
            np.concatenate(
                [
                    wn[(wn >= LOW[0]) & (wn <= LOW[1])],
                    wn[(wn >= FINGERPRINT[0]) & (wn <= FINGERPRINT[1])],
                ]
            ),
            np.concatenate([low, fingerprint], axis=1),
            y,
        )
        low_wn, low_envelope = envelope_view(x, wn, LOW)
        fp_wn, fp_envelope = envelope_view(x, wn, FINGERPRINT)
        views[f"{preprocessing}_envelope_low"] = (low_wn, low_envelope, y)
        views[f"{preprocessing}_envelope_fingerprint"] = (fp_wn, fp_envelope, y)
        views[f"{preprocessing}_envelope_fusion"] = (
            np.concatenate([low_wn, fp_wn]),
            np.concatenate([low_envelope, fp_envelope], axis=1),
            y,
        )
        low_wn, low_summary = envelope_summary_view(x, wn, LOW)
        fp_wn, fp_summary = envelope_summary_view(x, wn, FINGERPRINT)
        views[f"{preprocessing}_envelope_summary_low"] = (low_wn, low_summary, y)
        views[f"{preprocessing}_envelope_summary_fingerprint"] = (fp_wn, fp_summary, y)
        views[f"{preprocessing}_envelope_summary_fusion"] = (
            np.concatenate([low_wn, fp_wn]),
            np.concatenate([low_summary, fp_summary], axis=1),
            y,
        )
    return views, inventory


def fit_feature_profile(
    x: np.ndarray, y: np.ndarray, groups: np.ndarray, wavenumbers: np.ndarray, out: Path
) -> None:
    """Fit a full-data PLS profile and use permutation importance on held-out folds."""
    cv = GroupKFold(n_splits=N_OUTER_FOLDS)
    importance = np.zeros(x.shape[1], dtype=float)
    for train, test in cv.split(x, y, groups):
        model = make_pipeline(
            StandardScaler(),
            PLSRegression(n_components=min(FIXED_COMPONENTS, x.shape[1], len(train) - 1), max_iter=1000),
        )
        model.fit(x[train], y[train])
        perm = permutation_importance(
            model, x[test], y[test], n_repeats=IMPORTANCE_REPEATS, random_state=SEED, scoring="neg_root_mean_squared_error"
        )
        importance += perm.importances_mean
    importance /= N_OUTER_FOLDS
    pd.DataFrame({"wavenumber_cm-1": wavenumbers, "permutation_importance": importance}).to_csv(
        out / "feature_importance.csv", index=False
    )


def write_provenance(out: Path, n_permutations: int, data_root: Path) -> None:
    """Record package versions and protocol parameters for reproducibility."""
    packages = ("numpy", "pandas", "scipy", "scikit-learn", "pyarrow")
    versions = {}
    for name in packages:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    environment = {"python": sys.version.split()[0], "platform": platform.platform(), **versions}
    (out / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
    parameters = {
        "data_root": str(data_root),
        "seed": SEED,
        "outer_folds": N_OUTER_FOLDS,
        "inner_folds": N_INNER_FOLDS,
        "fixed_pls_components": FIXED_COMPONENTS,
        "nested_component_grid": list(COMPONENT_GRID),
        "n_bins": N_BINS,
        "savgol_window_points": SAVGOL_WINDOW,
        "savgol_polyorder": SAVGOL_POLYORDER,
        "envelope_window_points": ENVELOPE_WINDOW,
        "n_bootstrap": N_BOOTSTRAP,
        "n_permutations": n_permutations,
        "importance_repeats": IMPORTANCE_REPEATS,
        "importance_top_fraction": TOP_FRACTION,
        "low_range_cm-1": list(LOW),
        "fingerprint_range_cm-1": list(FINGERPRINT),
    }
    (out / "analysis_parameters.json").write_text(json.dumps(parameters, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_ROOT,
        help="Directory containing the microgel_size_*/data/*.parquet benchmark files.",
    )
    parser.add_argument("--out", type=Path, default=Path("microgel_raman_results"))
    parser.add_argument("--n-permutations", type=int, default=1000)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    write_provenance(args.out, args.n_permutations, args.data_root)

    views, inventory = make_views(args.data_root)
    raw_wavenumbers, raw_spectra, _ = views["raw_global"]
    spectrum_quantiles = np.percentile(raw_spectra, [25, 50, 75], axis=0)
    pd.DataFrame(
        {
            "wavenumber_cm-1": raw_wavenumbers,
            "intensity_q25": spectrum_quantiles[0],
            "intensity_median": spectrum_quantiles[1],
            "intensity_q75": spectrum_quantiles[2],
        }
    ).to_csv(args.out / "raw_spectrum_profile.csv", index=False)
    y = next(iter(views.values()))[2]
    groups = y.copy()
    rows: list[dict] = []
    residuals: list[pd.DataFrame] = []
    for name, (wn, x, target) in sorted(views.items()):
        if not np.array_equal(target, y):
            raise ValueError(f"Target ordering differs for {name}; paired comparisons are unsafe.")
        result, residue, _ = grouped_pls(x, target, groups)
        rows.append({"view": name, "features": x.shape[1], **result})
        residue.insert(0, "view", name)
        residuals.append(residue)

    summary = pd.DataFrame(rows).sort_values(["rmse_nm", "mae_nm"])
    summary.to_csv(args.out / "cv_summary.csv", index=False)
    pd.concat(residuals, ignore_index=True).to_csv(args.out / "residuals.csv", index=False)
    (args.out / "dataset_inventory.json").write_text(json.dumps(inventory, indent=2), encoding="utf-8")

    # Nested grouped validation and group-bootstrap confidence intervals for
    # the proposed feature and the strongest raw low-frequency baseline.
    nested_rows: list[dict] = []
    bootstrap_rows: list[pd.DataFrame] = []
    for name in ("rb_envelope_summary_fusion", "rb_measured_low", "raw_envelope_summary_fusion"):
        wn, x, target = views[name]
        nested_result, prediction, chosen = nested_grouped_pls(x, target, groups)
        boot = grouped_bootstrap_metrics(target, prediction, groups)
        ci = boot.quantile([0.025, 0.975])
        nested_rows.append(
            {
                "view": name,
                **nested_result,
                "selected_components": ",".join(map(str, chosen)),
                "rmse_ci_low": float(ci.loc[0.025, "rmse_nm"]),
                "rmse_ci_high": float(ci.loc[0.975, "rmse_nm"]),
                "r2_ci_low": float(ci.loc[0.025, "r2"]),
                "r2_ci_high": float(ci.loc[0.975, "r2"]),
            }
        )
        boot.insert(0, "view", name)
        bootstrap_rows.append(boot)
    pd.DataFrame(nested_rows).to_csv(args.out / "nested_grouped_bootstrap.csv", index=False)
    pd.concat(bootstrap_rows, ignore_index=True).to_csv(args.out / "bootstrap_metrics.csv", index=False)

    # Interpretable fixed grouped-CV baselines on the proposed feature view.
    baseline_view = "rb_envelope_summary_fusion"
    _, baseline_x, baseline_y = views[baseline_view]
    baseline_specs = {
        "ridge_alpha_1": Ridge(alpha=1.0),
        "dummy_mean": DummyRegressor(strategy="mean"),
    }
    baseline_rows: list[dict[str, float | str]] = []
    baseline_bootstrap_rows: list[pd.DataFrame] = []
    for name, estimator in baseline_specs.items():
        baseline_result, baseline_prediction = grouped_estimator_cv(
            baseline_x, baseline_y, groups, estimator
        )
        baseline_boot = grouped_bootstrap_metrics(baseline_y, baseline_prediction, groups)
        baseline_ci = baseline_boot.quantile([0.025, 0.975])
        baseline_rows.append(
            {
                "view": name,
                "base_view": baseline_view,
                "features": baseline_x.shape[1],
                **baseline_result,
                "rmse_ci_low": float(baseline_ci.loc[0.025, "rmse_nm"]),
                "rmse_ci_high": float(baseline_ci.loc[0.975, "rmse_nm"]),
                "r2_ci_low": float(baseline_ci.loc[0.025, "r2"]),
                "r2_ci_high": float(baseline_ci.loc[0.975, "r2"]),
            }
        )
        baseline_boot.insert(0, "view", name)
        baseline_bootstrap_rows.append(baseline_boot)
    pd.DataFrame(baseline_rows).to_csv(args.out / "baseline_grouped_cv.csv", index=False)
    pd.concat(baseline_bootstrap_rows, ignore_index=True).to_csv(
        args.out / "baseline_bootstrap_metrics.csv", index=False
    )

    # Target permutation null for the proposed feature.
    best = "rb_envelope_summary_fusion"
    wn, x, target = views[best]
    observed_result, _, _ = grouped_pls(x, target, groups)
    null = permutation_test(
        x,
        target,
        groups,
        observed_result["rmse_nm"],
        n_permutations=args.n_permutations,
    )
    permuted_rmse = null.loc[null["permutation"] >= 0, "rmse_nm"].to_numpy()
    observed = float(observed_result["rmse_nm"])
    # Lower-tail empirical probability with the +1 correction, so p is never zero.
    empirical_p = (1 + int(np.sum(permuted_rmse <= observed))) / (len(permuted_rmse) + 1)
    null["empirical_p_rmse"] = np.where(null["permutation"] >= 0, empirical_p, np.nan)
    (args.out / "target_permutation_summary.json").write_text(
        json.dumps(
            {
                "view": best,
                "observed_rmse_nm": observed,
                "n_permutations": int(len(permuted_rmse)),
                "null_median_rmse_nm": float(np.median(permuted_rmse)),
                "null_p95_rmse_nm": float(np.quantile(permuted_rmse, 0.95)),
                "empirical_p_lower_tail": float(empirical_p),
                "note": "Exploratory; unadjusted for selection of the view.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    null.to_csv(args.out / "target_permutation_test.csv", index=False)

    # Masking curves on the raw RB global spectrum, retaining the same model
    # dimensionality while removing contiguous physical regions.
    masking_rows: list[dict] = []
    for name in ("rb_global", "raw_global"):
        wn, x, target = views[name]
        intervals = [(100, 150), (150, 250), (250, 400), (400, 600), (600, 800), (800, 1200), (1200, 1500), (1500, 1850)]
        for interval in intervals:
            masked = masked_views(x, wn, [interval])
            result, _, _ = grouped_pls(masked, target, groups)
            masking_rows.append({"view": name, "masked_low_cm-1": interval[0], "masked_high_cm-1": interval[1], **result})
    pd.DataFrame(masking_rows).to_csv(args.out / "spectral_masking.csv", index=False)

    # Cross-preprocessing stability of the compact envelope fusion features.
    stability_rows: list[pd.DataFrame] = []
    for preprocessing in ("raw", "snv", "lf", "rb"):
        name = f"{preprocessing}_envelope_summary_fusion"
        wn, x, target = views[name]
        model = make_pipeline(
            StandardScaler(),
            PLSRegression(n_components=min(FIXED_COMPONENTS, x.shape[1], len(target) - 1), max_iter=1000),
        )
        importances = np.zeros(x.shape[1], dtype=float)
        cv = GroupKFold(n_splits=N_OUTER_FOLDS)
        for train, test in cv.split(x, target, groups):
            model.fit(x[train], target[train])
            perm = permutation_importance(
                model,
                x[test],
                target[test],
                n_repeats=IMPORTANCE_REPEATS,
                random_state=SEED,
                scoring="neg_root_mean_squared_error",
            )
            importances += perm.importances_mean
        importances /= N_OUTER_FOLDS
        stability_rows.append(
            pd.DataFrame(
                {
                    "preprocessing": preprocessing,
                    "feature_index": np.arange(x.shape[1]),
                    "wavenumber_cm-1": wn,
                    "permutation_importance": importances,
                }
            )
        )
    stability = pd.concat(stability_rows, ignore_index=True)
    stability["rank"] = stability.groupby("preprocessing")["permutation_importance"].rank(
        ascending=False, method="first"
    )
    stability["top_20pct"] = stability["rank"] <= stability.groupby("preprocessing")["rank"].transform(
        lambda values: max(1, int(np.ceil(len(values) * TOP_FRACTION)))
    )
    stability.to_csv(args.out / "preprocessing_importance_stability.csv", index=False)
    stable_counts = (
        stability[stability["top_20pct"]]
        .groupby("wavenumber_cm-1")["preprocessing"]
        .nunique()
        .reset_index(name="n_preprocessing")
    )
    stable_counts.to_csv(args.out / "stable_top_wavebands.csv", index=False)

    # Held-out permutation-importance profile for the selected representation.
    profile_wn, profile_x, profile_y = views[best]
    fit_feature_profile(profile_x, profile_y, groups, profile_wn, args.out)

    bin_summary = (
        pd.concat(residuals, ignore_index=True)
        .groupby(["view", "size_bin"], observed=True)
        .agg(
            n=("residual_nm", "size"),
            rmse_nm=("residual_nm", lambda v: float(np.sqrt(np.mean(np.square(v))))),
            mae_nm=("abs_error_nm", "mean"),
            bias_nm=("residual_nm", "mean"),
        )
        .reset_index()
    )
    bin_summary.to_csv(args.out / "error_by_size_bin.csv", index=False)

    print(summary.to_string(index=False))
    print("\nNested grouped validation:")
    print(pd.DataFrame(nested_rows).to_string(index=False))
    print(f"\nBest proposed feature view: {best}")
    print(f"Results written to: {args.out.resolve()}")


if __name__ == "__main__":
    main()