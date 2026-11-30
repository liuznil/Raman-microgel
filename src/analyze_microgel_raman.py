"""微凝胶 Raman 粒径回归分析。

相同 DLS 粒径的重复光谱归为同一组，避免把重复谱插值当作独立泛化。
所有随机操作使用固定种子；包版本和分析参数写入结果目录。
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
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ROOT = PROJECT_ROOT / "ramanbench"
LOW = (100.0, 799.9)
FINGERPRINT = (800.0, 1850.0)
GLOBAL = (100.0, 3425.0)

# 分析参数。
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
ADAPTIVE_CUTOFFS = (800, 1000, 1200, 1400, 1600, 1800, 1850)
N_REPEATED_GROUPED = 20
FOLD_MANIFEST_PATH = PROJECT_ROOT / "cv_fold_manifest.json"
ACTIVE_FOLD_MAP: dict[float, int] | None = None


def load_fold_manifest(path: Path) -> dict[float, int]:
    """读取固定的外层分组映射。"""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("outer_folds") != N_OUTER_FOLDS:
        raise ValueError(f"Fold manifest must define {N_OUTER_FOLDS} outer folds.")
    return {float(group): int(fold) for group, fold in payload["group_to_fold"].items()}


def grouped_splits(groups: np.ndarray, n_splits: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """按固定映射或排序后的分组生成交叉验证划分。"""
    unique = np.unique(groups)
    if n_splits == N_OUTER_FOLDS and ACTIVE_FOLD_MAP is not None:
        missing = [float(group) for group in unique if float(group) not in ACTIVE_FOLD_MAP]
        if missing:
            raise ValueError(f"Fold manifest lacks groups: {missing}")
        fold_ids = np.asarray([ACTIVE_FOLD_MAP[float(group)] for group in groups])
    else:
        fold_by_group = {
            float(group): index % n_splits
            for index, group in enumerate(np.sort(unique))
        }
        fold_ids = np.asarray([fold_by_group[float(group)] for group in groups])
    return [
        (
            np.flatnonzero(fold_ids != fold),
            np.flatnonzero(fold_ids == fold),
        )
        for fold in sorted(np.unique(fold_ids))
    ]


def _trapezoid(y: np.ndarray, x: np.ndarray, axis: int = -1) -> np.ndarray:
    """兼容不同 NumPy 版本的梯形积分。"""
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
    target_range = float(np.max(y) - np.min(y))
    rmse = float(np.sqrt(mean_squared_error(y, pred)))
    return {
        "rmse_nm": rmse,
        "mae_nm": float(mean_absolute_error(y, pred)),
        "r2": float(r2_score(y, pred)),
        "bias_nm": float(err.mean()),
        "max_abs_error_nm": float(np.abs(err).max()),
        "rpd": float(np.std(y, ddof=1) / rmse),
        "rer": float(target_range / rmse),
    }


def grouped_pls(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_components: int = FIXED_COMPONENTS,
) -> tuple[dict[str, float], pd.DataFrame, np.ndarray]:
    """分组交叉验证拟合 PLS。"""
    n_splits = min(N_OUTER_FOLDS, len(np.unique(groups)))
    splits = grouped_splits(groups, n_splits)
    prediction = np.full(y.shape, np.nan, dtype=float)
    fold_rows: list[dict[str, float]] = []
    for fold, (train, test) in enumerate(splits, start=1):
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
    for fold, (_, test) in enumerate(splits, start=1):
        residuals.loc[test, "fold"] = fold
    residuals.attrs["fold_metrics"] = fold_rows
    return result, residuals, prediction


def random_pls(
    x: np.ndarray,
    y: np.ndarray,
    n_components: int = FIXED_COMPONENTS,
) -> dict[str, float]:
    """用随机 K 折验证固定成分数的 PLS。"""
    cv = KFold(n_splits=N_OUTER_FOLDS, shuffle=True, random_state=SEED)
    prediction = np.full(y.shape, np.nan, dtype=float)
    for train, test in cv.split(x, y):
        components = min(n_components, x.shape[1], len(train) - 1)
        model = make_pipeline(
            StandardScaler(with_mean=True, with_std=True),
            PLSRegression(n_components=components, scale=False, max_iter=1000),
        )
        model.fit(x[train], y[train])
        prediction[test] = model.predict(x[test]).ravel()
    return metrics(y, prediction)


def grouped_estimator_cv(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    estimator: object,
) -> tuple[dict[str, float], np.ndarray]:
    """按相同分组划分评估标准化模型。"""
    n_splits = min(N_OUTER_FOLDS, len(np.unique(groups)))
    splits = grouped_splits(groups, n_splits)
    prediction = np.full(y.shape, np.nan, dtype=float)
    for train, test in splits:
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
    """嵌套分组交叉验证选择成分数并评估性能。"""
    unique_groups = np.unique(groups)
    outer_splits = grouped_splits(groups, min(N_OUTER_FOLDS, len(unique_groups)))
    prediction = np.full(y.shape, np.nan, dtype=float)
    chosen: list[int] = []
    for train, test in outer_splits:
        inner_groups = groups[train]
        inner_splits = grouped_splits(
            inner_groups, min(N_INNER_FOLDS, len(np.unique(inner_groups)))
        )
        scores: dict[int, list[float]] = {c: [] for c in component_grid}
        for inner_train_rel, inner_val_rel in inner_splits:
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


def nested_adaptive_contiguous_summary(
    x: np.ndarray,
    wavenumbers: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    cutoffs: tuple[int, ...] = ADAPTIVE_CUTOFFS,
    component_grid: tuple[int, ...] = COMPONENT_GRID,
) -> tuple[dict[str, float], np.ndarray, pd.DataFrame]:
    """在分组交叉验证中选择连续区间上限和 PLS 成分数。"""
    features = {}
    for cutoff in cutoffs:
        summary = envelope_summary_view(
            x, wavenumbers, (100.0, float(cutoff))
        )[1]
        features[cutoff] = summary
    outer_splits = grouped_splits(groups, min(N_OUTER_FOLDS, len(np.unique(groups))))
    prediction = np.full(y.shape, np.nan, dtype=float)
    selection_rows: list[dict[str, float | int]] = []
    for fold, (train, test) in enumerate(outer_splits, start=1):
        inner_groups = groups[train]
        inner_splits = grouped_splits(
            inner_groups, min(N_INNER_FOLDS, len(np.unique(inner_groups)))
        )
        scores: dict[tuple[int, int], list[float]] = {
            (cutoff, requested): []
            for cutoff in cutoffs
            for requested in component_grid
        }
        for inner_train_rel, inner_val_rel in inner_splits:
            inner_train = train[inner_train_rel]
            inner_val = train[inner_val_rel]
            for cutoff in cutoffs:
                feature_matrix = features[cutoff]
                for requested in component_grid:
                    components = min(
                        requested, feature_matrix.shape[1], len(inner_train) - 1
                    )
                    model = make_pipeline(
                        StandardScaler(),
                        PLSRegression(
                            n_components=components, scale=False, max_iter=1000
                        ),
                    )
                    model.fit(feature_matrix[inner_train], y[inner_train])
                    pred = model.predict(feature_matrix[inner_val]).ravel()
                    scores[(cutoff, requested)].append(
                        np.sqrt(mean_squared_error(y[inner_val], pred))
                    )
        best_pair = min(scores, key=lambda pair: np.mean(scores[pair]))
        best_scores = np.asarray(scores[best_pair], dtype=float)
        best_mean = float(best_scores.mean())
        best_se = float(best_scores.std(ddof=1) / np.sqrt(len(best_scores)))
        eligible = [
            pair
            for pair, values in scores.items()
            if np.mean(values) <= best_mean + best_se
        ]
        selected_cutoff, selected_components = min(
            eligible, key=lambda pair: (pair[0], pair[1])
        )
        feature_matrix = features[selected_cutoff]
        components = min(selected_components, feature_matrix.shape[1], len(train) - 1)
        model = make_pipeline(
            StandardScaler(),
            PLSRegression(n_components=components, scale=False, max_iter=1000),
        )
        model.fit(feature_matrix[train], y[train])
        prediction[test] = model.predict(feature_matrix[test]).ravel()
        selection_rows.append(
            {
                "fold": fold,
                "selected_cutoff_cm-1": selected_cutoff,
                "selected_components": selected_components,
                "inner_rmse": float(np.mean(scores[(selected_cutoff, selected_components)])),
                "inner_rmse_se": float(
                    np.std(scores[(selected_cutoff, selected_components)], ddof=1)
                    / np.sqrt(len(scores[(selected_cutoff, selected_components)]))
                ),
                "selection_rule": "minimum cutoff within 1-SE of best inner RMSE",
            }
        )
    return metrics(y, prediction), prediction, pd.DataFrame(selection_rows)


def nested_dummy(
    y: np.ndarray, groups: np.ndarray
) -> tuple[dict[str, float], np.ndarray]:
    """用外层训练均值作为基线。"""
    outer_splits = grouped_splits(groups, min(N_OUTER_FOLDS, len(np.unique(groups))))
    prediction = np.full(y.shape, np.nan, dtype=float)
    for train, test in outer_splits:
        prediction[test] = float(np.mean(y[train]))
    return metrics(y, prediction), prediction


def paired_group_bootstrap_difference(
    y: np.ndarray,
    prediction_a: np.ndarray,
    prediction_b: np.ndarray,
    groups: np.ndarray,
    n_bootstrap: int = N_BOOTSTRAP,
    random_state: int = SEED,
) -> dict[str, float]:
    """对两组预测的 RMSE 差值做配对 bootstrap。"""
    rng = np.random.default_rng(random_state)
    unique = np.unique(groups)
    draws = []
    for _ in range(n_bootstrap):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([np.flatnonzero(groups == group) for group in sampled])
        rmse_a = np.sqrt(np.mean(np.square(prediction_a[indices] - y[indices])))
        rmse_b = np.sqrt(np.mean(np.square(prediction_b[indices] - y[indices])))
        draws.append(rmse_a - rmse_b)
    return {
        "delta_rmse_nm": float(
            np.sqrt(np.mean(np.square(prediction_a - y)))
            - np.sqrt(np.mean(np.square(prediction_b - y)))
        ),
        "delta_ci_low": float(np.quantile(draws, 0.025)),
        "delta_ci_high": float(np.quantile(draws, 0.975)),
        "n_bootstrap": n_bootstrap,
    }


def repeated_grouped_pls(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_repeats: int = N_REPEATED_GROUPED,
    n_components: int = FIXED_COMPONENTS,
) -> pd.DataFrame:
    """在多组随机分组划分上评估固定成分数 PLS。"""
    unique = np.unique(groups)
    rows: list[dict[str, float | int]] = []
    for repeat in range(n_repeats):
        rng = np.random.default_rng(SEED + repeat)
        shuffled = rng.permutation(unique)
        folds = np.array_split(shuffled, N_OUTER_FOLDS)
        prediction = np.full(y.shape, np.nan, dtype=float)
        for fold, test_groups in enumerate(folds, start=1):
            test_mask = np.isin(groups, test_groups)
            train = np.flatnonzero(~test_mask)
            test = np.flatnonzero(test_mask)
            components = min(n_components, x.shape[1], len(train) - 1)
            model = make_pipeline(
                StandardScaler(with_mean=True, with_std=True),
                PLSRegression(n_components=components, scale=False, max_iter=1000),
            )
            model.fit(x[train], y[train])
            prediction[test] = model.predict(x[test]).ravel()
        rows.append({"repeat": repeat + 1, **metrics(y, prediction)})
    return pd.DataFrame(rows)


def grouped_bootstrap_metrics(
    y: np.ndarray,
    prediction: np.ndarray,
    groups: np.ndarray,
    n_bootstrap: int = N_BOOTSTRAP,
    random_state: int = SEED,
) -> pd.DataFrame:
    """按完整粒径组 bootstrap 嵌套交叉验证预测。"""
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
    """按粒径组置换标签，保留组内重复谱。"""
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


def adaptive_conditional_permutation_test(
    x: np.ndarray,
    wavenumbers: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    selection: pd.DataFrame,
    n_permutations: int = 1000,
    random_state: int = SEED,
) -> pd.DataFrame:
    """固定观测到的自适应选择后置换组标签。"""
    features = {
        cutoff: envelope_summary_view(x, wavenumbers, (100.0, float(cutoff)))[1]
        for cutoff in ADAPTIVE_CUTOFFS
    }
    fold_splits = grouped_splits(groups, min(N_OUTER_FOLDS, len(np.unique(groups))))
    rng = np.random.default_rng(random_state)
    unique_groups = np.unique(groups)
    group_targets = np.asarray([y[groups == group][0] for group in unique_groups])
    rows: list[dict[str, float | int | str]] = []
    for permutation in range(n_permutations):
        shuffled_targets = rng.permutation(group_targets)
        target_by_group = dict(zip(unique_groups, shuffled_targets))
        shuffled = np.asarray([target_by_group[group] for group in groups])
        prediction = np.full(y.shape, np.nan, dtype=float)
        for fold, (train, test) in enumerate(fold_splits, start=1):
            selected = selection.loc[selection["fold"] == fold].iloc[0]
            cutoff = int(selected["selected_cutoff_cm-1"])
            components = int(selected["selected_components"])
            feature_matrix = features[cutoff]
            model = make_pipeline(
                StandardScaler(with_mean=True, with_std=True),
                PLSRegression(
                    n_components=min(components, feature_matrix.shape[1], len(train) - 1),
                    scale=False,
                    max_iter=1000,
                ),
            )
            model.fit(feature_matrix[train], shuffled[train])
            prediction[test] = model.predict(feature_matrix[test]).ravel()
        rows.append(
            {
                "permutation": permutation,
                "permutation_unit": "diameter_group",
                **metrics(shuffled, prediction),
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
    """构造不使用目标值的紧凑上包络特征。"""
    mask = (wavenumbers >= bounds[0]) & (wavenumbers <= bounds[1])
    wn = wavenumbers[mask]
    signal = np.nan_to_num(x[:, mask], nan=0.0, posinf=0.0, neginf=0.0)
    if signal.shape[1] < 5:
        raise ValueError("The selected spectral region is too short for envelope extraction.")
    smooth_window = min(SAVGOL_WINDOW, signal.shape[1] if signal.shape[1] % 2 else signal.shape[1] - 1)
    smooth = savgol_filter(signal, window_length=smooth_window, polyorder=SAVGOL_POLYORDER, axis=1)
    envelope = maximum_filter1d(smooth, size=window_points, axis=1, mode="nearest")
    sampled = np.arange(0, signal.shape[1], stride)
    # 保留包络幅度和局部信号/包络形状。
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
    """按波数分箱汇总包络和光谱形状。"""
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
        absolute_signal = np.abs(local_signal)
        features.extend(
            [
                local_signal.mean(axis=1),
                local_signal.std(axis=1),
                local_signal.max(axis=1),
                local_envelope.mean(axis=1),
                _trapezoid(local_envelope, local_wn, axis=1) / width,
                (absolute_signal * local_wn).sum(axis=1)
                / np.maximum(absolute_signal.sum(axis=1), np.finfo(float).eps),
            ]
        )
        labels.extend([float(local_wn.mean())] * 6)
    return np.asarray(labels), np.column_stack(features)


def make_views(root: Path) -> tuple[dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], dict]:
    """加载数据集和光谱视图。"""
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

    # SNV/MM 全谱文件与 LF/RB 预处理配对，统一使用 LF 全谱别名。
    for alias, source in (("snv_global", "snv_lf_global"), ("mm_global", "mm_lf_global")):
        if source in views:
            views[alias] = views[source]

    # 全谱文件提供低波数和指纹区视图。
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
    """拟合全数据 PLS，并计算留出集置换重要性。"""
    splits = grouped_splits(groups, N_OUTER_FOLDS)
    importance = np.zeros(x.shape[1], dtype=float)
    for train, test in splits:
        model = make_pipeline(
            StandardScaler(),
            PLSRegression(
                n_components=min(FIXED_COMPONENTS, x.shape[1], len(train) - 1),
                scale=False,
                max_iter=1000,
            ),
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


def write_provenance(
    out: Path, n_permutations: int, data_root: Path, fold_manifest: Path
) -> None:
    """记录包版本和分析参数。"""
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
        "fold_manifest": str(fold_manifest),
        "random_cv": "KFold(shuffle=True, random_state=42)",
        "inner_folds": N_INNER_FOLDS,
        "fixed_pls_components": FIXED_COMPONENTS,
        "nested_component_grid": list(COMPONENT_GRID),
        "adaptive_contiguous_cutoffs_cm-1": list(ADAPTIVE_CUTOFFS),
        "adaptive_selection_rule": "minimum cutoff within 1-SE of best inner RMSE",
        "adaptive_contiguous_bins": N_BINS,
        "repeated_grouped_repeats": N_REPEATED_GROUPED,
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
    global ACTIVE_FOLD_MAP
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_ROOT,
        help="Directory containing the microgel_size_*/data/*.parquet benchmark files.",
    )
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--n-permutations", type=int, default=1000)
    parser.add_argument(
        "--fold-manifest",
        type=Path,
        default=FOLD_MANIFEST_PATH,
        help="固定外层分组映射；默认使用提交版 manifest。",
    )
    args = parser.parse_args()
    ACTIVE_FOLD_MAP = load_fold_manifest(args.fold_manifest)
    args.out.mkdir(parents=True, exist_ok=True)
    write_provenance(args.out, args.n_permutations, args.data_root, args.fold_manifest)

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
    random_rows = []
    for name, (wn, x, target) in sorted(views.items()):
        random_rows.append({"view": name, "features": x.shape[1], **random_pls(x, target)})
    pd.DataFrame(random_rows).sort_values(["rmse_nm", "mae_nm"]).to_csv(
        args.out / "random_cv_summary.csv", index=False
    )
    pd.concat(residuals, ignore_index=True).to_csv(args.out / "residuals.csv", index=False)
    (args.out / "dataset_inventory.json").write_text(json.dumps(inventory, indent=2), encoding="utf-8")

    # 对候选特征和最佳原始低频基线做嵌套分组验证及组 bootstrap。
    nested_rows: list[dict] = []
    bootstrap_rows: list[pd.DataFrame] = []
    nested_predictions: dict[str, np.ndarray] = {}
    for name in ("rb_envelope_summary_fusion", "rb_measured_low", "raw_envelope_summary_fusion"):
        wn, x, target = views[name]
        nested_result, prediction, chosen = nested_grouped_pls(x, target, groups)
        nested_predictions[name] = prediction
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

    # 自适应连续摘要：在每个外层训练集内选择区间上限和成分数。
    rb_wn, rb_x, rb_target = views["rb_global"]
    fixed_cutoff_rows: list[dict[str, float | int]] = []
    for cutoff in ADAPTIVE_CUTOFFS:
        cutoff_wn, cutoff_x = envelope_summary_view(
            rb_x, rb_wn, (100.0, float(cutoff))
        )
        fixed_result, _, _ = grouped_pls(cutoff_x, rb_target, groups)
        fixed_cutoff_rows.append(
            {
                "cutoff_cm-1": cutoff,
                "features": cutoff_x.shape[1],
                **fixed_result,
            }
        )
    pd.DataFrame(fixed_cutoff_rows).to_csv(
        args.out / "adaptive_cutoff_fixed.csv", index=False
    )
    adaptive_result, adaptive_prediction, adaptive_selection = (
        nested_adaptive_contiguous_summary(rb_x, rb_wn, rb_target, groups)
    )
    nested_predictions["rb_contiguous_envelope_summary_adaptive"] = adaptive_prediction
    adaptive_boot = grouped_bootstrap_metrics(
        rb_target, adaptive_prediction, groups
    )
    adaptive_ci = adaptive_boot.quantile([0.025, 0.975])
    pd.DataFrame(
        [
            {
                "view": "rb_contiguous_envelope_summary_adaptive",
                "features": 144,
                **adaptive_result,
                "rmse_ci_low": float(adaptive_ci.loc[0.025, "rmse_nm"]),
                "rmse_ci_high": float(adaptive_ci.loc[0.975, "rmse_nm"]),
                "r2_ci_low": float(adaptive_ci.loc[0.025, "r2"]),
                "r2_ci_high": float(adaptive_ci.loc[0.975, "r2"]),
            }
        ]
    ).to_csv(
        args.out / "adaptive_cutoff_nested.csv", index=False
    )
    adaptive_selection.to_csv(args.out / "adaptive_cutoff_selection.csv", index=False)
    fixed_nested_prediction = nested_predictions["rb_envelope_summary_fusion"]
    paired_adaptive = paired_group_bootstrap_difference(
        rb_target, adaptive_prediction, fixed_nested_prediction, groups
    )
    pd.DataFrame([paired_adaptive]).to_csv(
        args.out / "adaptive_vs_fixed_nested_bootstrap.csv", index=False
    )
    nested_dummy_result, nested_dummy_prediction = nested_dummy(rb_target, groups)
    adaptive_dummy_result = {
        "view": "adaptive_nested_dummy",
        "features": 0,
        **nested_dummy_result,
    }
    pd.DataFrame([adaptive_dummy_result]).to_csv(
        args.out / "adaptive_nested_dummy.csv", index=False
    )
    adaptive_prediction_frame = pd.DataFrame(
        {
            "target_nm": rb_target,
            "adaptive_prediction_nm": adaptive_prediction,
            "fixed_nested_prediction_nm": fixed_nested_prediction,
            "dummy_prediction_nm": nested_dummy_prediction,
            "adaptive_residual_nm": adaptive_prediction - rb_target,
            "fixed_nested_residual_nm": fixed_nested_prediction - rb_target,
            "dummy_residual_nm": nested_dummy_prediction - rb_target,
            "size_bin": pd.cut(
                rb_target,
                bins=[-np.inf, 300, 380, 430, np.inf],
                labels=["small_<300", "mid_300_380", "large_380_430", "very_large_>430"],
            ),
        }
    )
    adaptive_prediction_frame.to_csv(
        args.out / "adaptive_nested_predictions.csv", index=False
    )
    size_rows: list[dict[str, float | int | str]] = []
    for size_bin, subset in adaptive_prediction_frame.groupby("size_bin", observed=True):
        for model_name, prediction_column in (
            ("adaptive", "adaptive_prediction_nm"),
            ("dummy", "dummy_prediction_nm"),
        ):
            model_metrics = metrics(
                subset["target_nm"].to_numpy(),
                subset[prediction_column].to_numpy(),
            )
            size_rows.append(
                {
                    "model": model_name,
                    "size_bin": str(size_bin),
                    "n_spectra": len(subset),
                    "n_diameter_groups": int(subset["target_nm"].nunique()),
                    **model_metrics,
                }
            )
    pd.DataFrame(size_rows).to_csv(
        args.out / "adaptive_size_bin_comparison.csv", index=False
    )
    adaptive_null = adaptive_conditional_permutation_test(
        rb_x,
        rb_wn,
        rb_target,
        groups,
        adaptive_selection,
        n_permutations=args.n_permutations,
    )
    adaptive_null_rmse = adaptive_null["rmse_nm"].to_numpy()
    adaptive_observed_rmse = float(adaptive_result["rmse_nm"])
    adaptive_p = (
        1 + int(np.sum(adaptive_null_rmse <= adaptive_observed_rmse))
    ) / (len(adaptive_null_rmse) + 1)
    adaptive_null["empirical_p_rmse"] = adaptive_p
    adaptive_null.to_csv(
        args.out / "adaptive_target_permutation_test.csv", index=False
    )
    (args.out / "adaptive_target_permutation_summary.json").write_text(
        json.dumps(
            {
                "view": "rb_contiguous_envelope_summary_adaptive",
                "observed_rmse_nm": adaptive_observed_rmse,
                "n_permutations": int(len(adaptive_null_rmse)),
                "null_median_rmse_nm": float(np.median(adaptive_null_rmse)),
                "null_p95_rmse_nm": float(np.quantile(adaptive_null_rmse, 0.95)),
                "empirical_p_lower_tail": float(adaptive_p),
                "note": "Conditional on the observed outer-fold cutoff and component selections; exploratory and unadjusted for representation-family selection.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    adaptive_boot.insert(0, "view", "rb_contiguous_envelope_summary_adaptive")
    pd.concat([pd.concat(bootstrap_rows, ignore_index=True), adaptive_boot], ignore_index=True).to_csv(
        args.out / "bootstrap_metrics.csv", index=False
    )

    # 消融特征数量和潜变量复杂度，并与原两区间融合比较。
    ablation_rows: list[dict[str, float | int | str]] = []
    for bins in (12, 24, 48):
        _, contiguous = envelope_summary_view(
            rb_x, rb_wn, (100.0, 1850.0), n_bins=bins
        )
        for components in (6, 8, 12):
            result, _, _ = grouped_pls(
                contiguous, rb_target, groups, n_components=components
            )
            ablation_rows.append(
                {
                    "representation": "contiguous_100_1850",
                    "bins": bins,
                    "features": contiguous.shape[1],
                    "components": components,
                    **result,
                }
            )
    for components in (6, 8, 12):
        result, _, _ = grouped_pls(
            views["rb_envelope_summary_fusion"][1],
            rb_target,
            groups,
            n_components=components,
        )
        ablation_rows.append(
            {
                "representation": "rb_low_fingerprint_fusion",
                "bins": 48,
                "features": views["rb_envelope_summary_fusion"][1].shape[1],
                "components": components,
                **result,
            }
        )
    pd.DataFrame(ablation_rows).to_csv(
        args.out / "adaptive_ablation.csv", index=False
    )

    repeated_rows: list[pd.DataFrame] = []
    repeated_views = {
        "rb_envelope_summary_fusion": views["rb_envelope_summary_fusion"][1],
        "rb_contiguous_100_1850_summary": envelope_summary_view(
            rb_x, rb_wn, (100.0, 1850.0)
        )[1],
        "rb_contiguous_100_1500_summary": envelope_summary_view(
            rb_x, rb_wn, (100.0, 1500.0)
        )[1],
    }
    for name, feature_matrix in repeated_views.items():
        repeated = repeated_grouped_pls(feature_matrix, rb_target, groups)
        repeated.insert(0, "view", name)
        repeated_rows.append(repeated)
    pd.concat(repeated_rows, ignore_index=True).to_csv(
        args.out / "repeated_grouped_cv.csv", index=False
    )

    # 检查可能来自窗口、探头或样品瓶的尖峰。
    peak_rows: list[dict[str, float | int]] = []
    peak_targets = (375, 418, 447, 578, 750)
    raw_wn, raw_x, raw_y = views["raw_global"]
    peak_features: list[np.ndarray] = []
    ratio_features: list[np.ndarray] = []
    for peak in peak_targets:
        index = int(np.argmin(np.abs(raw_wn - peak)))
        local = (raw_wn >= peak - 15) & (raw_wn <= peak + 15)
        exclusion = np.abs(raw_wn - raw_wn[index]) <= 3
        baseline = np.median(raw_x[:, local & ~exclusion], axis=1)
        ratio = raw_x[:, index] / np.maximum(np.abs(baseline), np.finfo(float).eps)
        peak_features.append(raw_x[:, index])
        ratio_features.append(ratio)
        peak_rows.append(
            {
                "nominal_peak_cm-1": peak,
                "measured_wavenumber_cm-1": float(raw_wn[index]),
                "intensity_spearman": float(pd.Series(raw_x[:, index]).corr(pd.Series(raw_y), method="spearman")),
                "peak_to_local_baseline_spearman": float(pd.Series(ratio).corr(pd.Series(raw_y), method="spearman")),
            }
        )
    peak_matrix = np.column_stack(peak_features)
    ratio_matrix = np.column_stack(ratio_features)
    peak_result, _, _ = grouped_pls(peak_matrix, raw_y, groups, n_components=1)
    ratio_result, _, _ = grouped_pls(ratio_matrix, raw_y, groups, n_components=1)
    for row in peak_rows:
        row["peak_feature_rmse_nm"] = peak_result["rmse_nm"]
        row["peak_to_baseline_rmse_nm"] = ratio_result["rmse_nm"]
    pd.DataFrame(peak_rows).to_csv(
        args.out / "peak_size_association.csv", index=False
    )

    # 在候选视图上计算固定分组交叉验证基线。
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

    nonlinear_specs = {
        "rbf_svr": SVR(C=10.0, epsilon=0.1, gamma="scale", kernel="rbf"),
        "random_forest": RandomForestRegressor(
            n_estimators=300,
            max_features=1.0,
            min_samples_leaf=2,
            random_state=SEED,
            n_jobs=-1,
        ),
    }
    nonlinear_rows: list[dict[str, float | int | str]] = []
    for view_name in ("rb_envelope_summary_fusion", "rb_global"):
        _, nonlinear_x, nonlinear_y = views[view_name]
        for model_name, estimator in nonlinear_specs.items():
            result, _ = grouped_estimator_cv(
                nonlinear_x, nonlinear_y, groups, estimator
            )
            nonlinear_rows.append(
                {
                    "model": model_name,
                    "view": view_name,
                    "features": nonlinear_x.shape[1],
                    **result,
                }
            )
    pd.DataFrame(nonlinear_rows).to_csv(
        args.out / "nonlinear_grouped_cv.csv", index=False
    )

    # 候选特征的目标置换零分布。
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
    # 加 1 修正，避免经验 p 值为零。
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

    # 在原始和 RB 全谱上遮蔽连续区间，保持模型维度不变。
    masking_rows: list[dict] = []
    for name in ("rb_global", "raw_global"):
        wn, x, target = views[name]
        intervals = [(100, 150), (150, 250), (250, 400), (400, 600), (600, 800), (800, 1200), (1200, 1500), (1500, 1850)]
        for interval in intervals:
            masked = masked_views(x, wn, [interval])
            result, _, _ = grouped_pls(masked, target, groups)
            masking_rows.append({"view": name, "masked_low_cm-1": interval[0], "masked_high_cm-1": interval[1], **result})
    summary_wn, summary_x, summary_target = views["rb_envelope_summary_fusion"]
    intervals = [(100, 150), (150, 250), (250, 400), (400, 600), (600, 800), (800, 1200), (1200, 1500), (1500, 1850)]
    for interval in intervals:
        masked = masked_views(summary_x, summary_wn, [interval])
        result, _, _ = grouped_pls(masked, summary_target, groups)
        masking_rows.append(
            {
                "view": "rb_envelope_summary_fusion",
                "masked_low_cm-1": interval[0],
                "masked_high_cm-1": interval[1],
                **result,
            }
        )
    pd.DataFrame(masking_rows).to_csv(args.out / "spectral_masking.csv", index=False)

    # 比较不同预处理下紧凑包络融合特征的稳定性。
    stability_rows: list[pd.DataFrame] = []
    for preprocessing in ("raw", "snv", "lf", "rb"):
        name = f"{preprocessing}_envelope_summary_fusion"
        wn, x, target = views[name]
        model = make_pipeline(
            StandardScaler(),
            PLSRegression(
                n_components=min(FIXED_COMPONENTS, x.shape[1], len(target) - 1),
                scale=False,
                max_iter=1000,
            ),
        )
        importances = np.zeros(x.shape[1], dtype=float)
        splits = grouped_splits(groups, N_OUTER_FOLDS)
        for train, test in splits:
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

    # 计算“各视图均进入前 20%”的随机排序基线。
    null_rng = np.random.default_rng(SEED + 1)  # separate stream; does not alter other results
    view_features = {
        name: group["wavenumber_cm-1"].to_numpy() for name, group in stability.groupby("preprocessing")
    }
    bin_values = np.unique(np.concatenate(list(view_features.values())))
    overlap_null = []
    for _ in range(5000):
        hit_sets = []
        for labels in view_features.values():
            k = max(1, int(np.ceil(len(labels) * TOP_FRACTION)))
            chosen = null_rng.permutation(len(labels))[:k]
            hit_sets.append(np.isin(bin_values, labels[chosen]))
        overlap_null.append(int(np.all(hit_sets, axis=0).sum()))
    observed_all_views = int((stable_counts["n_preprocessing"] == len(view_features)).sum())
    (args.out / "stable_top_wavebands_chance_null.json").write_text(
        json.dumps(
            {
                "n_bins": int(bin_values.size),
                "n_views": int(len(view_features)),
                "observed_bins_in_all_views": observed_all_views,
                "null_mean_bins_in_all_views": float(np.mean(overlap_null)),
                "null_2.5_50_97.5_percentiles": [float(v) for v in np.percentile(overlap_null, [2.5, 50, 97.5])],
                "note": "Random ranking of features within each view; independent views assumed.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    # 保留特征相关结构，按粒径组置换目标后重算重要性。
    importance_null_rng = np.random.default_rng(SEED + 2)
    importance_null_overlap: list[int] = []
    unique_groups = np.unique(groups)
    group_values = np.asarray([rb_target[groups == group][0] for group in unique_groups])
    for permutation in range(100):
        shuffled_by_group = importance_null_rng.permutation(group_values)
        shuffled_target = np.asarray(
            [
                shuffled_by_group[np.flatnonzero(unique_groups == group)[0]]
                for group in groups
            ]
        )
        hit_sets = []
        for preprocessing in ("raw", "snv", "lf", "rb"):
            name = f"{preprocessing}_envelope_summary_fusion"
            _, x, _ = views[name]
            importances = np.zeros(x.shape[1], dtype=float)
            splits = grouped_splits(groups, N_OUTER_FOLDS)
            for train, test in splits:
                model = make_pipeline(
                    StandardScaler(),
                    PLSRegression(
                        n_components=min(FIXED_COMPONENTS, x.shape[1], len(train) - 1),
                        scale=False,
                        max_iter=1000,
                    ),
                )
                model.fit(x[train], shuffled_target[train])
                perm = permutation_importance(
                    model,
                    x[test],
                    shuffled_target[test],
                    n_repeats=1,
                    random_state=SEED + permutation,
                    scoring="neg_root_mean_squared_error",
                )
                importances += perm.importances_mean
            ranks = pd.Series(importances / N_OUTER_FOLDS).rank(
                ascending=False, method="first"
            )
            hit_sets.append(ranks.to_numpy() <= max(1, int(np.ceil(len(ranks) * TOP_FRACTION))))
        importance_null_overlap.append(int(np.all(hit_sets, axis=0).sum()))
    (args.out / "stable_top_wavebands_y_permutation_null.json").write_text(
        json.dumps(
            {
                "observed_bins_in_all_views": observed_all_views,
                "n_permutations": len(importance_null_overlap),
                "null_mean_bins_in_all_views": float(np.mean(importance_null_overlap)),
                "null_2.5_50_97.5_percentiles": [
                    float(v) for v in np.percentile(importance_null_overlap, [2.5, 50, 97.5])
                ],
                "permutation_unit": "diameter_group",
                "note": "The feature matrix and its correlation structure are retained; only group-level targets are permuted. Importance was recomputed with one held-out permutation repeat per fold.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 对选定视图计算留出集置换重要性。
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