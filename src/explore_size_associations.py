"""Scan low-wavenumber Raman shape for size-associated bands and ratios.

The scan uses per-spectrum low-region area normalization, aggregates repeated
spectra at each exact DLS diameter, and controls the wavelength search with a
max-statistic permutation test. Results are exploratory associations, not peak
assignments or causal evidence.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

import analyze_microgel_raman as analysis


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "ramanbench" / "microgel_size_raw_global" / "data" / "train-00000-of-00001.parquet"
OUTPUT = ROOT / "results"
SEED = 20261209
N_PERMUTATIONS = 5000
N_BOOTSTRAP = 3000
LOW = (100.0, 800.0)
BIN_WIDTH = 20.0


def group_normalized_spectra(
    wavenumbers: np.ndarray, spectra: np.ndarray, targets: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Normalize each spectrum by absolute low-region area, then average by size."""
    mask = (wavenumbers >= LOW[0]) & (wavenumbers <= LOW[1])
    wn = wavenumbers[mask]
    low = spectra[:, mask]
    scale = analysis._trapezoid(np.abs(low), wn, axis=1)
    if np.any(~np.isfinite(scale)) or np.any(scale <= 0):
        raise ValueError("Every spectrum must have positive finite low-region area.")
    normalized = low / scale[:, None]
    sizes = np.sort(np.unique(targets))
    group_profile = np.vstack([normalized[targets == size].mean(axis=0) for size in sizes])
    counts = np.asarray([(targets == size).sum() for size in sizes])
    return wn, sizes, group_profile, counts


def bin_profiles(
    wn: np.ndarray, profiles: np.ndarray, width: float = BIN_WIDTH
) -> tuple[np.ndarray, np.ndarray]:
    """Summarize normalized profiles in non-overlapping wavenumber bins."""
    edges = np.arange(LOW[0], LOW[1] + width, width)
    centers, values = [], []
    for left, right in zip(edges[:-1], edges[1:]):
        mask = (wn >= left) & (wn < right)
        if mask.sum() < 2:
            continue
        centers.append((left + right) / 2)
        values.append(analysis._trapezoid(profiles[:, mask], wn[mask], axis=1))
    return np.asarray(centers), np.column_stack(values)


def permutation_max_stat(
    x: np.ndarray, y: np.ndarray, n_permutations: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Two-sided Spearman p values adjusted by the permutation max statistic."""
    ranked_x = np.column_stack([rankdata(x[:, i]) for i in range(x.shape[1])])
    ranked_x -= ranked_x.mean(axis=0, keepdims=True)
    ranked_x /= np.sqrt(np.sum(ranked_x**2, axis=0, keepdims=True))
    ranked_y = rankdata(y)
    ranked_y -= ranked_y.mean()
    ranked_y /= np.sqrt(np.sum(ranked_y**2))
    observed = ranked_y @ ranked_x
    null_max = np.empty(n_permutations)
    for i in range(n_permutations):
        null_max[i] = np.max(np.abs(ranked_y[rng.permutation(len(y))] @ ranked_x))
    adjusted = np.asarray([(1 + np.sum(null_max >= abs(value))) / (n_permutations + 1) for value in observed])
    return observed, adjusted


def bootstrap_rho(x: np.ndarray, y: np.ndarray, draws: int, rng: np.random.Generator) -> tuple[float, float]:
    values = np.empty(draws)
    n = len(y)
    for i in range(draws):
        sample = rng.integers(0, n, n)
        values[i] = spearmanr(y[sample], x[sample]).statistic
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def main() -> None:
    rng = np.random.default_rng(SEED)
    wn, spectra, targets = analysis.read_dataset(DATA)
    wn, sizes, profiles, counts = group_normalized_spectra(wn, spectra, targets)
    centers, bins = bin_profiles(wn, profiles)
    rho, p_max = permutation_max_stat(bins, sizes, N_PERMUTATIONS, rng)
    scan = pd.DataFrame({
        "left_cm-1": centers - BIN_WIDTH / 2,
        "right_cm-1": centers + BIN_WIDTH / 2,
        "center_cm-1": centers,
        "spearman_rho": rho,
        "maxT_adjusted_p": p_max,
    }).sort_values("spearman_rho", key=lambda s: s.abs(), ascending=False)

    # Pre-specified local-window contrasts assess whether the scan's pattern
    # reflects redistribution among bands rather than a common signal scale.
    windows = [(365, 385), (408, 428), (437, 457), (568, 588), (740, 760)]
    window_values: dict[str, np.ndarray] = {}
    for left, right in windows:
        mask = (wn >= left) & (wn <= right)
        window_values[f"area_{left}_{right}_cm-1"] = analysis._trapezoid(profiles[:, mask], wn[mask], axis=1)
    contrasts = []
    for name, values in window_values.items():
        ci = bootstrap_rho(values, sizes, N_BOOTSTRAP, rng)
        contrasts.append({"feature": name, "spearman_rho": float(spearmanr(sizes, values).statistic), "bootstrap_ci_low": ci[0], "bootstrap_ci_high": ci[1]})
    for numerator, denominator in (("area_408_428_cm-1", "area_437_457_cm-1"), ("area_408_428_cm-1", "area_365_385_cm-1"), ("area_568_588_cm-1", "area_437_457_cm-1"), ("area_740_760_cm-1", "area_437_457_cm-1")):
        values = np.log(np.maximum(window_values[numerator], np.finfo(float).tiny) / np.maximum(window_values[denominator], np.finfo(float).tiny))
        ci = bootstrap_rho(values, sizes, N_BOOTSTRAP, rng)
        contrasts.append({"feature": f"log_ratio:{numerator}/{denominator}", "spearman_rho": float(spearmanr(sizes, values).statistic), "bootstrap_ci_low": ci[0], "bootstrap_ci_high": ci[1]})

    OUTPUT.mkdir(parents=True, exist_ok=True)
    scan.to_csv(OUTPUT / "size_association_wavenumber_scan.csv", index=False)
    pd.DataFrame({"diameter_nm": sizes, "n_spectra": counts, **{f"{w:.0f}_cm-1": profiles[:, i] for i, w in enumerate(wn)}}).to_csv(OUTPUT / "size_association_normalized_profiles.csv", index=False)
    pd.DataFrame(contrasts).sort_values("spearman_rho", key=lambda s: s.abs(), ascending=False).to_csv(OUTPUT / "size_association_peak_contrasts.csv", index=False)
    summary = {
        "n_spectra": int(len(targets)), "n_diameter_groups": int(len(sizes)),
        "normalization": "Per-spectrum absolute trapezoidal area over 100-800 cm-1; group mean at exact DLS diameter",
        "scan": {"bin_width_cm-1": BIN_WIDTH, "permutations": N_PERMUTATIONS, "multiple_testing": "two-sided permutation max-statistic across all low-wavenumber bins", "seed": SEED},
        "bootstrap": {"unit": "diameter groups", "replicates": N_BOOTSTRAP, "seed": SEED},
        "top_associations": scan.head(10).to_dict(orient="records"),
        "strongest_predefined_contrasts": sorted(contrasts, key=lambda row: abs(row["spearman_rho"]), reverse=True)[:8],
        "interpretation": "Relative spectral-shape associations are exploratory and do not identify molecular modes or establish causality.",
    }
    (OUTPUT / "size_association_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
