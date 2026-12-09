"""根据验证结果生成 Raman 图件。"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator


LABELS = {
    "rb_envelope_summary_fusion": "RB envelope\nfusion",
    "raw_envelope_summary_low": "Raw envelope\nlow",
    "raw_envelope_summary_fusion": "Raw envelope\nfusion",
    "rb_envelope_summary_low": "RB envelope\nlow",
    "rb_measured_low": "RB measured low\nvector",
    "rb_fusion": "RB fusion\nvector",
    "raw_fingerprint": "Raw fingerprint",
    "raw_global": "Raw global",
}

# Okabe-Ito 色盲安全配色；线型和标记兼顾灰度打印。
SEQUENTIAL_COLORS = ["#0072B2", "#E69F00", "#009E73", "#D55E00"]

# Elsevier 图件宽度：90、140、190 mm。
MM = 1.0 / 25.4
W_SINGLE, W_ONE_HALF, W_DOUBLE = 90 * MM, 140 * MM, 190 * MM

# Elsevier 图形摘要：至少 1328 x 531 px，比例约 2.5:1。
GA_SIZE_IN = (13.0 / 2.54, 5.2 / 2.54)

MIN_FONT_PT = 7.0  # smallest text at final reproduction size
RASTER_DPI = 600   # TIFF copies for submission (vector PDF is the primary format)


def _pick_font() -> str:
    """优先使用 Arial，无则回退到兼容无衬线字体。"""
    from matplotlib import font_manager

    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"):
        if name in installed:
            return name
    return "DejaVu Sans"


def style() -> None:
    font = _pick_font()
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [font, "DejaVu Sans"],
            "mathtext.fontset": "custom",
            "mathtext.rm": font,
            "mathtext.it": f"{font}:italic",
            "mathtext.bf": f"{font}:bold",
            "mathtext.cal": font,
            "mathtext.sf": font,
            "mathtext.tt": font,
            "mathtext.default": "regular",
            "pdf.fonttype": 42,  # embed TrueType fonts (no Type 3 fonts)
            "ps.fonttype": 42,
            "font.size": 8,
            "axes.titlesize": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": MIN_FONT_PT,
            "ytick.labelsize": MIN_FONT_PT,
            "legend.fontsize": MIN_FONT_PT,
            "axes.linewidth": 0.6,
            "figure.dpi": 150,
            "savefig.dpi": RASTER_DPI,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def save(
    fig: plt.Figure, out: Path, stem: str,
    tight_layout_rect: tuple[float, float, float, float] | None = None,
) -> None:
    """输出矢量 PDF 和 LZW 压缩 TIFF。"""
    fig.tight_layout(rect=tight_layout_rect)
    fig.savefig(out / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(
        out / f"{stem}.tiff",
        bbox_inches="tight",
        dpi=RASTER_DPI,
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(fig)


def panel_label(ax: plt.Axes, text: str) -> None:
    """绘制加粗面板标签，标题放在论文图注中。"""
    ax.text(
        -0.02, 1.04, text, transform=ax.transAxes, ha="left", va="bottom",
        fontsize=9, fontweight="bold",
    )


def percentile_interval(values: np.ndarray) -> tuple[float, float]:
    low, high = np.quantile(values, [0.025, 0.975])
    return float(low), float(high)


def grouped_comparison_bootstrap(
    residuals: pd.DataFrame,
    views: list[str],
    reference: str,
    n_bootstrap: int = 1000,
    random_state: int = 42,
) -> pd.DataFrame:
    """对固定交叉验证 RMSE 及相对参考值的差异做组 bootstrap。"""
    subsets = {view: residuals[residuals["view"] == view].reset_index(drop=True) for view in views}
    target = subsets[reference]["target_nm"].to_numpy()
    if any(not np.array_equal(frame["target_nm"].to_numpy(), target) for frame in subsets.values()):
        raise ValueError("Selected residual views must have identical spectrum ordering.")
    groups = np.unique(target)
    group_indices = {group: np.flatnonzero(target == group) for group in groups}
    errors = {view: subsets[view]["residual_nm"].to_numpy() for view in views}
    rmse_draws = {view: np.empty(n_bootstrap) for view in views}
    difference_draws = {view: np.empty(n_bootstrap) for view in views}
    rng = np.random.default_rng(random_state)
    for draw in range(n_bootstrap):
        sampled = rng.choice(groups, size=len(groups), replace=True)
        indices = np.concatenate([group_indices[group] for group in sampled])
        reference_rmse = np.sqrt(np.mean(np.square(errors[reference][indices])))
        for view in views:
            current_rmse = np.sqrt(np.mean(np.square(errors[view][indices])))
            rmse_draws[view][draw] = current_rmse
            difference_draws[view][draw] = current_rmse - reference_rmse
    rows = []
    for view in views:
        point_rmse = float(np.sqrt(np.mean(np.square(errors[view]))))
        point_difference = point_rmse - float(np.sqrt(np.mean(np.square(errors[reference]))))
        rmse_low, rmse_high = percentile_interval(rmse_draws[view])
        difference_low, difference_high = percentile_interval(difference_draws[view])
        rows.append(
            {
                "view": view,
                "rmse_nm": point_rmse,
                "rmse_ci_low": rmse_low,
                "rmse_ci_high": rmse_high,
                "delta_rmse_nm": point_difference,
                "delta_ci_low": difference_low,
                "delta_ci_high": difference_high,
                "reference_view": reference,
                "n_bootstrap": n_bootstrap,
            }
        )
    return pd.DataFrame(rows)


def grouped_bin_bootstrap(
    residuals: pd.DataFrame,
    n_bootstrap: int = 1000,
    random_state: int = 123,
) -> pd.DataFrame:
    """在各粒径区间和模型内按粒径组 bootstrap 条件误差。"""
    rng = np.random.default_rng(random_state)
    rows = []
    for (model, size_bin), subset in residuals.groupby(
        ["model", "size_bin"], observed=True, sort=False
    ):
        subset = subset.reset_index(drop=True)
        targets = subset["target_nm"].to_numpy()
        residual = subset["residual_nm"].to_numpy()
        groups = np.unique(targets)
        group_indices = {group: np.flatnonzero(targets == group) for group in groups}
        draws = np.empty((n_bootstrap, 2))
        for draw in range(n_bootstrap):
            sampled = rng.choice(groups, size=len(groups), replace=True)
            indices = np.concatenate([group_indices[group] for group in sampled])
            draws[draw, 0] = np.sqrt(np.mean(np.square(residual[indices])))
            draws[draw, 1] = residual[indices].mean()
        rmse_low, rmse_high = percentile_interval(draws[:, 0])
        bias_low, bias_high = percentile_interval(draws[:, 1])
        rows.append({
            "model": model,
            "size_bin": size_bin,
            "n_spectra": len(subset),
            "n_diameter_groups": len(groups),
            "rmse_ci_low": rmse_low,
            "rmse_ci_high": rmse_high,
            "bias_ci_low": bias_low,
            "bias_ci_high": bias_high,
            "n_bootstrap": n_bootstrap,
        })
    return pd.DataFrame(rows)


def performance(out: Path, results: Path) -> None:
    summary = pd.read_csv(results / "cv_summary.csv")
    residuals = pd.read_csv(results / "residuals.csv")
    names = list(LABELS)
    data = summary[summary["view"].isin(names)].sort_values("rmse_nm").copy()
    bootstrap = grouped_comparison_bootstrap(
        residuals,
        names,
        reference="rb_envelope_summary_fusion",
    )
    bootstrap.to_csv(out / "fig1_group_bootstrap_intervals.csv", index=False)
    data = data.merge(bootstrap, on="view", suffixes=("", "_bootstrap"))
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(W_DOUBLE, 3.5),
        sharey=True,
        gridspec_kw={"width_ratios": [1.05, 1]},
    )
    y = np.arange(len(data))
    xerr = np.vstack(
        [data["rmse_nm"] - data["rmse_ci_low"], data["rmse_ci_high"] - data["rmse_nm"]]
    )
    colors = [
        SEQUENTIAL_COLORS[1] if view == "rb_envelope_summary_fusion" else SEQUENTIAL_COLORS[0]
        for view in data["view"]
    ]
    # 参考视图使用独立标记。
    markers = ["D" if view == "rb_envelope_summary_fusion" else "o" for view in data["view"]]
    for i, color in enumerate(colors):
        axes[0].errorbar(
            data["rmse_nm"].iloc[i],
            y[i],
            xerr=xerr[:, i : i + 1],
            fmt=markers[i],
            color=color,
            capsize=2.5,
            markersize=4.5,
            linewidth=1.0,
        )
    axes[0].set_ylabel("Raman representation")
    axes[0].set_yticks(y, [LABELS[n] for n in data["view"]])
    axes[0].set_xlabel("Fixed grouped-CV RMSE (nm)")
    panel_label(axes[0], "(a)")
    axes[0].set_xlim(max(0.0, data["rmse_ci_low"].min() - 3), data["rmse_ci_high"].max() + 4)
    axes[0].invert_yaxis()
    delta_err = np.vstack(
        [data["delta_rmse_nm"] - data["delta_ci_low"], data["delta_ci_high"] - data["delta_rmse_nm"]]
    )
    for i, color in enumerate(colors):
        axes[1].errorbar(
            data["delta_rmse_nm"].iloc[i],
            y[i],
            xerr=delta_err[:, i : i + 1],
            fmt=markers[i],
            color=color,
            capsize=2.5,
            markersize=4.5,
            linewidth=1.0,
        )
    axes[1].axvline(0, color="black", linewidth=0.8, linestyle="--")
    axes[1].set_xlabel("Paired $\\Delta$RMSE vs RB summary fusion (nm)")
    panel_label(axes[1], "(b)")
    axes[1].set_xlim(min(-2.5, data["delta_ci_low"].min() - 1), data["delta_ci_high"].max() + 2)
    axes[1].tick_params(axis="y", left=False, labelleft=False)
    save(fig, out, "fig1_model_comparison")


def nested_uncertainty(out: Path, results: Path) -> None:
    data = pd.read_csv(results / "nested_grouped_bootstrap.csv")
    labels_by_view = {
        "rb_envelope_summary_fusion": "RB envelope\nfusion",
        "raw_envelope_summary_fusion": "Raw envelope\nfusion",
        "rb_measured_low": "RB low\nvector",
    }
    adaptive = pd.read_csv(results / "adaptive_cutoff_nested.csv").iloc[0]
    dummy = pd.read_csv(results / "adaptive_nested_dummy.csv").iloc[0]
    data = pd.concat(
        [
            data,
            pd.DataFrame(
                [
                    {
                        "view": "adaptive_contiguous",
                        "rmse_nm": adaptive["rmse_nm"],
                        "rmse_ci_low": adaptive["rmse_ci_low"],
                        "rmse_ci_high": adaptive["rmse_ci_high"],
                    },
                    {
                        "view": "adaptive_dummy",
                        "rmse_nm": dummy["rmse_nm"],
                        "rmse_ci_low": np.nan,
                        "rmse_ci_high": np.nan,
                    },
                ]
            ),
        ],
        ignore_index=True,
    )
    labels_by_view.update(
        {
            "adaptive_contiguous": "Adaptive contiguous",
            "adaptive_dummy": "Adaptive dummy",
        }
    )
    labels = [labels_by_view[view] for view in data["view"]]
    y = np.arange(len(data))
    x = data["rmse_nm"].to_numpy()
    lo = x - data["rmse_ci_low"].to_numpy()
    hi = data["rmse_ci_high"].to_numpy() - x
    fig, ax = plt.subplots(figsize=(W_ONE_HALF, 2.4))
    finite = data["rmse_ci_low"].notna().to_numpy()
    ax.errorbar(
        x[finite],
        y[finite],
        xerr=np.vstack([lo[finite], hi[finite]]),
        fmt="o",
        color=SEQUENTIAL_COLORS[0],
        capsize=4,
        linewidth=1.2,
    )
    ax.plot(x[~finite], y[~finite], "D", color=SEQUENTIAL_COLORS[3], markersize=5)
    ax.set_yticks(y, labels)
    ax.set_xlabel("Nested grouped-CV RMSE (nm)")
    x_low = float(data["rmse_ci_low"].dropna().min()) - 4
    x_high = float(data["rmse_ci_high"].max()) + 3
    ax.set_xlim(max(0.0, x_low), x_high + 26)  # right margin holds the printed estimates
    for yi, center, low, high in zip(y, x, data["rmse_ci_low"], data["rmse_ci_high"]):
        interval = "n/a" if pd.isna(low) else f"[{low:.2f}, {high:.2f}]"
        ax.text(x_high, yi, f"{center:.2f} {interval}", va="center", fontsize=MIN_FONT_PT)
    ax.invert_yaxis()
    save(fig, out, "fig2_nested_uncertainty")


def masking(out: Path, results: Path) -> None:
    data = pd.read_csv(results / "spectral_masking.csv")
    fig, ax = plt.subplots(figsize=(W_ONE_HALF, 3.1))
    ax.axvspan(100, 800, color=SEQUENTIAL_COLORS[0], alpha=0.06, zorder=0)
    ax.axvspan(800, 1850, color=SEQUENTIAL_COLORS[1], alpha=0.10, zorder=0)
    for (name, color, marker, linestyle, label) in zip(
        ("raw_global", "rb_global", "rb_envelope_summary_fusion"),
        (SEQUENTIAL_COLORS[0], SEQUENTIAL_COLORS[3], SEQUENTIAL_COLORS[2]),
        ("o", "s", "^"),
        ("-", "-", "--"),
        ("Raw global", "RB global", "RB envelope summary"),
    ):
        subset = data[data["view"] == name].sort_values("masked_low_cm-1")
        for _, row in subset.iterrows():
            low = row["masked_low_cm-1"]
            high = row["masked_high_cm-1"]
            ax.hlines(
                row["rmse_nm"],
                low,
                high,
                color=color,
                linewidth=2.2,
                linestyle=linestyle,
                alpha=0.85,
            )
            ax.plot((low + high) / 2, row["rmse_nm"], marker, color=color, markersize=4)
    ax.axvline(800, color="#555555", linewidth=0.8, linestyle=":")
    ax.set_xlabel("Masked interval boundaries on original wavenumber axis (cm$^{-1}$)")
    ax.set_ylabel("Grouped-CV RMSE (nm)")
    ax.set_xlim(100, 1850)
    ax.set_xticks([100, 150, 250, 400, 600, 800, 1200, 1500, 1850])
    ax.tick_params(axis="x", labelrotation=35, labelsize=MIN_FONT_PT)
    for tick in ax.get_xticklabels():
        tick.set_ha("right")
    ax.grid(axis="x", color="#cccccc", linewidth=0.45, alpha=0.6)
    ax.set_ylim(data["rmse_nm"].min() - 2, data["rmse_nm"].max() + 5)
    ax.plot([], [], "o-", color=SEQUENTIAL_COLORS[0], linewidth=2.2, markersize=4, label="Raw global")
    ax.plot([], [], "s-", color=SEQUENTIAL_COLORS[3], linewidth=2.2, markersize=4, label="RB global")
    ax.plot([], [], "^--", color=SEQUENTIAL_COLORS[2], linewidth=2.2, markersize=4, label="RB envelope summary")
    ax.legend(frameon=False, ncol=1, loc="upper right")
    save(fig, out, "fig3_spectral_masking")


def size_errors(out: Path, results: Path) -> None:
    data = pd.read_csv(results / "adaptive_size_bin_comparison.csv")
    residual_frame = pd.read_csv(results / "adaptive_nested_predictions.csv")
    residuals = pd.concat([
        residual_frame[["size_bin", "target_nm", "adaptive_residual_nm"]]
        .rename(columns={"adaptive_residual_nm": "residual_nm"})
        .assign(model="Adaptive PLS"),
        residual_frame[["size_bin", "target_nm", "dummy_residual_nm"]]
        .rename(columns={"dummy_residual_nm": "residual_nm"})
        .assign(model="Mean-only baseline"),
    ], ignore_index=True)
    interval = grouped_bin_bootstrap(residuals)
    interval.to_csv(out / "fig4_size_bin_bootstrap_intervals.csv", index=False)
    summary = data.copy()
    summary["plot_model"] = summary["model"].map(
        {"adaptive": "Adaptive PLS", "dummy": "Mean-only baseline"}
    )
    summary = summary.merge(
        interval[["model", "size_bin", "rmse_ci_low", "rmse_ci_high",
                  "bias_ci_low", "bias_ci_high"]].rename(columns={"model": "plot_model"}),
        on=["plot_model", "size_bin"], how="left",
    )
    bins = summary[summary["plot_model"] == "Adaptive PLS"]
    fig, axes = plt.subplots(1, 2, figsize=(W_DOUBLE, 3.7), sharey=True)
    y = np.arange(len(bins))
    labels = []
    for value, n_spectra, n_groups in zip(
        bins["size_bin"], bins["n_spectra"], bins["n_diameter_groups"]
    ):
        interval_label = str(value).replace("small_<300", "≤300 nm")
        interval_label = interval_label.replace("mid_300_380", "300–380 nm")
        interval_label = interval_label.replace("large_380_430", "380–430 nm")
        interval_label = interval_label.replace("very_large_>430", ">430 nm")
        labels.append(f"{interval_label}  ({n_groups} groups; {n_spectra} spectra)")

    offset = 0.16
    model_styles = {
        "Adaptive PLS": (SEQUENTIAL_COLORS[0], "o", -offset),
        "Mean-only baseline": (SEQUENTIAL_COLORS[3], "s", offset),
    }
    for model, (color, marker, dy) in model_styles.items():
        subset = summary[summary["plot_model"] == model]
        axes[0].errorbar(
            subset["rmse_nm"], y + dy,
            xerr=np.vstack([
                subset["rmse_nm"] - subset["rmse_ci_low"],
                subset["rmse_ci_high"] - subset["rmse_nm"],
            ]),
            fmt=marker, color=color, ecolor=color, capsize=2.5,
            markersize=4, linewidth=1.0, label=model,
        )
    axes[0].set_ylabel("DLS diameter interval")
    panel_label(axes[0], "(a)")
    axes[0].set_xlim(0, float(summary["rmse_ci_high"].max()) + 10)
    axes[0].set_xlabel("RMSE (nm)")
    axes[0].set_yticks(y, labels)
    axes[1].axvline(0, color="black", linewidth=0.8)
    for model, (color, marker, dy) in model_styles.items():
        subset = summary[summary["plot_model"] == model]
        axes[1].errorbar(
            subset["bias_nm"], y + dy,
            xerr=np.vstack([
                subset["bias_nm"] - subset["bias_ci_low"],
                subset["bias_ci_high"] - subset["bias_nm"],
            ]),
            fmt=marker, color=color, ecolor=color, capsize=2.5,
            linewidth=1.0, markersize=4,
        )
    panel_label(axes[1], "(b)")
    axes[1].set_xlabel("Signed bias (nm)")
    axes[1].set_xlim(float(summary["bias_ci_low"].min()) - 12, float(summary["bias_ci_high"].max()) + 12)
    axes[1].tick_params(axis="y", left=False, labelleft=False)
    for ax in axes:
        ax.grid(axis="x", color="#dddddd", linewidth=0.45, zorder=0)
        ax.set_ylim(len(bins) - 0.5, -0.5)
    legend_handles = [
        Line2D([], [], color=color, marker=marker, linestyle="None", markersize=5,
               label=model)
        for model, (color, marker, _) in model_styles.items()
    ]
    axes[0].legend(legend_handles, [h.get_label() for h in legend_handles],
                   loc="upper left", frameon=False, fontsize=MIN_FONT_PT)
    axes[1].set_xlabel("Signed bias (nm; + = overprediction)")
    save(fig, out, "fig4_size_interval_errors")


def stable_bands(out: Path, results: Path) -> None:
    data = pd.read_csv(results / "stable_top_wavebands.csv")
    data = data.sort_values("wavenumber_cm-1")
    profile = pd.read_csv(results / "raw_spectrum_profile.csv")
    profile = profile[profile["wavenumber_cm-1"].between(100, 1850)]
    fig, ax = plt.subplots(figsize=(W_DOUBLE, 3.4))
    wave = data["wavenumber_cm-1"].to_numpy()
    stability = data["n_preprocessing"].to_numpy()
    spectrum_color = "#444444"
    ax.fill_between(
        profile["wavenumber_cm-1"],
        profile["intensity_q25"],
        profile["intensity_q75"],
        color=spectrum_color,
        alpha=0.16,
        label="Raw-spectrum interquartile range",
        linewidth=0,
    )
    ax.plot(
        profile["wavenumber_cm-1"],
        profile["intensity_median"],
        color=spectrum_color,
        linewidth=0.75,
        label="Median raw spectrum",
    )
    band_color = SEQUENTIAL_COLORS[0]
    rug_y = float(profile["intensity_q75"].max()) * 0.035
    ax.vlines(wave, 0, rug_y, color=band_color, alpha=0.5, linewidth=0.8)
    ax.scatter(
        wave,
        np.full_like(wave, rug_y),
        s=10 + 9 * stability,
        color=band_color,
        alpha=0.9,
        edgecolor="white",
        linewidth=0.45,
        label="Candidate-bin stability",
        zorder=3,
    )
    count_handles = [
        Line2D(
            [],
            [],
            color=band_color,
            marker="o",
            linestyle="None",
            markersize=np.sqrt(10 + 9 * count),
            markeredgecolor="white",
            label=f"{count}/4 preprocessing views",
        )
        for count in (1, 2, 3, 4)
    ]
    ax.set_xlabel("Wavenumber / spectral-bin center (cm$^{-1}$)")
    ax.set_ylabel("Raw intensity (a.u.)")
    ax.set_xlim(100, 1850)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=9))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.0f"))
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles + count_handles,
        labels + [handle.get_label() for handle in count_handles],
        frameon=False,
        fontsize=MIN_FONT_PT,
        loc="upper right",
        ncol=2,
    )
    save(fig, out, "fig5_stable_wavebands")


def interpretation_framework(out: Path, results: Path) -> None:
    """绘制区分计算发现和物理假设的框架图。"""
    fig, ax = plt.subplots(figsize=(W_DOUBLE, 3.0))
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 0.92)  # no in-figure title: the manuscript caption carries it
    ax.axis("off")

    columns = [
        (
            0.06,
            "Observed computational\nfindings",
            [
                "Low-wavenumber views\nshowed lower grouped-CV error",
                "Compact envelope summaries\nwere competitive with vectors",
                "Candidate positions recurred\nacross preprocessing views",
            ],
            SEQUENTIAL_COLORS[0],
        ),
        (
            1.06,
            "Plausible but unresolved\nsources",
            [
                "Collective or intermolecular\nresponse; solvent network",
                "Scattering, concentration,\nbackground, instrument response",
                "Polymer backbone and\nfunctional-group vibrations",
            ],
            SEQUENTIAL_COLORS[2],
        ),
        (
            2.06,
            "Required experimental\nvalidation",
            [
                "Blank-solvent and concentration\ncontrols",
                "Fixed acquisition conditions\nand instrument-response checks",
                "Independent batches and\northogonal size measurements",
            ],
            SEQUENTIAL_COLORS[1],
        ),
    ]
    for x, title, items, color in columns:
        box = FancyBboxPatch(
            (x, 0.12),
            0.88,
            0.72,
            boxstyle="round,pad=0.02,rounding_size=0.03",
            linewidth=1.1,
            edgecolor=color,
            facecolor=color,
            alpha=0.11,
        )
        ax.add_patch(box)
        ax.text(x + 0.44, 0.77, title, ha="center", va="center", fontsize=8, weight="bold")
        for i, item in enumerate(items):
            ax.text(
                x + 0.44,
                0.61 - i * 0.19,
                item,
                ha="center",
                va="center",
                fontsize=MIN_FONT_PT,
                linespacing=1.15,
            )
    for x in (0.95, 1.95):
        ax.add_patch(
            FancyArrowPatch(
                (x, 0.48),
                (x + 0.1, 0.48),
                arrowstyle="->",
                mutation_scale=12,
                linewidth=1.0,
                color="#555555",
            )
        )
    ax.text(
        1.5,
        0.03,
        "Low-wavenumber region: 100-800 cm$^{-1}$  |  "
        "Fingerprint region: 800-1850 cm$^{-1}$",
        ha="center",
        va="bottom",
        fontsize=MIN_FONT_PT,
        color="#555555",
    )
    save(fig, out, "fig6_interpretation_framework")


def validation_framework(out: Path) -> None:
    """Illustrate target-level grouping and the distinct range-warning split."""
    fig, ax = plt.subplots(figsize=(W_DOUBLE, 3.6))
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 1)
    ax.axis("off")
    columns = [
        (0.04, "Exact-diameter grouping",
         ["235 spectra; 45 recorded levels", "Same level stays in one fold",
          "Sample/batch independence unverified"], SEQUENTIAL_COLORS[0]),
        (1.04, "Prediction tasks",
         ["Interleaved: 5 outer / 4 inner folds",
          "Contiguous: 5 outer / 4 inner blocks",
          "Inner model and view selection"], SEQUENTIAL_COLORS[1]),
        (2.04, "Warning stress test",
         ["27 proper-training groups", "9 calibration + 9 test groups",
          "Boundary and spectral warnings"], SEQUENTIAL_COLORS[2]),
    ]
    for x, title, lines, color in columns:
        ax.add_patch(FancyBboxPatch(
            (x, 0.16), 0.90, 0.68, boxstyle="round,pad=0.02,rounding_size=0.03",
            linewidth=1.0, edgecolor=color, facecolor=color, alpha=0.12,
        ))
        ax.text(x + 0.45, 0.74, title, ha="center", va="center", weight="bold")
        for index, line in enumerate(lines):
            ax.text(x + 0.45, 0.57 - index * 0.14, line, ha="center", va="center",
                    fontsize=MIN_FONT_PT)
    for x in (0.95, 1.95):
        ax.add_patch(FancyArrowPatch(
            (x, 0.50), (x + 0.08, 0.50), arrowstyle="->",
            mutation_scale=11, linewidth=1.0, color="#555555",
        ))
    ax.text(1.5, 0.04, "Different splits address different questions; no external test set",
            ha="center", va="bottom", fontsize=MIN_FONT_PT, color="#444444")
    save(fig, out, "fig9_validation_framework")


def nested_group_predictions(out: Path, results: Path) -> None:
    """Show held-out group-mean predictions from the nested selector."""
    prediction = pd.read_csv(results / "grouped_regressor_predictions.csv")
    fig, ax = plt.subplots(figsize=(W_ONE_HALF, 3.5))
    ax.scatter(prediction["diameter_nm"], prediction["prediction_nm"],
               color=SEQUENTIAL_COLORS[0], s=23, alpha=0.85)
    ax.plot([200, 490], [200, 490], "--", color="#666666", linewidth=0.8)
    ax.set_xlabel("DLS diameter (nm)")
    ax.set_ylabel("Nested held-out prediction (nm)")
    ax.text(0.03, 0.97, "45 diameter groups", transform=ax.transAxes,
            ha="left", va="top")
    save(fig, out, "fig10_nested_group_predictions")


def low_wavenumber_descriptors(out: Path, results: Path) -> None:
    """Plot illustrative low-wavenumber associations at the diameter-group level."""
    from scipy.stats import spearmanr

    features = pd.read_csv(results / "low_wavenumber_features.csv")
    group = features.groupby("diameter_nm", as_index=False).mean()
    panels = (
        ("area_raw", "Raw low-region area ($10^6$)", 1e6),
        ("low_fingerprint_area_ratio", "Low/fingerprint area ratio", 1.0),
        ("peak_418_area_normalized", "Normalized local area: 418 cm$^{-1}$", 1.0),
        ("peak_578_area_normalized", "Normalized local area: 578 cm$^{-1}$", 1.0),
    )
    fig, axes = plt.subplots(2, 2, figsize=(W_DOUBLE, 5.2))
    for ax, (name, label, factor), letter in zip(axes.flat, panels, "abcd"):
        ax.scatter(group["diameter_nm"], group[name] / factor, color=SEQUENTIAL_COLORS[0], s=18, alpha=0.8)
        rho = spearmanr(group["diameter_nm"], group[name]).statistic
        ax.text(0.98, 1.04, rf"$\rho$ = {rho:.3f}", transform=ax.transAxes, ha="right", va="bottom")
        ax.set_xlabel("DLS diameter (nm)")
        ax.set_ylabel(label)
        panel_label(ax, letter)
    save(fig, out, "fig8_low_wavenumber_descriptors")


def range_and_applicability(out: Path, results: Path) -> None:
    """Plot contiguous-range predictions and exploratory warning combinations."""
    blocked = pd.read_csv(results / "size_range_applicability_predictions.csv")
    diagnostic = pd.read_csv(results / "spectral_applicability_predictions.csv")
    fig, axes = plt.subplots(1, 2, figsize=(W_DOUBLE, 3.2))
    edge = blocked["outside_training_range"].astype(bool)
    for mask, label, color in (
        (~edge, "Interior blocks", SEQUENTIAL_COLORS[0]),
        (edge, "Edge blocks", SEQUENTIAL_COLORS[3]),
    ):
        axes[0].scatter(
            blocked.loc[mask, "diameter_nm"], blocked.loc[mask, "prediction_nm"],
            s=20, color=color, label=label, alpha=0.85,
        )
    axes[0].plot([200, 490], [200, 490], "--", color="#666666", linewidth=0.8)
    axes[0].set_xlabel("DLS diameter (nm)")
    axes[0].set_ylabel("Held-out prediction (nm)")
    axes[0].legend(frameon=False)
    panel_label(axes[0], "a")

    for spectral, boundary, label, marker, color in (
        (False, False, "Neither", "o", SEQUENTIAL_COLORS[0]),
        (False, True, "Boundary only", "s", SEQUENTIAL_COLORS[1]),
        (True, False, "Spectral only", "^", SEQUENTIAL_COLORS[2]),
        (True, True, "Both", "D", SEQUENTIAL_COLORS[3]),
    ):
        mask = (diagnostic["spectral_warning"] == spectral) & (
            diagnostic["range_warning_80"] == boundary
        )
        axes[1].scatter(
            diagnostic.loc[mask, "diameter_nm"], diagnostic.loc[mask, "abs_error_nm"],
            s=23, marker=marker, color=color, label=label, alpha=0.85,
        )
    axes[1].axhline(50, color="#666666", linestyle="--", linewidth=0.8)
    axes[1].set_xlabel("DLS diameter (nm)")
    axes[1].set_ylabel("Absolute prediction error (nm)")
    axes[1].legend(
        title="Exploratory warnings", loc="upper center",
        bbox_to_anchor=(0.5, -0.25), ncol=2, frameon=False,
        fontsize=MIN_FONT_PT,
    )
    panel_label(axes[1], "b")
    save(fig, out, "fig7_range_applicability")


def graphical_abstract(out: Path, results: Path) -> None:
    """根据计算结果绘制 2.5:1 图形摘要。"""
    import json

    inventory = json.loads((results / "dataset_inventory.json").read_text(encoding="utf-8"))
    info = inventory["raw_global"]
    nested = json.loads((results / "grouped_regressor_summary.json").read_text(encoding="utf-8"))
    blocked = json.loads((results / "size_range_applicability_summary.json").read_text(encoding="utf-8"))
    intervals = json.loads((results / "range_aware_interval_summary.json").read_text(encoding="utf-8"))
    warning = intervals["intervals"]["80"]["support_boundary_warning"]

    fig, ax = plt.subplots(figsize=GA_SIZE_IN)
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 1)
    ax.axis("off")
    columns = [
        (
            0.06,
            "Validation\nreliability",
            [
                f"{info['rows']} spectra; {info['target_levels']} diameter levels",
                "Nested diameter-grouped CV",
                f"RMSE: {nested['nested_selected_model_metrics']['rmse_nm']:.2f} nm",
            ],
            SEQUENTIAL_COLORS[0],
        ),
        (
            1.06,
            "Range\ntransfer",
            [
                "Contiguous range holdout",
                f"RMSE: {blocked['blocked_metrics']['rmse_nm']:.2f} nm",
                f"Edge RMSE: {blocked['edge_blocks']['rmse_nm']:.2f} nm",
            ],
            SEQUENTIAL_COLORS[1],
        ),
        (
            2.06,
            "Applicability\nwarning",
            [
                "80% interval boundary",
                f"Outside range flagged: {warning['true_positive']}/18",
                f"In-range flagged: {warning['false_positive']}/27",
            ],
            SEQUENTIAL_COLORS[2],
        ),
    ]
    for x, title, items, color in columns:
        box = FancyBboxPatch(
            (x, 0.17),
            0.88,
            0.62,
            boxstyle="round,pad=0.02,rounding_size=0.03",
            linewidth=1.1,
            edgecolor=color,
            facecolor=color,
            alpha=0.13,
        )
        ax.add_patch(box)
        ax.text(x + 0.44, 0.69, title, ha="center", va="center", fontsize=8, weight="bold")
        for i, item in enumerate(items):
            ax.text(
                x + 0.44,
                0.50 - i * 0.14,
                item,
                ha="center",
                va="center",
                fontsize=MIN_FONT_PT,
                linespacing=1.1,
            )
    for x in (0.95, 1.95):
        ax.add_patch(
            FancyArrowPatch(
                (x, 0.48),
                (x + 0.1, 0.48),
                arrowstyle="->",
                mutation_scale=11,
                linewidth=1.0,
                color="#555555",
            )
        )
    ax.text(
        1.5,
        0.98,
        "Microgel size association in Raman spectra",
        ha="center",
        va="top",
        fontsize=8.5,
        weight="bold",
    )
    ax.text(
        1.5,
        0.05,
        "Exploratory analysis; independent experimental validation is needed",
        ha="center",
        va="bottom",
        fontsize=MIN_FONT_PT,
        color="#444444",
    )
    save(fig, out, "fig0_graphical_abstract")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("figures"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    style()
    performance(args.out, args.results)
    nested_uncertainty(args.out, args.results)
    masking(args.out, args.results)
    size_errors(args.out, args.results)
    stable_bands(args.out, args.results)
    interpretation_framework(args.out, args.results)
    range_and_applicability(args.out, args.results)
    validation_framework(args.out)
    nested_group_predictions(args.out, args.results)
    low_wavenumber_descriptors(args.out, args.results)
    graphical_abstract(args.out, args.results)
    print(f"Figures written to {args.out.resolve()}")


if __name__ == "__main__":
    main()
