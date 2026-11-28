"""Generate publication figures from the validated microgel Raman results."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.ticker import FormatStrFormatter, MaxNLocator


LABELS = {
    "rb_envelope_summary_fusion": "RB envelope\nfusion",
    "raw_envelope_summary_low": "Raw envelope\nlow",
    "raw_envelope_summary_fusion": "Raw envelope\nfusion",
    "rb_envelope_summary_low": "RB envelope\nlow",
    "rb_measured_low": "RB low vector",
    "rb_fusion": "RB direct fusion",
    "raw_fingerprint": "Raw fingerprint",
    "raw_global": "Raw global",
}
# Within each figure, series are assigned in this order. Keeping the order
# figure-local avoids implying that a color represents the same variable in
# figures with different series definitions.
SEQUENTIAL_COLORS = ["#2f6db0", "#5a9e59", "#e6b800", "#c94747"]


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def save(fig: plt.Figure, out: Path, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(out / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{stem}.png", bbox_inches="tight")
    plt.close(fig)


def performance(out: Path, results: Path) -> None:
    data = pd.read_csv(results / "cv_summary.csv")
    names = list(LABELS)
    data = (
        data[data["view"].isin(names)]
        .set_index("view")
        .loc[names]
        .reset_index()
        .sort_values("rmse_nm")
    )
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.2, 3.6),
        sharey=True,
        gridspec_kw={"width_ratios": [1.15, 1]},
    )
    y = np.arange(len(data))
    color = SEQUENTIAL_COLORS[0]
    axes[0].barh(y, data["rmse_nm"], color=color, height=0.68)
    axes[0].set_ylabel("Raman representation")
    axes[0].set_yticks(y, [LABELS[n] for n in data["view"]])
    axes[0].set_xlabel("RMSE (nm)")
    axes[0].set_title("(a) Prediction error")
    axes[0].set_xlim(0, data["rmse_nm"].max() + 8)
    axes[0].invert_yaxis()
    axes[1].barh(y, data["r2"], color=color, height=0.68)
    axes[1].axvline(0, color="black", linewidth=0.7)
    axes[1].set_xlabel("$R^2$")
    axes[1].set_title("(b) Explained variance")
    axes[1].set_xlim(data["r2"].min() - 0.04, data["r2"].max() + 0.04)
    axes[1].tick_params(axis="y", left=False, labelleft=False)
    for i, value in enumerate(data["rmse_nm"]):
        axes[0].text(value + 0.8, i, f"{value:.1f}", va="center", fontsize=7)
    for i, value in enumerate(data["r2"]):
        axes[1].text(
            value + (0.008 if value >= 0 else -0.008),
            i,
            f"{value:.2f}",
            va="center",
            ha="left" if value >= 0 else "right",
            fontsize=7,
        )
    save(fig, out, "fig1_model_comparison")


def nested_uncertainty(out: Path, results: Path) -> None:
    data = pd.read_csv(results / "nested_grouped_bootstrap.csv")
    labels_by_view = {
        "rb_envelope_summary_fusion": "RB envelope\nfusion",
        "raw_envelope_summary_fusion": "Raw envelope\nfusion",
        "rb_measured_low": "RB low\nvector",
    }
    labels = [labels_by_view[view] for view in data["view"]]
    x = np.arange(len(data))
    y = data["rmse_nm"].to_numpy()
    lo = y - data["rmse_ci_low"].to_numpy()
    hi = data["rmse_ci_high"].to_numpy() - y
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    ax.errorbar(
        x,
        y,
        yerr=[lo, hi],
        fmt="o",
        color=SEQUENTIAL_COLORS[0],
        capsize=4,
        linewidth=1.2,
    )
    ax.set_xticks(x, labels)
    ax.set_ylabel("Nested grouped-CV RMSE (nm)")
    ax.set_title("Nested validation with group-bootstrap 95% intervals")
    save(fig, out, "fig2_nested_uncertainty")


def masking(out: Path, results: Path) -> None:
    data = pd.read_csv(results / "spectral_masking.csv")
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    for (name, color) in zip(
        ("raw_global", "rb_global"), SEQUENTIAL_COLORS[:2]
    ):
        subset = data[data["view"] == name].sort_values("masked_low_cm-1")
        center = (subset["masked_low_cm-1"] + subset["masked_high_cm-1"]) / 2
        ax.plot(center, subset["rmse_nm"], "o-", label=name.replace("_", " ").upper(), color=color)
    ax.set_xlabel("Center of masked interval (cm$^{-1}$)")
    ax.set_ylabel("Grouped-CV RMSE (nm)")
    ax.set_title("Sensitivity to contiguous spectral masking")
    ax.legend(frameon=False)
    save(fig, out, "fig3_spectral_masking")


def size_errors(out: Path, results: Path) -> None:
    data = pd.read_csv(results / "error_by_size_bin.csv")
    data = data[data["view"] == "rb_envelope_summary_fusion"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.1), sharex=True)
    x = np.arange(len(data))
    labels = []
    for value, n in zip(data["size_bin"], data["n"]):
        labels.append(str(value).replace("_", "\n") + f"\n(n={n})")

    axes[0].bar(x, data["rmse_nm"], color=SEQUENTIAL_COLORS[0], width=0.68)
    axes[0].set_ylabel("RMSE (nm)")
    axes[0].set_title("(a) Error magnitude")
    axes[0].set_ylim(0, 95)
    for i, value in enumerate(data["rmse_nm"]):
        axes[0].text(i, value + 2, f"{value:.1f}", ha="center", fontsize=7)

    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].plot(
        x,
        data["bias_nm"],
        "o-",
        color=SEQUENTIAL_COLORS[1],
        linewidth=1.2,
        markersize=5,
    )
    axes[1].set_ylabel("Signed bias (nm)")
    axes[1].set_title("(b) Directional bias")
    axes[1].set_ylim(-95, 65)
    for i, value in enumerate(data["bias_nm"]):
        axes[1].text(
            i,
            value + (5 if value >= 0 else -8),
            f"{value:+.1f}",
            ha="center",
            va="bottom" if value >= 0 else "top",
            fontsize=7,
        )

    for ax in axes:
        ax.set_xticks(x, labels)
        ax.set_xlabel("DLS diameter interval")
        ax.spines["bottom"].set_position(("outward", 3))
    fig.suptitle("Prediction error across particle-size intervals", y=1.02)
    save(fig, out, "fig4_size_interval_errors")


def stable_bands(out: Path, results: Path) -> None:
    data = pd.read_csv(results / "stable_top_wavebands.csv")
    data = data.sort_values("wavenumber_cm-1")
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    wave = data["wavenumber_cm-1"].to_numpy()
    stability = data["n_preprocessing"].to_numpy()
    color = SEQUENTIAL_COLORS[0]
    ax.vlines(wave, 0, stability, color=color, alpha=0.32, linewidth=0.8)
    ax.scatter(
        wave,
        stability,
        s=18 + 7 * stability,
        color=color,
        alpha=0.9,
        edgecolor="white",
        linewidth=0.45,
        zorder=3,
    )
    top = data.nlargest(8, "n_preprocessing").sort_values("wavenumber_cm-1")
    for i, (_, row) in enumerate(top.iterrows()):
        offset = 8 if i % 2 == 0 else -14
        ax.annotate(
            f"{row['wavenumber_cm-1']:.0f}",
            (row["wavenumber_cm-1"], row["n_preprocessing"]),
            xytext=(0, offset),
            textcoords="offset points",
            ha="center",
            va="bottom" if offset > 0 else "top",
            fontsize=7,
            color=color,
        )
    ax.set_xlabel("Candidate wavenumber (cm$^{-1}$)")
    ax.set_ylabel("Stability count")
    ax.set_title("Stable candidate wavebands across preprocessing views")
    ax.set_xlim(max(0, wave.min() - 70), wave.max() + 70)
    ax.set_ylim(0, max(stability) + 2.5)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=8))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.0f"))
    save(fig, out, "fig5_stable_wavebands")


def interpretation_framework(out: Path, results: Path) -> None:
    """Draw a non-quantitative framework separating findings from hypotheses."""
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 1)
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
        ax.text(x + 0.44, 0.77, title, ha="center", va="center", fontsize=9, weight="bold")
        for i, item in enumerate(items):
            ax.text(
                x + 0.44,
                0.61 - i * 0.19,
                item,
                ha="center",
                va="center",
                fontsize=7.2,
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
        0.97,
        "Interpretation framework: association is not mechanism",
        ha="center",
        va="top",
        fontsize=10,
        weight="bold",
    )
    ax.text(
        1.5,
        0.03,
        "Low-wavenumber region: 100-800 cm$^{-1}$  |  "
        "Fingerprint region: 800-1850 cm$^{-1}$",
        ha="center",
        va="bottom",
        fontsize=7.5,
        color="#555555",
    )
    save(fig, out, "fig6_interpretation_framework")


def graphical_abstract(out: Path) -> None:
    """Summarize the main grouped-validation result and its interpretation limits."""
    fig, ax = plt.subplots(figsize=(5.0, 2.25))
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 1)
    ax.axis("off")
    columns = [
        (
            0.06,
            "Grouped Raman\ncomparison",
            [
                "235 spectra; 45 sizes",
                "Diameter-grouped CV",
                "Low-frequency views led",
            ],
            SEQUENTIAL_COLORS[0],
        ),
        (
            1.06,
            "Predictive result",
            [
                "Envelope summary fusion",
                "Nested RMSE: 58.94 nm",
                "$R^2$ 0.121; CI spans zero",
            ],
            SEQUENTIAL_COLORS[2],
        ),
        (
            2.06,
            "Next experiments",
            [
                "Blank-solvent controls",
                "Concentration controls",
                "Independent batches, DLS",
            ],
            SEQUENTIAL_COLORS[1],
        ),
    ]
    for x, title, items, color in columns:
        box = FancyBboxPatch(
            (x, 0.16),
            0.88,
            0.68,
            boxstyle="round,pad=0.02,rounding_size=0.03",
            linewidth=1.1,
            edgecolor=color,
            facecolor=color,
            alpha=0.11,
        )
        ax.add_patch(box)
        ax.text(x + 0.44, 0.75, title, ha="center", va="center", fontsize=8.8, weight="bold")
        for i, item in enumerate(items):
            ax.text(
                x + 0.44,
                0.58 - i * 0.14,
                item,
                ha="center",
                va="center",
                fontsize=7.4,
                linespacing=1.12,
            )
    for x in (0.95, 1.95):
        ax.add_patch(
            FancyArrowPatch(
                (x, 0.5),
                (x + 0.1, 0.5),
                arrowstyle="->",
                mutation_scale=11,
                linewidth=1.0,
                color="#555555",
            )
        )
    ax.text(
        1.5,
        0.97,
        "Microgel size association in Raman spectra",
        ha="center",
        va="top",
        fontsize=9.5,
        weight="bold",
    )
    ax.text(
        1.5,
        0.04,
        "Exploratory analysis; independent experimental validation is needed",
        ha="center",
        va="bottom",
        fontsize=7.2,
        color="#555555",
    )
    save(fig, out, "fig0_graphical_abstract")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("microgel_raman_validation_results"))
    parser.add_argument("--out", type=Path, default=Path("microgel_raman_figures"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    style()
    performance(args.out, args.results)
    nested_uncertainty(args.out, args.results)
    masking(args.out, args.results)
    size_errors(args.out, args.results)
    stable_bands(args.out, args.results)
    interpretation_framework(args.out, args.results)
    graphical_abstract(args.out)
    print(f"Figures written to {args.out.resolve()}")


if __name__ == "__main__":
    main()
