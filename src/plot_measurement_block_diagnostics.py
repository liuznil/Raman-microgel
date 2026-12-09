"""Plot the repeated-block spectral-shape findings and ACS TOC graphic."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import analyze_microgel_raman as analysis

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "ramanbench" / "microgel_size_raw_global" / "data" / "train-00000-of-00001.parquet"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
BLOCK_SIZE = 47
N_BLOCKS = 5


def block_descriptors() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    wn, spectra, y = analysis.read_dataset(DATA)
    low_mask = (wn >= 100.0) & (wn <= 800.0)
    low_wn = wn[low_mask]
    size_levels = np.sort(np.unique(y))
    area_740 = np.empty((N_BLOCKS, len(size_levels)))
    ratio_568_437 = np.empty_like(area_740)
    for block in range(N_BLOCKS):
        sl = slice(block * BLOCK_SIZE, (block + 1) * BLOCK_SIZE)
        low = spectra[sl][:, low_mask]
        scale = analysis._trapezoid(np.abs(low), low_wn, axis=1)
        normalized = low / np.maximum(scale[:, None], np.finfo(float).eps)
        rows = []
        for left, right in ((740, 760), (568, 588), (437, 457)):
            mask = (low_wn >= left) & (low_wn <= right)
            rows.append(analysis._trapezoid(normalized[:, mask], low_wn[mask], axis=1))
        table = pd.DataFrame({"size": y[sl], "a740": rows[0], "a568": rows[1], "a437": rows[2]})
        grouped = table.groupby("size").mean(numeric_only=True).reindex(size_levels)
        area_740[block] = grouped["a740"].to_numpy()
        ratio_568_437[block] = np.log(
            np.maximum(grouped["a568"].to_numpy(), np.finfo(float).tiny)
            / np.maximum(grouped["a437"].to_numpy(), np.finfo(float).tiny)
        )
    return size_levels, area_740, ratio_568_437, y


def create_main_figure() -> None:
    size, area, _ratio, _y = block_descriptors()
    membership = pd.read_csv(RESULTS / "spectral_size_branch_membership.csv")
    branch_summary = json.loads((RESULTS / "spectral_size_branches.json").read_text(encoding="utf-8"))
    band_results = branch_summary["replicate_block_band_consistency"]["results"]
    clusters = []
    for block in range(N_BLOCKS):
        labels = membership.iloc[block * BLOCK_SIZE:(block + 1) * BLOCK_SIZE]["cluster"].to_numpy()
        clusters.append([np.sum(labels == 0), np.sum(labels == 1)])
    cluster = np.asarray(clusters)

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), constrained_layout=True)
    ax = axes[0, 0]
    # The group-mean profile is a clear summary of the size-ordered shape path.
    profile = pd.read_csv(RESULTS / "size_association_normalized_profiles.csv")
    cols = [c for c in profile.columns if c.endswith("_cm-1")]
    wavenumbers = np.asarray([float(c.replace("_cm-1", "")) for c in cols])
    values = profile[cols].to_numpy(dtype=float)
    image = ax.imshow(
        values, aspect="auto", origin="lower",
        extent=[wavenumbers[0], wavenumbers[-1], profile.diameter_nm.min(), profile.diameter_nm.max()],
        cmap="magma",
    )
    ax.axvspan(740, 780, color="#54d6c5", alpha=0.24, label="size-associated bins")
    ax.set(xlim=(100, 800), xlabel="Raman shift (cm$^{-1}$)", ylabel="DLS diameter (nm)", title="A  Normalized low-wavenumber shape")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.colorbar(image, ax=ax, label="Normalized intensity")

    ax = axes[0, 1]
    colors = plt.cm.viridis(np.linspace(0.08, 0.88, N_BLOCKS))
    for block, color in enumerate(colors):
        ax.scatter(size, area[block], s=17, color=color, alpha=0.8, label=f"Block {block}")
    ax.set(xlabel="DLS diameter (nm)", ylabel="Normalized 740–760 cm$^{-1}$ area", title="B  Repeated-block association")
    ax.legend(frameon=False, ncol=2, fontsize=8)

    ax = axes[1, 0]
    features = []
    for label, key in (
        ("740–760 area", "area_740_760"),
        ("568/437 log-area ratio", "log_area_ratio_568_588_to_437_457"),
    ):
        by_block = {
            int(row["cycle_index_candidate"]): float(row["spearman_rho"])
            for row in band_results
            if row["feature"] == key
        }
        features.append((label, [by_block[block] for block in range(N_BLOCKS)]))
    offsets = [-0.12, 0.12]
    for (label, rho), offset, color in zip(features, offsets, ["#2468a2", "#c2593a"]):
        ax.plot(np.arange(N_BLOCKS) + offset, rho, "o-", color=color, lw=1.8, ms=5, label=label)
    ax.axhline(0, color="0.65", lw=0.8)
    ax.set(xticks=np.arange(N_BLOCKS), xlabel="Candidate target-order block", ylabel="Spearman $\\rho$", ylim=(0, 0.85), title="C  Association weakens in block 4")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1, 1]
    x = np.arange(N_BLOCKS)
    ax.bar(x, cluster[:, 0], color="#c2593a", label="Cluster 0")
    ax.bar(x, cluster[:, 1], bottom=cluster[:, 0], color="#8aa9b7", label="Cluster 1")
    ax.set(xticks=x, xlabel="Candidate target-order block", ylabel="Spectra", title="D  Shape clusters align with row block")
    ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Microgel size association is carried by spectral shape and varies across table blocks", fontsize=13)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "fig11_measurement_block_diagnostics.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "fig11_measurement_block_diagnostics.png", dpi=180, bbox_inches="tight")
    fig.savefig(
        FIGURES / "fig11_measurement_block_diagnostics.tiff",
        dpi=600,
        bbox_inches="tight",
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(fig)


def create_toc_graphic() -> None:
    profile = pd.read_csv(RESULTS / "size_association_normalized_profiles.csv")
    cols = [c for c in profile.columns if c.endswith("_cm-1")]
    wn = np.asarray([float(c.replace("_cm-1", "")) for c in cols])
    fig = plt.figure(figsize=(8.25 / 2.54, 4.45 / 2.54), facecolor="white")
    a0 = fig.add_axes([0.025, 0.16, 0.24, 0.68])
    a1 = fig.add_axes([0.31, 0.22, 0.36, 0.57])
    a2 = fig.add_axes([0.74, 0.24, 0.24, 0.54])
    a0.set_axis_off()

    # Vial and scattered-beam icon. Dashed rays indicate a hypothesis, not a
    # demonstrated physical mechanism.
    a0.set_xlim(0, 1); a0.set_ylim(0, 1)
    a0.add_patch(plt.Rectangle((0.29, 0.18), 0.44, 0.61, fill=False, lw=2.0, ec="#356d86"))
    a0.add_patch(plt.Rectangle((0.40, 0.81), 0.22, 0.10, fill=False, lw=2.0, ec="#356d86"))
    a0.add_patch(plt.Rectangle((0.31, 0.20), 0.40, 0.34, color="#d7eef1", ec="none"))
    rng = np.random.default_rng(4)
    for _ in range(10):
        a0.add_patch(plt.Circle((rng.uniform(0.37, 0.65), rng.uniform(0.25, 0.48)), 0.018, color="#277d8e", alpha=0.75))
    a0.plot([0.04, 0.29], [0.45, 0.45], color="#ce6d31", lw=2.5)
    a0.plot([0.72, 0.96], [0.45, 0.70], color="#ce6d31", lw=1.4, ls="--")
    a0.plot([0.72, 0.96], [0.45, 0.22], color="#ce6d31", lw=1.4, ls="--")
    a0.text(0.5, 0.02, "Glass vial; optical path?", ha="center", fontsize=5.2, color="#263746")

    a1.spines[["top", "right", "left"]].set_visible(False)
    a1.set_yticks([])
    colors = ["#3677a5", "#d26742"]
    for idx, diameter in enumerate([208.0, 343.0, 483.0]):
        row = profile.loc[profile.diameter_nm == diameter, cols].iloc[0].to_numpy(dtype=float)
        a1.plot(wn, row, color=plt.cm.viridis(idx / 2), lw=1.4, label=f"{diameter:.0f} nm")
    a1.axvspan(740, 780, color="#62c6ac", alpha=0.22)
    a1.axvspan(437, 457, color="#d26742", alpha=0.14)
    a1.set(xlim=(350, 820), xlabel="Shift (cm$^{-1}$)")
    a1.tick_params(axis="x", labelsize=5, length=2, pad=1)
    a1.set_xlabel("Shift (cm$^{-1}$)", fontsize=5, labelpad=1)
    a1.set_title("Size-associated spectral shape", fontsize=6.2, pad=2)
    a1.legend(frameon=False, fontsize=4.7, loc="upper left", handlelength=1.1, borderpad=0.1, labelspacing=0.1)

    a2.spines[["top", "right", "left"]].set_visible(False)
    a2.set_yticks([])
    labels = ["Grouped", "Range block", "Edge"]
    vals = [47.97, 68.04, 93.48]
    cols2 = ["#4d8d78", "#d2a23e", "#bf604c"]
    y = np.arange(3)
    a2.barh(y, vals, color=cols2, height=0.56)
    a2.set_yticks(y, labels, fontsize=4.8)
    a2.invert_yaxis()
    a2.set_xlim(0, 105)
    for yi, val in zip(y, vals):
        a2.text(val + 1.5, yi, f"{val:.0f}", va="center", fontsize=4.8)
    a2.set_xlim(0, 110)
    a2.tick_params(axis="x", labelsize=4.5, length=2, pad=1)
    a2.set_xlabel("RMSE (nm)", fontsize=5, labelpad=1)
    a2.set_title("Range-transfer error", fontsize=6.2, pad=2)
    fig.text(0.5, 0.95, "RAMAN MICROGEL SIZING", ha="center", va="top", fontsize=7.2, fontweight="bold", color="#263746")
    fig.text(0.5, 0.055, "Relative spectral shape tracks size; block and container effects need validation", ha="center", fontsize=4.9, color="#4a555d")
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "TOC_AnalyticalChemistry.png", dpi=600, pad_inches=0)
    plt.close(fig)


def main() -> None:
    create_main_figure()
    create_toc_graphic()
    print("Wrote Figure 11 PDF/PNG/TIFF and TOC_AnalyticalChemistry.png")


if __name__ == "__main__":
    main()
