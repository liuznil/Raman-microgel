"""Check whether the published two-cluster Raman structure hides size branches.

This is a descriptive, unsupervised diagnostic: PCA and k-means use spectra
only; DLS labels are examined only after cluster assignment. It is not a
predictive validation or a physical assignment.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

import analyze_microgel_raman as analysis

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "ramanbench"
OUTPUT = ROOT / "results"
FILES = {
    "raw_global": DATA / "microgel_size_raw_global/data/train-00000-of-00001.parquet",
    "rubberband_global": DATA / "microgel_size_rb_global/data/train-00000-of-00001.parquet",
    "snv_global": DATA / "microgel_size_snv_rb_global/data/train-00000-of-00001.parquet",
    "raw_fingerprint": DATA / "microgel_size_raw_fingerprint/data/train-00000-of-00001.parquet",
}


def main() -> None:
    summaries = []
    labels: dict[str, np.ndarray] = {}
    scores_by_view: dict[str, np.ndarray] = {}
    membership_rows: list[dict[str, float | int]] = []
    raw_cycle_diagnostics: list[dict[str, float | int | bool]] = []
    cycle_group_scores: np.ndarray | None = None
    unique_sizes: np.ndarray | None = None
    cycle_band_values: np.ndarray | None = None
    targets_ref: np.ndarray | None = None
    for name, path in FILES.items():
        wn, x, y = analysis.read_dataset(path)
        if targets_ref is None:
            targets_ref = y
        elif not np.array_equal(y, targets_ref):
            raise ValueError("Preprocessing views do not share identical row targets.")
        # Row-wise centering removes additive offset; unit norm removes total scale.
        centered = x - x.mean(axis=1, keepdims=True)
        centered /= np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), np.finfo(float).eps)
        pca = PCA(n_components=8, svd_solver="full")
        scores = pca.fit_transform(centered)
        # Standardize retained coordinates so one high-variance PC does not
        # entirely determine the unsupervised partition.
        z = StandardScaler().fit_transform(scores[:, :5])
        cluster = KMeans(n_clusters=2, n_init=50, random_state=42).fit_predict(z)
        labels[name] = cluster
        scores_by_view[name] = scores
        if name == "raw_global":
            raw_scale = np.linalg.norm(x - x.mean(axis=1, keepdims=True), axis=1)
            n_samples = 47
            repeated_target_order = all(
                len(y[k * n_samples:(k + 1) * n_samples]) == n_samples
                and np.array_equal(y[:n_samples], y[k * n_samples:(k + 1) * n_samples])
                for k in range(5)
            )
            raw_cycle_diagnostics = []
            cycle_score_rows = []
            for k in range(5):
                sl = slice(k * n_samples, (k + 1) * n_samples)
                block = pd.DataFrame({"size": y[sl], **{f"pc{j + 1}": scores[sl, j] for j in range(8)}})
                by_size = block.groupby("size", as_index=False).mean()
                if unique_sizes is None:
                    unique_sizes = by_size["size"].to_numpy(dtype=float)
                elif not np.array_equal(unique_sizes, by_size["size"].to_numpy(dtype=float)):
                    raise ValueError("Diameter levels differ between candidate replicate blocks.")
                cycle_score_rows.append(by_size[[f"pc{j + 1}" for j in range(8)]].to_numpy(dtype=float))
                raw_cycle_diagnostics.append({
                    "cycle_index_candidate": k,
                    "target_order_matches_first_block": bool(np.array_equal(y[:n_samples], y[sl])),
                    "cluster0_count": int(np.sum(cluster[sl] == 0)),
                    "cluster1_count": int(np.sum(cluster[sl] == 1)),
                    "n_unique_diameter_groups": int(len(by_size)),
                    "spearman_size_by_pc": {
                        f"pc{j + 1}": float(spearmanr(by_size["size"], by_size[f"pc{j + 1}"]).statistic)
                        for j in range(8)
                    },
                })
            cycle_group_scores = np.stack(cycle_score_rows)
            low_mask = (wn >= 100.0) & (wn <= 800.0)
            low_wn = wn[low_mask]
            band_rows = []
            for k in range(5):
                sl = slice(k * n_samples, (k + 1) * n_samples)
                block_y = y[sl]
                low = x[sl][:, low_mask]
                scale = analysis._trapezoid(np.abs(low), low_wn, axis=1)
                normalized_low = low / np.maximum(scale[:, None], np.finfo(float).eps)
                areas = []
                for left, right in ((740, 760), (568, 588), (437, 457)):
                    wm = (low_wn >= left) & (low_wn <= right)
                    areas.append(analysis._trapezoid(normalized_low[:, wm], low_wn[wm], axis=1))
                frame = pd.DataFrame({"size": block_y, "area_740_760": areas[0], "area_568_588": areas[1], "area_437_457": areas[2]})
                grouped = frame.groupby("size", as_index=False).mean().sort_values("size")
                ratio = np.log(np.maximum(grouped["area_568_588"].to_numpy(), np.finfo(float).tiny) / np.maximum(grouped["area_437_457"].to_numpy(), np.finfo(float).tiny))
                band_rows.append(np.column_stack([grouped["area_740_760"].to_numpy(), grouped["area_568_588"].to_numpy(), grouped["area_437_457"].to_numpy(), ratio]))
            cycle_band_values = np.stack(band_rows)
            membership_rows = [
                {"spectrum_row": int(i), "diameter_nm": float(y[i]), "cluster": int(cluster[i]),
                 "candidate_cycle_index": int(i // n_samples),
                 "pc1": float(scores[i, 0]), "pc2": float(scores[i, 1]),
                 "centered_raw_spectrum_norm": float(raw_scale[i])}
                for i in range(len(y))
            ]
        # Collapse replicate rows within exact size and cluster before testing
        # branch-wise monotonicity, so repeated spectra do not inflate n.
        frame = pd.DataFrame({"size": y, "cluster": cluster, "pc1": scores[:, 0], "pc2": scores[:, 1]})
        group = frame.groupby(["cluster", "size"], as_index=False).mean()
        parts = []
        for k, part in group.groupby("cluster"):
            parts.append({
                "cluster": int(k), "n_spectra": int((cluster == k).sum()),
                "n_sizes": int(part["size"].nunique()),
                "size_min_nm": float(part["size"].min()), "size_max_nm": float(part["size"].max()),
                "rho_size_pc1": float(spearmanr(part["size"], part["pc1"]).statistic),
                "rho_size_pc2": float(spearmanr(part["size"], part["pc2"]).statistic),
            })
        summaries.append({
            "view": name, "n_spectra": int(len(y)), "explained_variance_first_8": pca.explained_variance_ratio_.tolist(),
            "silhouette_k2": float(silhouette_score(z, cluster)),
            "cluster_size_associations": parts,
        })

    stability = []
    base = next(iter(labels))
    for name in list(labels)[1:]:
        stability.append({"view_a": base, "view_b": name, "adjusted_rand_index": float(adjusted_rand_score(labels[base], labels[name]))})
    # Max-statistic test for the strongest size association among 8 PCs across
    # all 5 candidate replicate blocks; one shared size permutation preserves
    # the dependence structure between measurement blocks.
    rank_x = np.stack([
        np.column_stack([rankdata(cycle_group_scores[c, :, j]) for j in range(8)])
        for c in range(5)
    ])
    rank_x -= rank_x.mean(axis=1, keepdims=True)
    rank_x /= np.sqrt(np.sum(rank_x**2, axis=1, keepdims=True))
    rank_y = rankdata(unique_sizes)
    rank_y -= rank_y.mean()
    rank_y /= np.sqrt(np.sum(rank_y**2))
    observed = np.einsum("g,cgp->cp", rank_y, rank_x)
    rng = np.random.default_rng(812)
    max_null = np.empty(5000)
    for i in range(len(max_null)):
        permuted = rank_y[rng.permutation(len(rank_y))]
        max_null[i] = np.max(np.abs(np.einsum("g,cgp->cp", permuted, rank_x)))
    latent_correlations = []
    for c in range(5):
        for j in range(8):
            value = float(observed[c, j])
            latent_correlations.append({
                "cycle_index_candidate": c, "pc": j + 1, "spearman_rho": value,
                "maxT_adjusted_p": float((1 + np.sum(max_null >= abs(value))) / (len(max_null) + 1)),
            })
    latent_correlations.sort(key=lambda item: abs(item["spearman_rho"]), reverse=True)
    band_rank = np.stack([
        np.column_stack([rankdata(cycle_band_values[c, :, j]) for j in range(4)])
        for c in range(5)
    ])
    band_rank -= band_rank.mean(axis=1, keepdims=True)
    band_rank /= np.sqrt(np.sum(band_rank**2, axis=1, keepdims=True))
    band_observed = np.einsum("g,cgp->cp", rank_y, band_rank)
    band_null = np.empty(5000)
    for i in range(len(band_null)):
        permuted = rank_y[rng.permutation(len(rank_y))]
        band_null[i] = np.max(np.abs(np.einsum("g,cgp->cp", permuted, band_rank)))
    band_names = ["area_740_760", "area_568_588", "area_437_457", "log_area_ratio_568_588_to_437_457"]
    band_scan = []
    for c in range(5):
        for j, feature in enumerate(band_names):
            value = float(band_observed[c, j])
            band_scan.append({
                "cycle_index_candidate": c, "feature": feature, "spearman_rho": value,
                "maxT_adjusted_p": float((1 + np.sum(band_null >= abs(value))) / (len(band_null) + 1)),
            })
    band_scan.sort(key=lambda item: abs(item["spearman_rho"]), reverse=True)
    payload = {
        "question": "Does an unsupervised two-cluster partition of normalized spectral shape reveal distinct size branches?",
        "method": "Per-spectrum mean-center and unit-L2 normalize; PCA; k-means on standardized first five PCs (k=2); summarize size-vs-PC Spearman within each cluster after collapsing exact-size replicates.",
        "views": summaries,
        "partition_stability_vs_raw_global": stability,
        "latent_score_scan": {
            "tested": "Spearman association of diameter with each of first 8 unsupervised PCs in each of 5 repeated-target-order blocks",
            "permutations": len(max_null), "maxT_adjusted_for": 40,
            "top_associations": latent_correlations[:10],
        },
        "replicate_block_band_consistency": {
            "features": band_names, "permutations": len(band_null), "maxT_adjusted_for": 20,
            "results": band_scan,
        },
        "row_order_diagnostic": {
            "candidate_block_size": 47,
            "five_blocks_have_identical_target_order": bool(repeated_target_order),
            "blockwise_cluster_and_size_associations": raw_cycle_diagnostics,
            "note": "The dataset provides no replicate or acquisition-order metadata; block index is an inference from repeated target order, not a verified measurement identifier.",
        },
        "caveat": "Cluster structure and within-cluster associations are descriptive and data-reuse exploratory; cluster discovery is not independently validated and no molecular mechanism is assigned.",
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "spectral_size_branches.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    pd.DataFrame(membership_rows).to_csv(OUTPUT / "spectral_size_branch_membership.csv", index=False)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
