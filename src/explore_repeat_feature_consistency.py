"""Test whether hand-crafted spectral descriptors repeat across target blocks.

The parquet contains five identical 47-target order blocks. Block labels are
only inferred from row order; this script does not treat them as verified
replicate or acquisition identifiers.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import analyze_microgel_raman as analysis

ROOT = Path(__file__).resolve().parent.parent
FEATURES = ROOT / "results" / "low_wavenumber_features.csv"
DATA = ROOT / "ramanbench" / "microgel_size_raw_global" / "data" / "train-00000-of-00001.parquet"
OUTPUT = ROOT / "results"
BLOCK_SIZE = 47
N_BLOCKS = 5
N_PERMUTATIONS = 5000
SEED = 991


def main() -> None:
    _, _, target_order = analysis.read_dataset(DATA)
    frame = pd.read_csv(FEATURES)
    if len(frame) != BLOCK_SIZE * N_BLOCKS or not np.array_equal(frame["diameter_nm"].to_numpy(), target_order):
        raise ValueError("Feature table rows do not match the expected spectral dataset row order.")
    block_targets = [target_order[k * BLOCK_SIZE:(k + 1) * BLOCK_SIZE] for k in range(N_BLOCKS)]
    if any(not np.array_equal(block_targets[0], block) for block in block_targets[1:]):
        raise ValueError("Expected five identical target-order blocks of 47 rows.")

    feature_names = [column for column in frame.columns if column != "diameter_nm"]
    grouped = []
    sizes = None
    for k in range(N_BLOCKS):
        block = frame.iloc[k * BLOCK_SIZE:(k + 1) * BLOCK_SIZE]
        by_size = block.groupby("diameter_nm", as_index=False).mean(numeric_only=True).sort_values("diameter_nm")
        if sizes is None:
            sizes = by_size["diameter_nm"].to_numpy(dtype=float)
        elif not np.array_equal(sizes, by_size["diameter_nm"].to_numpy(dtype=float)):
            raise ValueError("Diameter groups differ between target-order blocks.")
        grouped.append(by_size[feature_names].to_numpy(dtype=float))
    values = np.stack(grouped)
    keep = np.isfinite(values).all(axis=(0, 1))
    excluded = [name for name, valid in zip(feature_names, keep) if not valid]
    feature_names = np.asarray(feature_names)[keep].tolist()
    values = values[:, :, keep]

    rank_x = np.stack([
        np.column_stack([rankdata(values[block, :, feature]) for feature in range(len(feature_names))])
        for block in range(N_BLOCKS)
    ])
    rank_x -= rank_x.mean(axis=1, keepdims=True)
    rank_x /= np.sqrt(np.sum(rank_x**2, axis=1, keepdims=True))
    rank_y = rankdata(sizes)
    rank_y = (rank_y - rank_y.mean()) / np.linalg.norm(rank_y - rank_y.mean())
    observed = np.einsum("g,bgf->bf", rank_y, rank_x)

    rng = np.random.default_rng(SEED)
    null_max = np.empty(N_PERMUTATIONS)
    for i in range(N_PERMUTATIONS):
        permuted_y = rank_y[rng.permutation(len(rank_y))]
        null_max[i] = np.max(np.abs(np.einsum("g,bgf->bf", permuted_y, rank_x)))

    rows = []
    for block in range(N_BLOCKS):
        for feature, name in enumerate(feature_names):
            rho = float(observed[block, feature])
            rows.append({
                "candidate_block": block,
                "feature": name,
                "spearman_rho": rho,
                "maxT_adjusted_p": float((1 + np.sum(null_max >= abs(rho))) / (N_PERMUTATIONS + 1)),
            })
    results = pd.DataFrame(rows).sort_values("spearman_rho", key=lambda s: s.abs(), ascending=False)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT / "replicate_feature_association_scan.csv", index=False)
    summary = {
        "n_spectra": int(len(frame)), "n_unique_diameter_groups": int(len(sizes)),
        "candidate_blocks": N_BLOCKS, "block_size": BLOCK_SIZE,
        "block_definition": "Five repeated target-order blocks inferred from row order; no explicit replicate metadata available.",
        "features_tested_per_block": len(feature_names), "maxT_adjusted_tests": N_BLOCKS * len(feature_names),
        "permutations": N_PERMUTATIONS, "seed": SEED, "excluded_nonfinite_features": excluded,
        "top_associations": results.head(20).to_dict(orient="records"),
        "caveat": "This exploratory scan reuses the benchmark and derived features; maxT controls this scan only, not earlier project-wide feature exploration. Block-wise p values are not independent replication.",
    }
    (OUTPUT / "replicate_feature_association_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
