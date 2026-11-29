# Raman-microgel

Reproducible analysis code and manuscript source for the study of Raman spectral
representations and microgel particle-size association.

## Scope

The workflow compares low-wavenumber (100--800 cm-1), fingerprint
(800--1850 cm-1), global, fused, preprocessing, and compact spectral-envelope
representations. Validation is grouped by exact DLS diameter to prevent repeated
spectra from the same diameter from being split across training and test folds.

The repository is intended for representation comparison and interpretable
hypothesis generation. It does not claim that low-wavenumber importance proves a
specific phonon, scattering, or collective-mode mechanism.

## Contents

- `analyze_microgel_raman.py`: data loading, feature construction, grouped PLS,
  random-CV comparison, nested validation, bootstrap intervals, Ridge/dummy
  baselines, adaptive contiguous cutoff/component selection, permutation testing,
  nonlinear grouped-CV controls, envelope-summary and global-vector masking,
  peak-confound diagnostics, ablation, repeated grouped validation,
  RPD/RER metrics, and importance stability with group-level target-permutation
  nulls.
- `plot_microgel_raman_figures.py`: publication figure generation.
- `microgel_raman_saa.tex`: LaTeX manuscript source.
- `supplementary_information.tex`: complete grouped-CV and random-versus-grouped
  result tables, including adaptive-versus-fixed paired comparisons, feature-budget
  ablations, repeated grouped validation, and adaptive dummy/permutation checks.
- `requirements.txt`: Python dependencies used by the scripts.
- `cv_fold_manifest.json`: committed outer grouped-CV fold mapping.
- `microgel_raman_validation_results/`: generated CSV and JSON analysis results.
- `microgel_raman_figures/`: generated PDF and TIFF publication figures.

## Data and execution

The original parquet data are not included in this repository. Place the
benchmark data under a local `ramanbench/` directory following the expected
dataset layout, then run:

```powershell
pip install -r requirements.txt
python analyze_microgel_raman.py --out microgel_raman_validation_results --n-permutations 1000
python plot_microgel_raman_figures.py --results microgel_raman_validation_results --out microgel_raman_figures
```

The analysis uses `cv_fold_manifest.json` by default so the outer grouped-CV
folds remain unchanged across environments. The exploratory adaptive analysis
uses the contiguous `100--cutoff cm-1` representation with the prespecified
coarse cutoff grid `800, 1000, 1200, 1400, 1600, 1800, 1850 cm-1`. Cutoff and
PLS component count are selected inside nested grouped CV; among models within
one standard error of the best inner RMSE, the smallest cutoff is selected.
A different fold manifest can be selected with `--fold-manifest`.

The scripts write validation tables and figures to the selected output
directories. Do not commit raw data, credentials, virtual environments, or
LaTeX build artifacts or manuscript source files.

## Data provenance

The benchmark is derived from:

Koronaki, E. D., Kaven, L. F., Faust, J. M. M. L., et al. “Nonlinear manifold
learning determines microgel size from Raman spectroscopy.” AIChE Journal,
70 (2024), e18494. https://doi.org/10.1002/aic.18494

Kaven, L. F., and Mitsos, A. “Dataset to: Nonlinear Manifold Learning
Determines Microgel Size from Raman Spectroscopy.” RWTH Aachen University,
2024. https://doi.org/10.18154/RWTH-2023-05604

## License

No license is asserted in this repository unless one is added by the authors.
