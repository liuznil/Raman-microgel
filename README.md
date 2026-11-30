# Raman-microgel

Reproducible analysis code and manuscript source for the study of Raman spectral
representations and microgel particle-size association.

## Scope

The workflow compares low-wavenumber (100--800 cm-1), fingerprint
(800--1850 cm-1), global, fused, preprocessing, and compact spectral-envelope
representations. Validation is grouped by exact DLS diameter to prevent repeated
spectra from the same diameter from being split across training and test folds.
Separate contiguous-range stress tests show that this interpolation-oriented
validation does not establish reliable extrapolation. Exploratory split-conformal
intervals under range shift under-cover unsupported groups; crossing the proper
training-range boundary is therefore reported only as a candidate warning.

The repository is intended for representation comparison and interpretable
hypothesis generation. It does not claim that low-wavenumber importance proves a
specific phonon, scattering, or collective-mode mechanism.

The manuscript, “Raman Spectroscopy for Microgel Size Regression: A
Grouped-Validation Audit of Spectral Representations and Applicability Limits,”
is prepared for submission to *Talanta* as a benchmark-validation study. Its
claims are limited to grouped predictive association and explicitly separate
model-selection results from physical interpretation.

## Contents

- `analyze_microgel_raman.py`: data loading, feature construction, grouped PLS,
  random-CV comparison, nested validation, bootstrap intervals, Ridge/dummy
  baselines, adaptive contiguous cutoff/component selection, permutation testing,
  nonlinear grouped-CV controls, envelope-summary and global-vector masking,
  peak-confound diagnostics, ablation, repeated grouped validation,
  RPD/RER metrics, and importance stability with group-level target-permutation
  nulls.
- `compare_grouped_regressors.py`: nested model/view selection across compact
  low-wavenumber, fingerprint, fused, and contiguous RB summaries. Exact DLS
  diameter groups are held out together, and out-of-fold predictions are scored
  with equal weight per diameter group.
- `explore_spectral_feature_families.py`: post-hoc nested exploration of broad
  100--3425 cm-1 summaries, the 1850--3425 cm-1 region, intensity-normalized
  shape, first derivatives, and regional moments/area ratios.
- `explore_baseline_peak_decomposition.py`: nested test of asymmetric least
  squares (AsLS) baseline, signed/positive peak residual, and baseline-retaining
  dual-channel features.
- `explore_multiscale_baseline.py`: nested test of a four-channel AsLS
  smoothness-scale decomposition, with all non-empty channel combinations.
- `explore_size_range_applicability.py`: nested validation that holds out
  contiguous DLS diameter ranges to assess interpolation and extrapolation limits.
- `explore_range_aware_intervals.py`: group-level split-conformal intervals tested
  under contiguous size-range holdout.
- `plot_microgel_raman_figures.py`: publication figure generation.
- `microgel_Talanta.tex`: LaTeX manuscript source.
- `supplementary_information.tex`: complete grouped-CV and random-versus-grouped
  result tables, including adaptive-versus-fixed paired comparisons, feature-budget
  ablations, repeated grouped validation, nested model and feature-family searches,
  baseline/peak plus multiscale decomposition, contiguous-range stress tests, and
  split-conformal interval-warning results.
- `cover_letter.tex`: journal-specific submission letter.
- `novelty_statement.txt`: Talanta submission novelty statement.
- `highlights.docx`: editable highlights file matching the manuscript.
- `microgel_raman_figures/fig0_graphical_abstract.pdf` and
  `microgel_raman_figures/fig0_graphical_abstract.tiff`: graphical abstract
  files for separate submission.
- `microgel_Talanta.pdf` and `supplementary_information.pdf`: compiled manuscript
  and supplementary information.
- `requirements.txt`: Python dependencies used by the scripts.
- `cv_fold_manifest.json`: committed outer grouped-CV fold mapping.
- `results/`: generated CSV and JSON analysis results.
- `microgel_raman_figures/`: generated PDF and TIFF publication figures.

## Talanta submission checks

The current manuscript follows the journal guide: it has an abstract below 250 words,
6 English keywords, 5 highlights (each no longer than 85 characters), one
corresponding author, 6 main-text figures, and 4 main-text tables. The article
uses numbered references in order of appearance and has no line numbering. The
editable highlights file, standalone novelty statement (2 sentences, 70 words),
and graphical abstract (PDF and TIFF, 2969 x 1204 px) are prepared as separate
submission assets.

## Data and execution

The original parquet data are not included in this repository. Place the
benchmark data under a local `ramanbench/` directory following the expected
dataset layout, then run:

```powershell
pip install -r requirements.txt
python analyze_microgel_raman.py --out results --n-permutations 1000
python compare_grouped_regressors.py
python explore_spectral_feature_families.py
python explore_baseline_peak_decomposition.py
python explore_multiscale_baseline.py
python explore_size_range_applicability.py
python explore_range_aware_intervals.py
python plot_microgel_raman_figures.py --results results --out microgel_raman_figures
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
