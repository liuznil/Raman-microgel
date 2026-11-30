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
An exploratory PCA score-distance and Q-residual diagnostic uses separate
training and calibration groups to assess spectral-space warnings on the same
held-out range blocks. It does not establish a validated acceptance rule.

The repository is intended for representation comparison and interpretable
hypothesis generation. It does not claim that low-wavenumber importance proves a
specific phonon, scattering, or collective-mode mechanism.

The manuscript, “Raman Spectroscopy for Microgel Size Regression: A
Grouped-Validation Audit of Spectral Representations and Applicability Limits,”
is being prepared for *Analytica Chimica Acta* as a benchmark-validation study.
Its claims are limited to grouped predictive association and explicitly separate
model-selection results from physical interpretation.

## Contents

- `src/analyze_microgel_raman.py`: data loading, feature construction, grouped PLS,
  random-CV comparison, nested validation, bootstrap intervals, Ridge/dummy
  baselines, adaptive contiguous cutoff/component selection, permutation testing,
  nonlinear grouped-CV controls, envelope-summary and global-vector masking,
  peak-confound diagnostics, ablation, repeated grouped validation,
  RPD/RER metrics, and importance stability with group-level target-permutation
  nulls.
- `src/compare_grouped_regressors.py`: nested model/view selection across compact
  low-wavenumber, fingerprint, fused, and contiguous RB summaries. Exact DLS
  diameter groups are held out together, and out-of-fold predictions are scored
  with equal weight per diameter group.
- `src/explore_spectral_feature_families.py`: post-hoc nested exploration of broad
  100--3425 cm-1 summaries, the 1850--3425 cm-1 region, intensity-normalized
  shape, first derivatives, and regional moments/area ratios.
- `src/explore_baseline_peak_decomposition.py`: nested test of asymmetric least
  squares (AsLS) baseline, signed/positive peak residual, and baseline-retaining
  dual-channel features.
- `src/explore_multiscale_baseline.py`: nested test of a four-channel AsLS
  smoothness-scale decomposition, with all non-empty channel combinations.
- `src/explore_size_range_applicability.py`: nested validation that holds out
  contiguous DLS diameter ranges to assess interpolation and extrapolation limits.
- `src/explore_range_aware_intervals.py`: group-level split-conformal intervals tested
  under contiguous size-range holdout.
- `src/explore_spectral_applicability.py`: training-fold PCA and calibration-group
  spectral warnings evaluated against the existing range-stress predictions.
- `src/explore_low_wavenumber_features.py`: post-hoc signed low-region area, moments,
  low/fingerprint ratio, AsLS continuum derivatives and local-window peak
  descriptors with nested grouped and contiguous-range evaluation.
- `src/plot_microgel_raman_figures.py`: publication figure generation.
- `src/test_*.py`: focused tests; `src/build.bat` compiles local manuscript files.
- The main manuscript source is `microgel_ACA.tex`. Manuscript and submission
  materials, including LaTeX sources, cover letter, editable highlights, novelty
  statement, and compiled PDFs, are maintained locally and excluded from version
  control.
- `requirements.txt`: Python dependencies used by the scripts.
- `cv_fold_manifest.json`: committed outer grouped-CV fold mapping.
- `results/`: generated CSV and JSON analysis results.
- `figures/`: generated TIFF publication figures and their CSV
  inputs; PDF renderings are local and excluded from version control.

## ACA submission checks

The manuscript uses the journal's Background, Results, and Significance abstract
structure and stays below the 250-word maximum. It has 6 English keywords and
5 highlights (each no longer than 85 characters); ACA encourages 3--5 highlights.
The editable highlights and supplementary files are maintained locally. The
[ACA Guide for Authors](https://www.sciencedirect.com/journal/analytica-chimica-acta/publish/guide-for-authors)
specifies 1--7 English keywords and a 250-word abstract maximum, and encourages
3--5 highlights of up to 85 characters each.

## Data and execution

The original parquet data are not included in this repository. Place the
benchmark data under a local `ramanbench/` directory following the expected
dataset layout, then run from the repository root:

```powershell
pip install -r requirements.txt
python src\analyze_microgel_raman.py --out results --n-permutations 1000
python src\compare_grouped_regressors.py
python src\explore_spectral_feature_families.py
python src\explore_baseline_peak_decomposition.py
python src\explore_multiscale_baseline.py
python src\explore_size_range_applicability.py
python src\explore_range_aware_intervals.py
python src\explore_spectral_applicability.py
python src\explore_low_wavenumber_features.py
python src\plot_microgel_raman_figures.py --results results --out figures
```

Run focused tests with `python -m unittest discover -s src -p "test_*.py"`.
When the local submission files and a LaTeX installation are available, build
the manuscript, supplementary information, and cover letter with `src\build.bat`.

The spectral diagnostic depends on the interval prediction and selection CSVs.
It reconstructs their proper-training/calibration split and verifies the fitted
predictions and conformal radii before producing its own results. Its PCA uses
five components on group-mean RB 100--1850 cm-1 envelope summaries and the
eighth ordered score among nine calibration groups for each warning threshold.
These exploratory two-score warnings have no guaranteed joint false-alarm rate,
and 50 nm is a descriptive error cutoff, not an acceptance criterion.

The low-wavenumber analysis also requires the existing grouped-regressor and
contiguous-range prediction CSVs for paired comparisons. It uses raw spectra
and divides selected amplitudes by the sum of the signed low and fingerprint
areas; this controls a common multiplicative factor only. Centroid and spread
use signed intensities, not non-negative energy weights. Local windows centered
at 375, 418, 447, 578 and 750 cm-1 were reused from the acquisition-confound
screen and are not validated molecular assignments. FWHM is undefined when a
local maximum or both half-height crossings cannot be established; missing
features are imputed only inside model-training folds.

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
