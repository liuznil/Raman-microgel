# Raman-microgel

Reproducible code and generated results for **“Raman Spectral Shape and
Measurement-Block Effects in Microgel Size Analysis.”**

## Scope

The workflow reanalyzes the public Raman--dynamic light scattering benchmark
of 235 spectra, 47 reported microgel samples, and 45 recorded DLS diameter
levels spanning 208--483 nm. It compares low-wavenumber (100--800 cm-1),
fingerprint (800--1850 cm-1), global, fused, preprocessing, and compact
spectral-envelope representations. Validation is grouped by exact DLS diameter
to prevent repeated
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

The current analysis treats the open benchmark as a measurement-science case
study. It reports moderate interpolation association, weaker contiguous-range
transfer, comparable prediction from a very-smooth continuum, and exploratory
spectral-shape/block associations that require independent controlled
validation. Submission manuscripts, cover letters, checklists, review archives,
and PDFs are maintained locally and are intentionally excluded from GitHub.

## Key findings

- Nested exact-diameter-grouped validation produced a group-balanced RMSE of
  **47.97 nm**.
- Contiguous-range holdout increased RMSE to **68.04 nm** overall and
  **93.48 nm** at the range edges.
- A very-smooth asymmetric least-squares continuum alone retained comparable
  prediction performance (**47.39 nm RMSE**), indicating that broad spectral
  shape is sufficient for the observed association in this benchmark.
- Five consecutive 47-row blocks share identical diameter order. Because sample
  and acquisition identifiers are absent, these are treated as inferred
  candidate blocks rather than verified replicate cycles.
- The normalized 740--760 cm-1 area and the
  568--588/437--457 cm-1 log-area ratio track diameter in four candidate blocks.
  A broad spectral-shape cluster is concentrated in the first block.
- The 437--457 cm-1 window overlaps a broad silica-glass Raman feature. This
  motivates a falsifiable sample/container optical-mixing hypothesis, not a
  glass-specific attribution or a validated particle-sizing assay.

These findings describe grouped predictive association and hypothesis-generating
measurement effects. Independent preparation batches, sample identifiers,
blank-vial and solvent measurements, alternative containers, and retained
acquisition metadata are required before analytical transfer can be claimed.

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
- `src/explore_size_associations.py`: multiple-testing-controlled scan of
  area-normalized low-wavenumber bands and local peak-area ratios against exact
  DLS size groups, with group-bootstrap uncertainty for prespecified contrasts.
- `src/explore_spectral_size_branches.py`: exploratory unsupervised check of the
  published two-cluster spectral structure and within-cluster size associations
  across raw, rubber-band, SNV, and fingerprint representations.
- `src/explore_repeat_feature_consistency.py`: checks whether existing local
  spectral descriptors retain size association across repeated target-order
  blocks, with max-statistic adjustment across descriptors and blocks.
- `src/plot_microgel_raman_figures.py`: publication figure generation.
- `src/plot_measurement_block_diagnostics.py`: repeated-block diagnostics and
  a separate local Table of Contents graphic.
- `src/test_*.py`: focused tests; `build.bat` compiles local manuscript files.
- `CITATION.cff`: citation metadata for the software repository and Zenodo
  archive.
- `requirements.txt`: Python dependencies used by the scripts.
- `cv_fold_manifest.json`: committed outer grouped-CV fold mapping.
- `results/`: generated CSV and JSON analysis results.
- `figures/`: generated figure inputs; TIFF, PNG, and PDF renderings are local
  and excluded from version control.

## Analytical Chemistry submission checks

The manuscript follows the journal's current structure: informative title,
unheaded opening introduction, unnumbered section hierarchy, a single-paragraph
abstract, embedded figures/tables, complete references, and separate
Supporting Information. Submission-only files are not versioned. See the
[ACS author guidelines](https://researcher-resources.acs.org/publish/author_guidelines?coden=ancham)
and [journal scope](https://pubs.acs.org/page/ancham/about.html) before
submission.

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
python src\explore_size_associations.py
python src\explore_spectral_size_branches.py
python src\explore_repeat_feature_consistency.py
python src\plot_microgel_raman_figures.py --results results --out figures
python src\plot_measurement_block_diagnostics.py
```

Run focused tests with `python -m unittest discover -s src -p "test_*.py"`.
When the ignored local submission files and a LaTeX installation are available,
build the manuscript, supplementary information, and cover letter with
`.\build.bat`. The script does not create any tracked manuscript source and all
generated PDFs remain local.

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
directories. Do not commit raw data, credentials, virtual environments, local
submission materials, or LaTeX build artifacts.

## Related work

The project software archive is:

Liu, Z. (2026). *Raman Spectral Shape and Measurement-Block Effects in Microgel
Size Analysis* (Version v9.0.1) [Computer software]. Zenodo.
https://doi.org/10.5281/zenodo.24990959

The manuscript discussion also contextualizes transfer limits against:

Liu, Z., Chen, Y., Dong, C., and Zhang, M. (2026). Prediction of global Raman
spectral features in minerals from structure and composition. *Physical
Chemistry Chemical Physics*. https://doi.org/10.1039/D6CP03858A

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
