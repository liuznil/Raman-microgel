import unittest
from pathlib import Path

import analyze_microgel_raman as analysis
import compare_grouped_regressors
import explore_baseline_peak_decomposition
import explore_low_wavenumber_features
import explore_multiscale_baseline
import explore_range_aware_intervals
import explore_size_range_applicability
import explore_spectral_applicability
import explore_spectral_feature_families


class ProjectPathTests(unittest.TestCase):
    def test_analysis_paths_resolve_to_repository_root(self):
        root = Path(__file__).resolve().parent.parent
        self.assertEqual(analysis.DEFAULT_ROOT, root / "ramanbench")
        self.assertEqual(analysis.FOLD_MANIFEST_PATH, root / "cv_fold_manifest.json")
        self.assertTrue(analysis.load_fold_manifest(analysis.FOLD_MANIFEST_PATH))

        modules = (
            compare_grouped_regressors,
            explore_baseline_peak_decomposition,
            explore_low_wavenumber_features,
            explore_multiscale_baseline,
            explore_range_aware_intervals,
            explore_size_range_applicability,
            explore_spectral_applicability,
            explore_spectral_feature_families,
        )
        for module in modules:
            with self.subTest(module=module.__name__):
                self.assertEqual(module.ROOT, root)
                self.assertEqual(module.OUTPUT, root / "results")


if __name__ == "__main__":
    unittest.main()
