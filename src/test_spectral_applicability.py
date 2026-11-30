"""Focused tests for spectral-domain diagnostics."""

import unittest

import numpy as np

from explore_spectral_applicability import spectral_scores, warning_thresholds


class SpectralApplicabilityTests(unittest.TestCase):
    def test_training_fit_is_independent_of_other_test_samples(self):
        rng = np.random.default_rng(42)
        train = rng.normal(size=(27, 12))
        calibration = rng.normal(size=(9, 12))
        test = rng.normal(size=(2, 12))
        calibration_scores, first = spectral_scores(train, calibration, test[:1])
        more_calibration_scores, both = spectral_scores(train, calibration, test)
        np.testing.assert_allclose(calibration_scores, more_calibration_scores)
        np.testing.assert_allclose(first[0], both[0])

    def test_threshold_uses_eighth_calibration_order_statistic(self):
        scores = np.column_stack((np.arange(9), np.arange(9)[::-1]))
        np.testing.assert_array_equal(warning_thresholds(scores), [7, 7])
        with self.assertRaises(ValueError):
            warning_thresholds(scores[:8])


if __name__ == "__main__":
    unittest.main()
