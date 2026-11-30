"""Tests for low-wavenumber descriptors and invalid peak widths."""

import unittest

import numpy as np

from explore_low_wavenumber_features import extract_features, peak_features, signed_moments


class LowWavenumberFeatureTests(unittest.TestCase):
    def test_constant_signal_moments_and_rescaling(self):
        wn = np.linspace(100.0, 800.0, 701)
        area, centroid, spread = signed_moments(wn, np.ones_like(wn))
        area2, centroid2, spread2 = signed_moments(wn, np.ones_like(wn) * 3)
        self.assertAlmostEqual(area, 700.0)
        self.assertAlmostEqual(centroid, 450.0)
        self.assertAlmostEqual(area2, 3 * area)
        self.assertAlmostEqual(centroid2, centroid)
        self.assertAlmostEqual(spread2, spread)
        with self.assertRaises(ValueError):
            signed_moments(wn, -np.ones_like(wn))
        _, _, invalid_spread = signed_moments(
            np.array([100.0, 450.0, 800.0]), np.array([-1.0, 10.0, -1.0])
        )
        self.assertTrue(np.isnan(invalid_spread))

    def test_gaussian_peak_width_and_flat_signal(self):
        wn = np.linspace(-10.0, 10.0, 201)
        signal = 4.0 + np.exp(-0.5 * (wn / 2.0) ** 2)
        area, width = peak_features(wn, signal)
        self.assertGreater(area, 0)
        self.assertAlmostEqual(width, 2 * np.sqrt(2 * np.log(2)) * 2, delta=0.1)
        _, flat_width = peak_features(wn, np.ones_like(wn))
        self.assertTrue(np.isnan(flat_width))

    def test_area_normalization_removes_uniform_multiplicative_scale(self):
        wn = np.linspace(100.0, 3425.0, 11084)
        spectrum = 5.0 + 0.0001 * wn + np.exp(-0.5 * ((wn - 375) / 2) ** 2)
        features = extract_features(wn, np.stack((spectrum, 3 * spectrum)))
        for column in ("area_normalized", "low_fingerprint_area_ratio",
                       "peak_375_area_normalized", "centroid", "spread"):
            self.assertAlmostEqual(features.loc[0, column], features.loc[1, column], places=7)
        self.assertAlmostEqual(features.loc[1, "area_raw"], 3 * features.loc[0, "area_raw"])


if __name__ == "__main__":
    unittest.main()
