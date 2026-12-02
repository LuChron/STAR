import unittest

import numpy as np


class ObservationStrataTests(unittest.TestCase):
    def test_rmse_differences_use_paired_windows_and_include_zero_observations(self):
        from evidence_figures import observation_deltas

        target = np.zeros((4, 2))
        standard = np.array([[1, 1], [3, 4], [1, 3], [2, 2]])
        mixed = np.array([[0, 0], [0, 5], [2, 2], [1, 1]])
        mask = np.arange(16)[None] < np.array([0, 2, 4, 16])[:, None]
        result = observation_deltas(target, standard, mixed, mask)
        self.assertEqual(list(result), ["0", "1–3", "4–7", "16+"])
        self.assertEqual(result["0"], (-1.0, 1))
        self.assertEqual(result["1–3"], (0.0, 1))
        self.assertAlmostEqual(result["4–7"][0], 2 - np.sqrt(5))
        self.assertEqual(result["16+"], (-1.0, 1))


class GapHistoryTests(unittest.TestCase):
    def test_empty_current_window_uses_only_preceding_history(self):
        from evidence_figures import empty_window_strata

        mask = np.array([0, 1, 0, 0, 0, 0, 1, 0, 0], dtype=bool)[:, None]
        result = empty_window_strata(mask, history=2)
        np.testing.assert_array_equal(result["observed history"], [2, 3, 7, 8])
        np.testing.assert_array_equal(result["empty history"], [4, 5])

    def test_training_profile_replaces_only_empty_history(self):
        from evidence_figures import use_gap_prior

        original = np.arange(14, dtype=float).reshape(7, 2)
        mask = np.array([0, 1, 0, 0, 0, 0, 1], dtype=bool)[:, None]
        result = use_gap_prior(original, mask, 2, np.array([80.0, 81.0]))
        np.testing.assert_array_equal(result[[4, 5]], [[80, 81], [80, 81]])
        np.testing.assert_array_equal(result[[0, 1, 2, 3, 6]], original[[0, 1, 2, 3, 6]])
        np.testing.assert_array_equal(original[[4, 5]], [[8, 9], [10, 11]])
