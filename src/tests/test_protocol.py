import unittest
import numpy as np


class FormalProtocolTests(unittest.TestCase):
    def test_overlap_in_packet_trace_preserves_same_observations(self):
        from protocol import packet_trace_masks
        masks = packet_trace_masks(40, 64, 32, 0.9, 7, run=13)
        self.assertEqual(masks.shape, (40, 64))
        np.testing.assert_array_equal(masks[:-1, 32:], masks[1:, :32])
        trace = np.concatenate([masks[0], masks[1:, 32:].ravel()])
        self.assertEqual(int(trace.sum()), 131)
        self.assertTrue(np.any(masks.sum(axis=1) == 0))

    def test_manifest_split_is_deterministic_nonoverlapping_and_complete(self):
        from protocol import sequence_split
        names = [f"PERSON{n % 7 + 1}/WALKING_{n % 7 + 1}_{n}.mat" for n in range(240)]
        one = sequence_split(names)
        two = sequence_split(names[::-1])
        self.assertEqual(one, two)
        self.assertEqual([len(one[k]) for k in ("train", "valid", "test")], [192, 2, 46])
        self.assertCountEqual([p for files in one.values() for p in files], names)

    def test_fixed_dictionary_lasso_matches_orthogonal_objective(self):
        from protocol import orthogonal_lasso
        dictionary = np.array([[0., 1.], [-1., 0.]])
        result = orthogonal_lasso(dictionary, np.array([[3., 4.], [1., 2.]]), penalty=5)
        np.testing.assert_allclose(result, [[-1.5, 0.5], [0., 0.]])


class BaselineCompatibility(unittest.TestCase):
    def test_iht_tied_threshold_keeps_published_dictionary_convention(self):
        from evaluate_formal import iht_spectrum, spectra_from_coefficients
        from md_extraction.sparsity_based import iht, partial_fourier
        from utils import complex_to_real_vector

        raw = np.zeros((1, 2, 64), dtype=np.complex128)
        raw[0, :, 17] = [4 + 1j, 3 + 3j]
        mask = np.zeros((1, 64), dtype=bool)
        mask[0, [9, 17, 24, 33]] = True
        basis = partial_fourier(64, np.flatnonzero(mask[0]))
        coeff = iht(np.broadcast_to(basis, (2, *basis.shape)),
                    (raw[0] * np.hanning(64))[:, mask[0]], True, n_iters=1)
        expected = spectra_from_coefficients(coeff[..., 0][None])
        actual = iht_spectrum(complex_to_real_vector(raw), mask, True)
        np.testing.assert_allclose(actual, expected, atol=1e-6)
