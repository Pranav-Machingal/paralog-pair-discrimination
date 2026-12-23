import unittest
import numpy as np
from src.features.composition import STANDARD_AMINO_ACIDS
from src.features.peptide import get_dpc_features, get_tpc_features
from src.features import FEATURE_FUNCS


class TestPeptideFeatures(unittest.TestCase):

  def test_dpc_shape_and_type(self):
    seq = "ACDEFGHIKLMNPQRSTVWY"
    dpc = get_dpc_features(seq)
    self.assertIsInstance(dpc, np.ndarray)
    self.assertEqual(dpc.shape, (400,))
    self.assertEqual(dpc.dtype, np.float64)

  def test_tpc_shape_and_type(self):
    seq = "ACDEFGHIKLMNPQRSTVWY"
    tpc = get_tpc_features(seq)
    self.assertIsInstance(tpc, np.ndarray)
    self.assertEqual(tpc.shape, (8000,))
    self.assertEqual(tpc.dtype, np.float64)

  def test_dpc_normalization(self):
    seq = "ACDEFGHIKLMNPQRSTVWY" * 5
    dpc = get_dpc_features(seq, normalize=True)
    self.assertAlmostEqual(float(dpc.sum()), 1.0, places=6)

    dpc_raw = get_dpc_features(seq, normalize=False)
    self.assertEqual(int(dpc_raw.sum()), len(seq) - 1)

  def test_tpc_normalization(self):
    seq = "ACDEFGHIKLMNPQRSTVWY" * 5
    tpc = get_tpc_features(seq, normalize=True)
    self.assertAlmostEqual(float(tpc.sum()), 1.0, places=6)

    tpc_raw = get_tpc_features(seq, normalize=False)
    self.assertEqual(int(tpc_raw.sum()), len(seq) - 2)

  def test_toy_sequence_exact_counts(self):
    # 'ACDEF': standard AAs A=0, C=1, D=2, E=3, F=4
    seq = "ACDEF"
    dpc = get_dpc_features(seq, normalize=False)
    self.assertEqual(dpc[0 * 20 + 1], 1.0)  # AC
    self.assertEqual(dpc[1 * 20 + 2], 1.0)  # CD
    self.assertEqual(dpc[2 * 20 + 3], 1.0)  # DE
    self.assertEqual(dpc[3 * 20 + 4], 1.0)  # EF
    self.assertEqual(dpc.sum(), 4.0)

    tpc = get_tpc_features(seq, normalize=False)
    self.assertEqual(tpc[0 * 400 + 1 * 20 + 2], 1.0)  # ACD
    self.assertEqual(tpc[1 * 400 + 2 * 20 + 3], 1.0)  # CDE
    self.assertEqual(tpc[2 * 400 + 3 * 20 + 4], 1.0)  # DEF
    self.assertEqual(tpc.sum(), 3.0)

  def test_edge_cases(self):
    # Empty string
    self.assertEqual(get_dpc_features("").sum(), 0.0)
    self.assertEqual(get_tpc_features("").sum(), 0.0)

    # String too short
    self.assertEqual(get_dpc_features("A").sum(), 0.0)
    self.assertEqual(get_tpc_features("AC").sum(), 0.0)

    # All non-standard
    self.assertEqual(get_dpc_features("XXXX").sum(), 0.0)
    self.assertEqual(get_tpc_features("XXXX").sum(), 0.0)

  def test_non_standard_handling(self):
    # 'ACXDE': 'AC' (valid) and 'DE' (valid); pairs with 'X' discarded
    seq = "ACXDE"
    dpc = get_dpc_features(seq, normalize=True)
    self.assertAlmostEqual(float(dpc.sum()), 1.0, places=6)
    self.assertAlmostEqual(dpc[0 * 20 + 1], 0.5, places=6)  # AC
    self.assertAlmostEqual(dpc[2 * 20 + 3], 0.5, places=6)  # DE

  def test_case_insensitivity(self):
    upper_dpc = get_dpc_features("ACDEF")
    lower_dpc = get_dpc_features("acdef")
    np.testing.assert_array_almost_equal(upper_dpc, lower_dpc)

    upper_tpc = get_tpc_features("ACDEF")
    lower_tpc = get_tpc_features("acdef")
    np.testing.assert_array_almost_equal(upper_tpc, lower_tpc)

  def test_registered_in_feature_funcs(self):
    self.assertIn('dpc', FEATURE_FUNCS)
    self.assertIn('tpc', FEATURE_FUNCS)
    seq = "ACDEF"
    dpc = FEATURE_FUNCS['dpc'](seq)
    tpc = FEATURE_FUNCS['tpc'](seq)
    self.assertEqual(dpc.shape, (400,))
    self.assertEqual(tpc.shape, (8000,))


if __name__ == '__main__':
  unittest.main()
