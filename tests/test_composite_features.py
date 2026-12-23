import unittest
import numpy as np
from src.features.peptide import get_dpc_features
from src.features.oaac import get_oaac_features
from src.features.composite import get_dpc_2oaac_features
from src.features import FEATURE_FUNCS


class TestCompositeFeatures(unittest.TestCase):

  def test_shape_and_type(self):
    seq = "ACDEFGHIKLMNPQRSTVWY"
    feat = get_dpc_2oaac_features(seq)
    self.assertIsInstance(feat, np.ndarray)
    self.assertEqual(feat.shape, (800,))
    self.assertEqual(feat.dtype, np.float64)

  def test_block_integrity(self):
    seq = "ACDEFGHIKLMNPQRSTVWY" * 3
    feat = get_dpc_2oaac_features(seq, normalize=True)
    dpc_expected = get_dpc_features(seq, normalize=True)
    oaac_expected = get_oaac_features(seq, k=2, flatten=True, normalize=True)

    np.testing.assert_array_almost_equal(feat[:400], dpc_expected)
    np.testing.assert_array_almost_equal(feat[400:], oaac_expected)

  def test_edge_cases(self):
    # Empty string
    empty_feat = get_dpc_2oaac_features("")
    self.assertEqual(empty_feat.shape, (800,))
    self.assertEqual(empty_feat.sum(), 0.0)

    # Single character
    single_feat = get_dpc_2oaac_features("A")
    self.assertEqual(single_feat.shape, (800,))
    self.assertEqual(single_feat.sum(), 0.0)

    # All non-standard
    nonstd_feat = get_dpc_2oaac_features("XXXX")
    self.assertEqual(nonstd_feat.shape, (800,))
    self.assertEqual(nonstd_feat.sum(), 0.0)

  def test_registry(self):
    self.assertIn('dpc_2oaac', FEATURE_FUNCS)
    func = FEATURE_FUNCS['dpc_2oaac']
    seq = "ACDEFGHIKLMNPQRSTVWY"
    feat = func(seq)
    self.assertEqual(feat.shape, (800,))


if __name__ == '__main__':
  unittest.main()
