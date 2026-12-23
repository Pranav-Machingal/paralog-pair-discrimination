"""Tests for MMseqs2 exhaustive pairwise identity computation and plotting."""

import os
import sys
import unittest
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.config import DATASET_DIR
from src.scoring.identity import compute_mmseqs_pairwise_identity, subsample_sequences


class TestIdentityPipeline(unittest.TestCase):

  def test_visualization_import_succeeds(self):
    import src.visualization.plots as plots
    self.assertTrue(hasattr(plots, 'plot_identity_pair_distributions'))
    self.assertTrue(hasattr(plots, 'plot_lcss_pair_distributions'))

  def test_subsample_deterministic_and_bounded(self):
    seqs = [f"MKWVTFISLLFLFSSAYS_{i}" for i in range(50)]
    s1 = subsample_sequences(seqs, max_seqs=10, seed=42)
    s2 = subsample_sequences(seqs, max_seqs=10, seed=42)
    self.assertEqual(len(s1), 10)
    self.assertEqual(s1, s2)
    self.assertEqual(len(subsample_sequences(seqs, max_seqs=100, seed=42)), 50)

  def test_mmseqs_exhaustive_within_and_inter_cardinality(self):
    h2a = pd.read_csv(os.path.join(DATASET_DIR, 'histone', 'histone_h2a_train.csv'))['Sequence'].dropna().head(12).tolist()
    h2b = pd.read_csv(os.path.join(DATASET_DIR, 'histone', 'histone_h2b_train.csv'))['Sequence'].dropna().head(10).tolist()

    within = compute_mmseqs_pairwise_identity(h2a, seqs2=None, seq_id_mode=2, threads=4)
    inter = compute_mmseqs_pairwise_identity(h2a, seqs2=h2b, seq_id_mode=2, threads=4)

    self.assertEqual(len(within), 12 * 11 // 2)
    self.assertEqual(len(inter), 12 * 10)
    self.assertTrue(np.all((within >= 0.0) & (within <= 1.0)))
    self.assertTrue(np.all((inter >= 0.0) & (inter <= 1.0)))
    self.assertGreater(float(np.min(within)), 0.0)
    self.assertGreater(float(np.median(within)), float(np.median(inter)))

  def test_mmseqs_createdb_reordering_does_not_drop_within_pairs(self):
    sp_df = pd.read_csv(os.path.join(DATASET_DIR, 'swissprot_splits', 'tubulin_alpha_vs_tubulin_beta_folds.csv'))
    ta_seqs = sp_df[sp_df['Family'] == 'tubulin_alpha']['Sequence'].dropna().tolist()
    within = compute_mmseqs_pairwise_identity(ta_seqs, seqs2=None, seq_id_mode=2, threads=4)
    self.assertEqual(len(within), len(ta_seqs) * (len(ta_seqs) - 1) // 2)
    self.assertEqual(int((within == 0.0).sum()), 0)
    self.assertGreater(float(np.min(within)), 0.30)


if __name__ == '__main__':
  unittest.main()
