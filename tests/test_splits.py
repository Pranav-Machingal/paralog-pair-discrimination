import unittest
import numpy as np
import pandas as pd
from src.data.split import clean_species, create_species_disjoint_splits


class TestSplitMethodologies(unittest.TestCase):

  def setUp(self):
    # Create synthetic dataset with known species structure
    # 10 shared species, 5 orphan species each
    fam1_data = []
    fam2_data = []

    for i in range(10):
      sp = f"Genus{i} species{i}"
      # 3 seqs each in fam1 and fam2
      for j in range(3):
        fam1_data.append({"Sequence": "ACDEFGHIKLMNPQRSTVWY" * 2, "Species": sp})
        fam2_data.append({"Sequence": "WVTSRQPNMLKIHGFEDCA" * 2, "Species": sp})

    for i in range(10, 15):
      sp1 = f"Orphanone{i} species{i}"
      for j in range(2):
        fam1_data.append({"Sequence": "ACDEFGHIKLMNPQRSTVWY" * 2, "Species": sp1})

      sp2 = f"Orphantwo{i} species{i}"
      for j in range(2):
        fam2_data.append({"Sequence": "WVTSRQPNMLKIHGFEDCA" * 2, "Species": sp2})

    self.df1 = pd.DataFrame(fam1_data)
    self.df2 = pd.DataFrame(fam2_data)

  def test_zero_species_leakage(self):
    folds1, folds2, metrics = create_species_disjoint_splits(self.df1, self.df2, n_folds=5)

    self.assertEqual(len(folds1), len(self.df1))
    self.assertEqual(len(folds2), len(self.df2))

    # Verify zero species leakage for every fold
    for f in range(5):
      tr_sp1 = set(self.df1['Species'][folds1 != f])
      tr_sp2 = set(self.df2['Species'][folds2 != f])
      tr_sp = tr_sp1.union(tr_sp2)

      te_sp1 = set(self.df1['Species'][folds1 == f])
      te_sp2 = set(self.df2['Species'][folds2 == f])
      te_sp = te_sp1.union(te_sp2)

      intersection = tr_sp.intersection(te_sp)
      self.assertEqual(len(intersection), 0, f"Species leakage detected in fold {f}: {intersection}")

  def test_fold_counts_balance(self):
    folds1, folds2, metrics = create_species_disjoint_splits(self.df1, self.df2, n_folds=5)
    total_counts = np.bincount(folds1, minlength=5) + np.bincount(folds2, minlength=5)
    # Check that maximum fold size is within 25% of minimum fold size
    self.assertLess(max(total_counts) - min(total_counts), 5)

  def test_clean_species(self):
    self.assertEqual(clean_species("Homo sapiens (Human)"), "Homo sapiens")
    self.assertEqual(clean_species("Mus musculus"), "Mus musculus")
    self.assertEqual(clean_species(np.nan), "Unknown")
    self.assertEqual(clean_species(""), "Unknown")


if __name__ == '__main__':
  unittest.main()
