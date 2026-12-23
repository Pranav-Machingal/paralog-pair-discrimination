import os
import sys
import unittest
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.config import SWISSPROT_SPLITS_DIR, get_all_pairs, HMM_TEMP_DIR
from src.features import FEATURE_FUNCS
from src.models.svm import train_linear_svm_grid_search
from src.models.hmm import evaluate_hmm_split

class TestSwissProtPipeline(unittest.TestCase):

  def test_swissprot_splits_integrity(self):
    summary_csv = os.path.join(SWISSPROT_SPLITS_DIR, 'swissprot_species_split_summary.csv')
    self.assertTrue(os.path.exists(summary_csv), f"Summary CSV not found: {summary_csv}")

    summary_df = pd.read_csv(summary_csv)
    expected_pairs = len(get_all_pairs())
    self.assertEqual(len(summary_df), expected_pairs, f"Expected {expected_pairs} pairs, found {len(summary_df)}")

    # Check each pair's split CSV
    for _, row in summary_df.iterrows():
      pair_name = row['Pair']
      fam1 = row['Family_1']
      fam2 = row['Family_2']
      split_csv = os.path.join(SWISSPROT_SPLITS_DIR, f"{pair_name}_folds.csv")
      self.assertTrue(os.path.exists(split_csv), f"Split CSV missing: {split_csv}")

      df = pd.read_csv(split_csv)
      self.assertEqual(len(df), row['Total_SP_Seqs'])
      self.assertIn('Fold', df.columns)

      for k in range(5):
        tr_mask = (df['Fold'] != k)
        te_mask = (df['Fold'] == k)

        # Check non-overlap
        self.assertEqual(len(df), tr_mask.sum() + te_mask.sum())

        # Check strict species-disjoint property
        tr_species = set(df.loc[tr_mask, 'Species']) - {'Unknown'}
        te_species = set(df.loc[te_mask, 'Species']) - {'Unknown'}
        leakage = tr_species.intersection(te_species)
        self.assertEqual(len(leakage), 0, f"Species leakage in {pair_name} fold {k}: {leakage}")

        # Check both classes present in train and test
        tr_fam1 = ((df['Family'] == fam1) & tr_mask).sum()
        tr_fam2 = ((df['Family'] == fam2) & tr_mask).sum()
        te_fam1 = ((df['Family'] == fam1) & te_mask).sum()
        te_fam2 = ((df['Family'] == fam2) & te_mask).sum()

        self.assertGreaterEqual(tr_fam1, 1, f"Fold {k} of {pair_name}: train {fam1} < 1")
        self.assertGreaterEqual(tr_fam2, 1, f"Fold {k} of {pair_name}: train {fam2} < 1")
        self.assertGreaterEqual(te_fam1, 1, f"Fold {k} of {pair_name}: test {fam1} < 1")
        self.assertGreaterEqual(te_fam2, 1, f"Fold {k} of {pair_name}: test {fam2} < 1")

  def test_svm_pilot_run(self):
    pair_name = "cdk1_vs_cdk2"
    split_csv = os.path.join(SWISSPROT_SPLITS_DIR, f"{pair_name}_folds.csv")
    self.assertTrue(os.path.exists(split_csv))

    df = pd.read_csv(split_csv)
    X = np.array([FEATURE_FUNCS['aac'](s) for s in df['Sequence']], dtype=np.float32)
    y = (df['Family'] == 'cdk2').astype(int).to_numpy()

    tr_idx = np.where(df['Fold'] != 0)[0]
    te_idx = np.where(df['Fold'] == 0)[0]

    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_te, y_te = X[te_idx], y[te_idx]

    clf, best_C, best_alpha, val_acc, val_bal, val_f1 = train_linear_svm_grid_search(
      X_tr, y_tr, random_state=42, n_jobs=2
    )

    self.assertIsNotNone(clf)
    self.assertGreater(best_C, 0)
    self.assertGreaterEqual(val_bal, 0.5)

    preds = clf.predict(X_te)
    self.assertEqual(len(preds), len(y_te))

  def test_hmm_pilot_split(self):
    pair_name = "cdk1_vs_cdk2"
    fam1, fam2 = "cdk1", "cdk2"
    split_csv = os.path.join(SWISSPROT_SPLITS_DIR, f"{pair_name}_folds.csv")
    df = pd.read_csv(split_csv)

    tr_mask = (df['Fold'] != 0)
    te_mask = (df['Fold'] == 0)

    df_tr1 = df[tr_mask & (df['Family'] == fam1)].reset_index(drop=True)
    df_tr2 = df[tr_mask & (df['Family'] == fam2)].reset_index(drop=True)
    df_te1 = df[te_mask & (df['Family'] == fam1)].reset_index(drop=True)
    df_te2 = df[te_mask & (df['Family'] == fam2)].reset_index(drop=True)

    test_out = os.path.join(HMM_TEMP_DIR, 'test_sp_hmm_out')
    test_temp = os.path.join(HMM_TEMP_DIR, 'test_sp_hmm_temp')

    res = evaluate_hmm_split(
      df_tr1, df_tr2, df_te1, df_te2,
      split_idx=0, fam1=fam1, fam2=fam2,
      out_dir=test_out, temp_dir=test_temp,
      threads=4, redo=True, seed=42
    )

    self.assertIsNotNone(res)
    te_acc, te_bal, te_f1, sp_acc, sp_bal, sp_f1, tr_acc, tr_bal, tr_f1, best_params = res

    self.assertGreaterEqual(te_bal, 0.5)
    self.assertIn('theta', best_params)
    self.assertTrue(os.path.exists(os.path.join(test_out, f"{fam1}_split0.hmm")))
    self.assertTrue(os.path.exists(os.path.join(test_out, f"{fam2}_split0.hmm")))
    self.assertTrue(os.path.exists(os.path.join(test_out, f"{fam1}.hmm")))

  def test_svm_gpu_option(self):
    from src.models.svm import is_cuml_available
    pair_name = "cdk1_vs_cdk2"
    split_csv = os.path.join(SWISSPROT_SPLITS_DIR, f"{pair_name}_folds.csv")
    df = pd.read_csv(split_csv)
    X = np.array([FEATURE_FUNCS['aac'](s) for s in df['Sequence']], dtype=np.float32)
    y = (df['Family'] == 'cdk2').astype(int).to_numpy()

    tr_idx = np.where(df['Fold'] != 0)[0]
    te_idx = np.where(df['Fold'] == 0)[0]

    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_te, y_te = X[te_idx], y[te_idx]

    use_gpu = is_cuml_available()
    clf, best_C, best_alpha, val_acc, val_bal, val_f1 = train_linear_svm_grid_search(
      X_tr, y_tr, use_gpu=use_gpu, random_state=42, n_jobs=1 if use_gpu else 2
    )

    self.assertIsNotNone(clf)
    self.assertGreater(best_C, 0)
    preds = clf.predict(X_te)
    self.assertEqual(len(preds), len(y_te))

  def test_adaptive_device_dispatch(self):
    from src.models.svm import resolve_device_for_feature, is_cuml_available
    has_cuml = is_cuml_available()

    # Rule 1: D < 4000 always uses CPU in 'auto' mode regardless of sample size N
    self.assertFalse(resolve_device_for_feature(device_mode='auto', feat_dim=20, n_samples=100))
    self.assertFalse(resolve_device_for_feature(device_mode='auto', feat_dim=20, n_samples=5000))
    self.assertFalse(resolve_device_for_feature(device_mode='auto', feat_dim=400, n_samples=200))
    self.assertFalse(resolve_device_for_feature(device_mode='auto', feat_dim=400, n_samples=10000))

    # Rule 2: D >= 4000 with small N (N < gpu_min_n) uses CPU in 'auto' mode
    self.assertFalse(resolve_device_for_feature(device_mode='auto', feat_dim=8000, n_samples=200, gpu_min_n=2500))
    self.assertFalse(resolve_device_for_feature(device_mode='auto', feat_dim=8000, n_samples=1819, gpu_min_n=2500))

    # Rule 3: D >= 4000 with large N (N >= gpu_min_n) uses GPU in 'auto' mode if cuML available
    expected_gpu = bool(has_cuml)
    self.assertEqual(resolve_device_for_feature(device_mode='auto', feat_dim=8000, n_samples=3000, gpu_min_n=2500), expected_gpu)
    self.assertEqual(resolve_device_for_feature(device_mode='auto', feat_dim=8000, n_samples=10000, gpu_min_n=2500), expected_gpu)

    # Rule 4: Explicit device overrides
    self.assertFalse(resolve_device_for_feature(device_mode='cpu', feat_dim=8000, n_samples=50000))
    self.assertEqual(resolve_device_for_feature(device_mode='gpu', feat_dim=20, n_samples=50), expected_gpu)

  def test_swissprot_per_fold_feature_scoring_and_topk(self):
    from src.scoring import compute_scores
    from src.features.composition import STANDARD_AMINO_ACIDS

    pair_name = "cdk1_vs_cdk2"
    fam1, fam2 = "cdk1", "cdk2"
    split_csv = os.path.join(SWISSPROT_SPLITS_DIR, f"{pair_name}_folds.csv")
    df = pd.read_csv(split_csv)
    X_all = np.array([FEATURE_FUNCS['aac'](s) for s in df['Sequence']], dtype=np.float32)

    sh_folds, mci_folds = [], []
    for k in range(5):
      tr1 = (df['Fold'] != k) & (df['Family'] == fam1)
      tr2 = (df['Fold'] != k) & (df['Family'] == fam2)
      X_k = np.vstack([X_all[tr1], X_all[tr2]])
      y_k = np.concatenate([np.zeros(tr1.sum()), np.ones(tr2.sum())])
      sh_k, mci_k, _ = compute_scores(X_k, y_k, num_permutations=10, alpha=0.5, random_seed=42, backend='jax')
      self.assertEqual(len(sh_k), 20)
      self.assertEqual(len(mci_k), 20)
      sh_folds.append(sh_k)
      mci_folds.append(mci_k)

    # Assemble decoupled wide-format score table and check Mean/Std consistency
    rows = []
    for idx in range(20):
      mci_vals = [float(mci_folds[k][idx]) for k in range(5)]
      sh_vals = [float(sh_folds[k][idx]) for k in range(5)]
      rec = {
        'Feature_Idx': idx,
        'Amino_Acid': STANDARD_AMINO_ACIDS[idx],
        'MCI_Score': float(np.mean(mci_vals)),
        'MCI_Score_Std': float(np.std(mci_vals)),
        'Shapley_Score': float(np.mean(sh_vals)),
        'Shapley_Score_Std': float(np.std(sh_vals)),
      }
      for k in range(5):
        rec[f'MCI_Score_Fold{k}'] = mci_vals[k]
        rec[f'Shapley_Score_Fold{k}'] = sh_vals[k]
      rows.append(rec)
    scores_df = pd.DataFrame(rows)
    self.assertAlmostEqual(
      scores_df.loc[0, 'MCI_Score'],
      np.mean([scores_df.loc[0, f'MCI_Score_Fold{k}'] for k in range(5)]),
      places=6
    )

    # Verify per-fold Top-3 feature selection and training on Fold 0
    top3_idx = scores_df.nlargest(3, 'MCI_Score_Fold0')['Feature_Idx'].values
    self.assertEqual(len(top3_idx), 3)
    tr_idx = np.where(df['Fold'] != 0)[0]
    te_idx = np.where(df['Fold'] == 0)[0]
    y_all = (df['Family'] == fam2).astype(int).to_numpy()
    clf, best_C, _, _, val_bal, _ = train_linear_svm_grid_search(
      X_all[tr_idx][:, top3_idx], y_all[tr_idx], random_state=42, n_jobs=2
    )
    self.assertGreater(best_C, 0)
    self.assertGreaterEqual(val_bal, 0.5)
    preds = clf.predict(X_all[te_idx][:, top3_idx])
    self.assertEqual(len(preds), len(te_idx))

  def test_tripeptide_aa_scoring_and_topk(self):
    from src.scoring import compute_aa_scores

    pair_name = "cdk1_vs_cdk2"
    fam1, fam2 = "cdk1", "cdk2"
    split_csv = os.path.join(SWISSPROT_SPLITS_DIR, f"{pair_name}_folds.csv")
    df = pd.read_csv(split_csv)
    X_tpc = np.array([FEATURE_FUNCS['tpc'](s) for s in df['Sequence']], dtype=np.float32)
    self.assertEqual(X_tpc.shape[1], 8000)

    tr_mask = (df['Fold'] != 0)
    te_mask = (df['Fold'] == 0)
    y_all = (df['Family'] == fam2).astype(int).to_numpy()

    sh_k, mci_k, argmax_k = compute_aa_scores(
      X_tpc[tr_mask], y_all[tr_mask], num_permutations=10, alpha=0.5, random_seed=42, backend='jax'
    )
    self.assertEqual(len(sh_k), 20)
    self.assertEqual(len(mci_k), 20)
    self.assertEqual(len(argmax_k), 20)
    self.assertTrue(np.all(np.isfinite(sh_k)))
    self.assertTrue(np.all(np.isfinite(mci_k)))

    top3_aa = np.argsort(mci_k)[-3:]
    top3_tri_idx = [int(i) * 400 + int(j) * 20 + int(l) for i in top3_aa for j in top3_aa for l in top3_aa]
    self.assertEqual(len(top3_tri_idx), 27)

    clf, best_C, _, _, _, _ = train_linear_svm_grid_search(
      X_tpc[tr_mask][:, top3_tri_idx], y_all[tr_mask], random_state=42, n_jobs=2
    )
    self.assertGreater(best_C, 0)
    preds = clf.predict(X_tpc[te_mask][:, top3_tri_idx])
    self.assertEqual(len(preds), int(te_mask.sum()))

  def test_lcss_pruning(self):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    from src.scoring.lcss import find_redundant_components_95, pairwise_lcss_same, to_byte_list

    # Verify exact equivalence between pruned 95% LCSS Union-Find and full O(N^2) matrix
    rng = np.random.default_rng(42)
    aas = list("ACDEFGHIKLMNPQRSTVWY")
    base1 = "".join(rng.choice(aas, size=100))
    base2 = "".join(rng.choice(aas, size=140))
    # Near-identical variant (>95% LCS): mutate 2 residues of 100
    var1 = base1[:10] + "AA" + base1[12:]
    # Different variant (<90% LCS): mutate 20 residues
    var1_diff = base1[:10] + "".join(rng.choice(aas, size=20)) + base1[30:]
    # Short fragment (50 aa) and chimeric sequence sharing prefix
    frag = base1[:50]
    seqs = [base1, var1_diff, var1, base2, frag, base2 + "GGGGGG"]

    mat = pairwise_lcss_same(to_byte_list(seqs))
    N = len(seqs)
    rows, cols = [i for i in range(N)], [i for i in range(N)]
    idx = 0
    for i in range(N):
      for j in range(i + 1, N):
        if mat[idx] >= 0.95:
          rows.extend([i, j])
          cols.extend([j, i])
        idx += 1
    graph = csr_matrix((np.ones(len(rows), dtype=bool), (rows, cols)), shape=(N, N))
    _, labels = connected_components(csgraph=graph, directed=False)
    expected_kept = []
    seen = set()
    for i, lbl in enumerate(labels):
      if lbl not in seen:
        expected_kept.append(i)
        seen.add(lbl)

    actual_kept = find_redundant_components_95(seqs, cutoff=0.95)
    self.assertEqual(actual_kept, expected_kept)

if __name__ == '__main__':
  unittest.main()
