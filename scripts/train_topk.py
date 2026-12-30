import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import argparse
import joblib
import pandas as pd
import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from src.config import (
  DATASET_DIR, RESULTS_DIR, MODELS_TOPK_DIR, MODELS_TOPK_SWISSPROT_DIR,
  SWISSPROT_SPLITS_DIR, get_pair_map
)
from src.features import FEATURE_FUNCS
from src.models.svm import train_linear_svm_grid_search

parser = argparse.ArgumentParser(description="Train SVM classifiers using Top-K MCI/SV features")
parser.add_argument('--features', nargs='+', default=['aac', '2oaac', 'dpc'], help='Features to train on (e.g. aac 2oaac dpc)')
parser.add_argument('--split-type', type=str, choices=['species', 'cluster'], default='species', help='Split strategy: species (default Protocol A) or cluster (legacy MMseqs2 80%%)')
parser.add_argument('--dataset-mode', type=str, choices=['full', 'swissprot'], default='full', help='Dataset mode: full (SwissProt+TrEMBL) or swissprot (Swiss-Prot only)')
parser.add_argument('--splits-dir', type=str, default=None, help='Optional override directory containing {pair}_folds.csv')
parser.add_argument('--scores-file', type=str, default=None, help='Optional override path for feature importance scores CSV')
parser.add_argument('--results-file', type=str, default=None, help='Optional override path for top-k results CSV')
parser.add_argument('--models-dir', type=str, default=None, help='Optional override directory for saved top-k models')
parser.add_argument('--n-folds', type=int, default=5, help='Number of cross-validation folds (default: 5)')
parser.add_argument('--k', type=int, nargs='+', default=[3, 5, 7, 10], help='Number(s) of top features to use (default: 3 5 7 10)')
parser.add_argument('--metric', type=str, choices=['mci', 'sv'], default='mci', help='Metric to rank features by')
parser.add_argument('--redo', action='store_true', help='Redo all training even if already computed')
parser.add_argument('--pair', type=str, default=None, help='Specific pair to process (e.g. c3_nsat_vs_c4_nsat)')
parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility (default: 42)')
args = parser.parse_args()

np.random.seed(args.seed)

if args.dataset_mode == 'swissprot':
  models_dir = MODELS_TOPK_SWISSPROT_DIR
  results_file = f'{RESULTS_DIR}/topk_{args.metric}_results_swissprot_only.csv'
  scores_file = f'{RESULTS_DIR}/feature_importance_scores_swissprot_only.csv'
else:
  models_dir = MODELS_TOPK_DIR
  results_file = (
    f'{RESULTS_DIR}/topk_{args.metric}_results.csv'
    if args.split_type == 'species'
    else f'{RESULTS_DIR}/topk_{args.metric}_results_cluster_legacy.csv'
  )
  scores_file = f'{RESULTS_DIR}/feature_importance_scores.csv'

if args.models_dir is not None:
  models_dir = args.models_dir
if args.results_file is not None:
  results_file = args.results_file
if args.scores_file is not None:
  scores_file = args.scores_file

os.makedirs(models_dir, exist_ok=True)
os.makedirs(os.path.dirname(os.path.abspath(results_file)), exist_ok=True)

if not os.path.exists(scores_file):
  print(f"Error: {scores_file} not found. Run scripts/compute_feature_scores.py first.")
  sys.exit(1)

scores_df = pd.read_csv(scores_file)

existing_results = []
computed_tasks = set()
if os.path.exists(results_file):
  try:
    df_ex = pd.read_csv(results_file)
    existing_results = df_ex.to_dict('records')
    for row in existing_results:
      if pd.notna(row.get('Test_Balanced_Accuracy_Std')):
        computed_tasks.add((row['Pair'], row['Feature'], row['K']))
  except pd.errors.EmptyDataError:
    pass

pair_map = get_pair_map()
if args.pair:
  pair_map = {k: v for k, v in pair_map.items() if k == args.pair}


def load_cluster_data(group, family, feat_name):
  """Loads legacy MMseqs2 cluster-split sequences and extracts feature matrix."""
  path = f'{DATASET_DIR}/{group}/{family}_folds.csv'
  if os.path.exists(path):
    df = pd.read_csv(path)
  else:
    tr = pd.read_csv(f'{DATASET_DIR}/{group}/{family}_train.csv')
    te = pd.read_csv(f'{DATASET_DIR}/{group}/{family}_test.csv')
    tr['Fold'] = 1
    te['Fold'] = 0
    df = pd.concat([tr, te], ignore_index=True)
  df = df.dropna(subset=['Sequence']).reset_index(drop=True)
  if 'Species' not in df.columns:
    df['Species'] = 'Unknown'
  if 'Fold' not in df.columns:
    df['Fold'] = 0
  func = FEATURE_FUNCS[feat_name]
  feats = np.array([func(s) for s in df['Sequence']])
  return df, feats


def get_topk_indices_for_fold(pair_feat_scores, feat_name, k_val, metric, fold_k):
  """
  Selects top-K amino acid indices for fold_k using the fold-specific importance column
  (e.g. MCI_Score_Fold0) if available, falling back to overall mean column.
  """
  base_col = 'MCI_Score' if metric == 'mci' else 'Shapley_Score'
  fold_col = f'{base_col}_Fold{fold_k}'
  sort_col = fold_col if fold_col in pair_feat_scores.columns else base_col
  k_actual = min(k_val, len(pair_feat_scores))
  top_rows = pair_feat_scores.nlargest(k_actual, sort_col)
  top_aa_idx = top_rows['Feature_Idx'].values
  top_aa_labels = [str(a) for a in top_rows['Amino_Acid'].values]
  if feat_name in ('2oaac', 'dpc'):
    topk_idx = [int(i) * 20 + int(j) for i in top_aa_idx for j in top_aa_idx]
  elif feat_name in ('3oaac', 'tpc'):
    topk_idx = [
      int(i) * 400 + int(j) * 20 + int(l)
      for i in top_aa_idx for j in top_aa_idx for l in top_aa_idx
    ]
  else:
    topk_idx = [int(i) for i in top_aa_idx]
  return topk_idx, top_aa_labels


def evaluate_single_topk_fold(
  k, feat1_arr, feat2_arr, folds1, folds2, topk_idx,
  sp_mask1, sp_mask2, seed=42, inner_n_jobs=4
):
  """Trains and evaluates Top-K Linear SVM on a single CV fold with zero leakage."""
  tr_idx1 = np.where(folds1 != k)[0]
  tr_idx2 = np.where(folds2 != k)[0]
  te_idx1 = np.where(folds1 == k)[0]
  te_idx2 = np.where(folds2 == k)[0]

  if len(te_idx1) == 0 or len(te_idx2) == 0 or len(tr_idx1) == 0 or len(tr_idx2) == 0:
    return None

  X_tr1 = feat1_arr[tr_idx1][:, topk_idx]
  X_tr2 = feat2_arr[tr_idx2][:, topk_idx]
  X_tr = np.vstack([X_tr1, X_tr2])
  y_tr = np.concatenate([np.zeros(len(X_tr1)), np.ones(len(X_tr2))])

  X_te1 = feat1_arr[te_idx1][:, topk_idx]
  X_te2 = feat2_arr[te_idx2][:, topk_idx]
  X_te = np.vstack([X_te1, X_te2])
  y_te = np.concatenate([np.zeros(len(X_te1)), np.ones(len(X_te2))])

  clf, best_C, best_alpha, val_acc, val_bal, val_f1 = train_linear_svm_grid_search(
    X_tr, y_tr, random_state=seed + k, n_jobs=inner_n_jobs
  )
  y_tr_pred = clf.predict(X_tr)
  tr_acc = accuracy_score(y_tr, y_tr_pred)
  tr_bal = balanced_accuracy_score(y_tr, y_tr_pred)
  tr_f1 = f1_score(y_tr, y_tr_pred, average='macro')

  y_pred = clf.predict(X_te)
  te_acc = accuracy_score(y_te, y_pred)
  te_bal = balanced_accuracy_score(y_te, y_pred)
  te_f1 = f1_score(y_te, y_pred, average='macro')

  sp_res = None
  sp_te_idx1 = np.where((folds1 == k) & sp_mask1)[0]
  sp_te_idx2 = np.where((folds2 == k) & sp_mask2)[0]
  if len(sp_te_idx1) > 0 and len(sp_te_idx2) > 0:
    X_sp1 = feat1_arr[sp_te_idx1][:, topk_idx]
    X_sp2 = feat2_arr[sp_te_idx2][:, topk_idx]
    X_sp = np.vstack([X_sp1, X_sp2])
    y_sp = np.concatenate([np.zeros(len(X_sp1)), np.ones(len(X_sp2))])
    y_sp_pred = clf.predict(X_sp)
    sp_res = (
      accuracy_score(y_sp, y_sp_pred),
      balanced_accuracy_score(y_sp, y_sp_pred),
      f1_score(y_sp, y_sp_pred, average='macro')
    )

  return {
    'k': k,
    'clf': clf,
    'best_C': best_C,
    'best_alpha': best_alpha,
    'tr_acc': tr_acc,
    'tr_bal': tr_bal,
    'tr_f1': tr_f1,
    'val_acc': val_acc,
    'val_bal': val_bal,
    'val_f1': val_f1,
    'te_acc': te_acc,
    'te_bal': te_bal,
    'te_f1': te_f1,
    'sp_res': sp_res
  }


def calc_mean_std(arr):
  """Computes mean and standard deviation ignoring NaN entries."""
  valid = [x for x in arr if pd.notna(x)]
  if len(valid) == 0:
    return np.nan, np.nan
  m = float(np.mean(valid))
  s = float(np.std(valid)) if len(valid) > 1 else 0.0
  return m, s


for feat_name in args.features:
  feat_scores = scores_df[scores_df['Feature_Group'] == feat_name]
  if feat_scores.empty:
    print(f"No scores found for {feat_name}, skipping.")
    continue

  for pair_name in feat_scores['Pair'].unique():
    if pair_name not in pair_map:
      continue

    group_name, fam1, fam2 = pair_map[pair_name]
    pair_feat_scores = feat_scores[feat_scores['Pair'] == pair_name]
    pair_models_dir = os.path.join(models_dir, pair_name)

    pending_ks = []
    for k_val in args.k:
      model_file = os.path.join(pair_models_dir, f"{feat_name}_top{k_val}_{args.metric}.pkl")
      already_done = (pair_name, feat_name, k_val) in computed_tasks
      if args.dataset_mode == 'swissprot' or args.splits_dir is not None:
        already_done = already_done and os.path.exists(model_file)
      if not already_done or args.redo:
        pending_ks.append(k_val)
      else:
        print(f"Skipping {pair_name} for {feat_name} top-{k_val} (already computed)")

    if not pending_ks:
      continue

    if args.splits_dir is not None:
      pair_csv = os.path.join(args.splits_dir, f'{pair_name}_folds.csv')
      if not os.path.exists(pair_csv):
        print(f"Error: {pair_csv} not found.")
        continue
      combined_df = pd.read_csv(pair_csv).dropna(subset=['Sequence']).reset_index(drop=True)
      if 'Species' not in combined_df.columns:
        combined_df['Species'] = 'Unknown'
      df1 = combined_df[combined_df['Family'] == fam1].reset_index(drop=True)
      df2 = combined_df[combined_df['Family'] == fam2].reset_index(drop=True)
      func = FEATURE_FUNCS[feat_name]
      feat1 = np.array([func(s) for s in df1['Sequence']], dtype=np.float32)
      feat2 = np.array([func(s) for s in df2['Sequence']], dtype=np.float32)
    elif args.dataset_mode == 'swissprot':
      pair_csv = f'{SWISSPROT_SPLITS_DIR}/{pair_name}_folds.csv'
      if not os.path.exists(pair_csv):
        print(f"Error: {pair_csv} not found. Run scripts/create_swissprot_splits.py first.")
        continue
      combined_df = pd.read_csv(pair_csv).dropna(subset=['Sequence']).reset_index(drop=True)
      df1 = combined_df[combined_df['Family'] == fam1].reset_index(drop=True)
      df2 = combined_df[combined_df['Family'] == fam2].reset_index(drop=True)
      func = FEATURE_FUNCS[feat_name]
      feat1 = np.array([func(s) for s in df1['Sequence']], dtype=np.float32)
      feat2 = np.array([func(s) for s in df2['Sequence']], dtype=np.float32)
    elif args.split_type == 'species':
      pair_csv = f'{DATASET_DIR}/species_splits/{pair_name}_folds.csv'
      if not os.path.exists(pair_csv):
        print(f"Error: {pair_csv} not found. Run scripts/create_species_splits.py first.")
        continue
      combined_df = pd.read_csv(pair_csv).dropna(subset=['Sequence']).reset_index(drop=True)
      df1 = combined_df[combined_df['Family'] == fam1].reset_index(drop=True)
      df2 = combined_df[combined_df['Family'] == fam2].reset_index(drop=True)
      func = FEATURE_FUNCS[feat_name]
      feat1 = np.array([func(s) for s in df1['Sequence']], dtype=np.float32)
      feat2 = np.array([func(s) for s in df2['Sequence']], dtype=np.float32)
    else:
      df1, feat1 = load_cluster_data(group_name, fam1, feat_name)
      df2, feat2 = load_cluster_data(group_name, fam2, feat_name)

    sp1 = set(df1['Species']) - {'Unknown'}
    sp2 = set(df2['Species']) - {'Unknown'}
    shared_species = sp1.intersection(sp2)
    sp_mask1 = df1['Species'].isin(shared_species).to_numpy()
    sp_mask2 = df2['Species'].isin(shared_species).to_numpy()

    folds1 = df1['Fold'].to_numpy()
    folds2 = df2['Fold'].to_numpy()

    if args.dataset_mode == 'swissprot' or args.splits_dir is not None:
      os.makedirs(pair_models_dir, exist_ok=True)

    for k_val in pending_ks:
      model_file = os.path.join(pair_models_dir, f"{feat_name}_top{k_val}_{args.metric}.pkl")

      # Precompute fold-specific Top-K feature indices for zero cross-fold leakage
      topk_idx_per_fold = {}
      topk_aas_per_fold = {}
      for fold_k in range(args.n_folds):
        idx_k, aas_k = get_topk_indices_for_fold(
          pair_feat_scores, feat_name, k_val, args.metric, fold_k
        )
        topk_idx_per_fold[fold_k] = idx_k
        topk_aas_per_fold[fold_k] = aas_k

      outer_n_jobs = min(args.n_folds, 5)
      inner_n_jobs = min(4, max(1, (os.cpu_count() or 32) // outer_n_jobs))

      fold_results = Parallel(n_jobs=outer_n_jobs, prefer='threads')(
        delayed(evaluate_single_topk_fold)(
          fold_k, feat1, feat2, folds1, folds2, topk_idx_per_fold[fold_k],
          sp_mask1, sp_mask2, seed=args.seed, inner_n_jobs=inner_n_jobs
        )
        for fold_k in range(args.n_folds)
      )

      fold_results = sorted([r for r in fold_results if r is not None], key=lambda x: x['k'])

      fold_tr_acc, fold_tr_bal, fold_tr_f1 = [], [], []
      fold_val_acc, fold_val_bal, fold_val_f1 = [], [], []
      fold_test_acc, fold_test_bal, fold_test_f1 = [], [], []
      fold_sp_acc, fold_sp_bal, fold_sp_f1 = [], [], []
      fold_best_c, fold_best_alpha = [], []
      models_dict = {}

      for r in fold_results:
        fold_k = r['k']
        models_dict[fold_k] = {
          'clf': r['clf'],
          'topk_idx': topk_idx_per_fold[fold_k],
          'topk_aas': topk_aas_per_fold[fold_k],
          'best_C': r['best_C'],
          'best_alpha': r['best_alpha']
        }
        fold_best_c.append(r['best_C'])
        fold_best_alpha.append(r['best_alpha'])
        fold_tr_acc.append(r['tr_acc'])
        fold_tr_bal.append(r['tr_bal'])
        fold_tr_f1.append(r['tr_f1'])
        fold_val_acc.append(r['val_acc'])
        fold_val_bal.append(r['val_bal'])
        fold_val_f1.append(r['val_f1'])
        fold_test_acc.append(r['te_acc'])
        fold_test_bal.append(r['te_bal'])
        fold_test_f1.append(r['te_f1'])
        if r['sp_res'] is not None:
          fold_sp_acc.append(r['sp_res'][0])
          fold_sp_bal.append(r['sp_res'][1])
          fold_sp_f1.append(r['sp_res'][2])

      if args.dataset_mode == 'swissprot' or args.splits_dir is not None:
        joblib.dump(models_dict, model_file)

      mean_tr_acc, std_tr_acc = calc_mean_std(fold_tr_acc)
      mean_tr_bal, std_tr_bal = calc_mean_std(fold_tr_bal)
      mean_tr_f1, std_tr_f1 = calc_mean_std(fold_tr_f1)

      mean_val_acc, std_val_acc = calc_mean_std(fold_val_acc)
      mean_val_bal, std_val_bal = calc_mean_std(fold_val_bal)
      mean_val_f1, std_val_f1 = calc_mean_std(fold_val_f1)

      mean_te_acc, std_te_acc = calc_mean_std(fold_test_acc)
      mean_te_bal, std_te_bal = calc_mean_std(fold_test_bal)
      mean_te_f1, std_te_f1 = calc_mean_std(fold_test_f1)

      mean_sp_acc, std_sp_acc = calc_mean_std(fold_sp_acc)
      mean_sp_bal, std_sp_bal = calc_mean_std(fold_sp_bal)
      mean_sp_f1, std_sp_f1 = calc_mean_std(fold_sp_f1)

      c_folds_str = str([round(float(c), 5) for c in fold_best_c])
      alpha_folds_str = str([round(float(a), 5) for a in fold_best_alpha])
      test_bal_folds_str = str([round(float(s), 4) for s in fold_test_bal])
      topk_aas_str = str([topk_aas_per_fold[r['k']] for r in fold_results])

      print(f"  Top-{k_val} {args.metric.upper()} {feat_name} for {pair_name}: Bal Acc: {mean_te_bal:.4f} ± {std_te_bal:.4f} | Sp Bal Acc: {mean_sp_bal:.4f} ± {std_sp_bal:.4f}")

      existing_results = [
        r for r in existing_results
        if not (r['Pair'] == pair_name and r['Feature'] == feat_name and r['K'] == k_val)
      ]
      row_record = {
        'Pair': pair_name,
        'Feature': feat_name,
        'K': k_val,
        'Metric': args.metric,
        'Best_C_Folds': c_folds_str,
        'Best_Alpha_Folds': alpha_folds_str,
        'TopK_AAs_Folds': topk_aas_str,
        'Test_Balanced_Accuracy_Folds': test_bal_folds_str,
        'Train_Accuracy': mean_tr_acc,
        'Train_Accuracy_Std': std_tr_acc,
        'Train_Balanced_Accuracy': mean_tr_bal,
        'Train_Balanced_Accuracy_Std': std_tr_bal,
        'Train_Macro_F1': mean_tr_f1,
        'Train_Macro_F1_Std': std_tr_f1,
        'Val_Accuracy': mean_val_acc,
        'Val_Accuracy_Std': std_val_acc,
        'Val_Balanced_Accuracy': mean_val_bal,
        'Val_Balanced_Accuracy_Std': std_val_bal,
        'Val_Macro_F1': mean_val_f1,
        'Val_Macro_F1_Std': std_val_f1,
        'Test_Accuracy': mean_te_acc,
        'Test_Accuracy_Std': std_te_acc,
        'Test_Balanced_Accuracy': mean_te_bal,
        'Test_Balanced_Accuracy_Std': std_te_bal,
        'Test_Macro_F1': mean_te_f1,
        'Test_Macro_F1_Std': std_te_f1,
        'Species_Matched_Test_Accuracy': mean_sp_acc,
        'Species_Matched_Test_Accuracy_Std': std_sp_acc,
        'Species_Matched_Test_Balanced_Accuracy': mean_sp_bal,
        'Species_Matched_Test_Balanced_Accuracy_Std': std_sp_bal,
        'Species_Matched_Test_Macro_F1': mean_sp_f1,
        'Species_Matched_Test_Macro_F1_Std': std_sp_f1
      }
      existing_results.append(row_record)
      pd.DataFrame(existing_results).to_csv(results_file, index=False)

print(f"\nTop-K training complete. Results saved in {results_file}")
