import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import argparse
import pandas as pd
import numpy as np

from src.config import DATASET_DIR, RESULTS_DIR, get_all_pairs
from src.models.hmm import evaluate_hmm_fold

parser = argparse.ArgumentParser(description="Profile HMM baseline classification with cluster CV")
parser.add_argument('--pair', type=str, default=None, help='Specific pair to process (e.g. c3_nsat_vs_c4_nsat)')
parser.add_argument('--redo', action='store_true', help='Force recomputation')
parser.add_argument('--threads', type=int, default=16, help='Threads for Clustal Omega and HMMER')
parser.add_argument('--split-type', type=str, choices=['cluster', 'species'], default='species', help='Split strategy: species (strict disjoint organism holdout, default Protocol A) or cluster (legacy MMseqs2 80%%)')
parser.add_argument('--cv', action='store_true', default=True, help='Run 5-fold cross-validation')
parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility (default: 42)')
parser.add_argument('--results-file', type=str, default=None, help='Optional override path for output results CSV')
args = parser.parse_args()

os.makedirs(RESULTS_DIR, exist_ok=True)
default_results_file = f'{RESULTS_DIR}/results.csv' if args.split_type == 'species' else f'{RESULTS_DIR}/results_cluster_split_legacy.csv'
results_file = args.results_file if args.results_file is not None else default_results_file

pairs = get_all_pairs()
if args.pair:
  pairs = [p for p in pairs if f"{p[1]}_vs_{p[2]}" == args.pair]

def load_family_df(group, family):
  folds_p = f'{DATASET_DIR}/{group}/{family}_folds.csv'
  if os.path.exists(folds_p):
    df = pd.read_csv(folds_p)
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
  return df

for group, fam1, fam2 in pairs:
  pair_name = f"{fam1}_vs_{fam2}"
  
  if not args.redo and os.path.exists(results_file):
    try:
      curr_df = pd.read_csv(results_file)
      match = curr_df[(curr_df['Pair'] == pair_name) & (curr_df['Feature'] == 'profile_hmm')]
      if not match.empty:
        if args.cv and pd.notna(match.iloc[0].get('Test_Balanced_Accuracy_Std')):
          print(f"Skipping {pair_name} Profile HMM (already computed with CV)")
          continue
        elif not args.cv:
          print(f"Skipping {pair_name} Profile HMM (already computed)")
          continue
    except Exception:
      pass

  print(f"\nProcessing {pair_name} Profile HMM (CV={args.cv}, Split={args.split_type})...")
  
  if args.split_type == 'species':
    pair_csv = f'{DATASET_DIR}/species_splits/{pair_name}_folds.csv'
    if not os.path.exists(pair_csv):
      print(f"Skipping {pair_name} (species split CSV not found)")
      continue
    combined_df = pd.read_csv(pair_csv)
    df1 = combined_df[combined_df['Family'] == fam1].reset_index(drop=True)
    df2 = combined_df[combined_df['Family'] == fam2].reset_index(drop=True)
  else:
    df1 = load_family_df(group, fam1)
    df2 = load_family_df(group, fam2)
  
  folds_to_eval = [0, 1, 2, 3, 4] if args.cv else [0]
  fold_test_acc = []
  fold_test_bal = []
  fold_test_f1 = []
  
  fold_sp_acc = []
  fold_sp_bal = []
  fold_sp_f1 = []

  fold_tr_acc = []
  fold_tr_bal = []
  fold_tr_f1 = []
  fold_thetas = []
  fold_best_params = []
  
  for k in folds_to_eval:
    res = evaluate_hmm_fold(df1, df2, k, fam1, fam2, threads=args.threads, redo=args.redo, seed=args.seed)
    if res is not None:
      te_acc, te_bal, te_f1, sp_acc, sp_bal, sp_f1, tr_acc, tr_bal, tr_f1, best_params = res
      fold_test_acc.append(te_acc)
      fold_test_bal.append(te_bal)
      fold_test_f1.append(te_f1)
      fold_tr_acc.append(tr_acc)
      fold_tr_bal.append(tr_bal)
      fold_tr_f1.append(tr_f1)
      fold_thetas.append(round(float(best_params['theta']), 2))
      fold_best_params.append(best_params)

      print(f"  Fold {k}: Best params (stype={best_params['score_type']}, gamma={best_params['gamma']}, theta={best_params['theta']:.2f}) | Train Bal: {tr_bal:.4f} | Test Bal: {te_bal:.4f}")

      if pd.notna(sp_bal):
        fold_sp_acc.append(sp_acc)
        fold_sp_bal.append(sp_bal)
        fold_sp_f1.append(sp_f1)
        
  def calc_mean_std(arr):
    if len(arr) == 0:
      return np.nan, np.nan
    m = float(np.mean(arr))
    s = float(np.std(arr)) if len(arr) > 1 else 0.0
    return m, s

  mean_te_acc, std_te_acc = calc_mean_std(fold_test_acc)
  mean_te_bal, std_te_bal = calc_mean_std(fold_test_bal)
  mean_te_f1, std_te_f1 = calc_mean_std(fold_test_f1)

  mean_tr_acc, std_tr_acc = calc_mean_std(fold_tr_acc)
  mean_tr_bal, std_tr_bal = calc_mean_std(fold_tr_bal)
  mean_tr_f1, std_tr_f1 = calc_mean_std(fold_tr_f1)

  mean_sp_acc, std_sp_acc = calc_mean_std(fold_sp_acc)
  mean_sp_bal, std_sp_bal = calc_mean_std(fold_sp_bal)
  mean_sp_f1, std_sp_f1 = calc_mean_std(fold_sp_f1)

  mean_theta, _ = calc_mean_std(fold_thetas)

  print(f"  Profile HMM Train Bal Acc: {mean_tr_bal:.4f} ± {std_tr_bal:.4f}")
  print(f"  Profile HMM Test Acc: {mean_te_acc:.4f} ± {std_te_acc:.4f} | Bal Acc: {mean_te_bal:.4f} ± {std_te_bal:.4f} | Macro F1: {mean_te_f1:.4f} ± {std_te_f1:.4f}")
  print(f"  Species-Matched Test Bal Acc: {mean_sp_bal:.4f} ± {std_sp_bal:.4f}")
  
  test_bal_folds_str = str([round(float(s), 4) for s in fold_test_bal])
  
  pair_row = {
    'Pair': pair_name,
    'Feature': 'profile_hmm',
    'Best_Alpha': mean_theta,
    'Best_Alpha_Folds': str(fold_thetas),
    'Test_Balanced_Accuracy_Folds': test_bal_folds_str,
    'Train_Accuracy': mean_tr_acc,
    'Train_Accuracy_Std': std_tr_acc,
    'Train_Balanced_Accuracy': mean_tr_bal,
    'Train_Balanced_Accuracy_Std': std_tr_bal,
    'Train_Macro_F1': mean_tr_f1,
    'Train_Macro_F1_Std': std_tr_f1,
    'Val_Accuracy': mean_tr_acc,
    'Val_Accuracy_Std': std_tr_acc,
    'Val_Balanced_Accuracy': mean_tr_bal,
    'Val_Balanced_Accuracy_Std': std_tr_bal,
    'Val_Macro_F1': mean_tr_f1,
    'Val_Macro_F1_Std': std_tr_f1,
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
  
  if os.path.exists(results_file):
    res_df = pd.read_csv(results_file)
    res_df = res_df[~((res_df['Pair'] == pair_name) & (res_df['Feature'] == 'profile_hmm'))]
    res_df = pd.concat([res_df, pd.DataFrame([pair_row])], ignore_index=True)
    res_df.to_csv(results_file, index=False)
  else:
    pd.DataFrame([pair_row]).to_csv(results_file, index=False)

print("\nProfile HMM processing complete.")
