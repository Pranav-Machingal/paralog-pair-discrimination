import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import argparse
import time
import joblib
from joblib import Parallel, delayed
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from src.config import DATASET_DIR, RESULTS_DIR, MODELS_DIR, get_all_pairs
from src.features import FEATURE_FUNCS
from src.models.svm import train_linear_svm_grid_search, is_cuml_available, resolve_device_for_feature

parser = argparse.ArgumentParser(description="Train SVM classifiers with coarse-to-fine (C, alpha) grid search")
parser.add_argument('--redo', action='store_true', help='Redo all training even if already computed')
parser.add_argument('--pair', type=str, default=None, help='Specific pair to process (e.g. c3_nsat_vs_c4_nsat)')
parser.add_argument('--features', nargs='+', default=None, help='Features to train on (e.g. aac 2oaac 3oaac)')
parser.add_argument('--gpu', action='store_true', help='Use GPU cuML LinearSVC if available (default: False, use CPU LIBLINEAR)')
parser.add_argument('--device', type=str, choices=['auto', 'cpu', 'gpu'], default=None,
                    help='Execution device: auto (adaptive 2D dispatch), cpu, or gpu. (default: auto if --gpu passed, else cpu)')
parser.add_argument('--gpu-min-n', type=int, default=2500,
                    help='Minimum sample size N to dispatch D>=4000 features to GPU in auto mode (default: 2500)')
parser.add_argument('--split-type', type=str, choices=['cluster', 'species'], default='species', help='Split strategy: species (strict disjoint organism holdout, default Protocol A) or cluster (legacy MMseqs2 80%%)')
parser.add_argument('--cv', action='store_true', default=True, help='Run 5-fold cross-validation (default: True)')
parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility (default: 42)')
parser.add_argument('--results-file', type=str, default=None, help='Optional override path for output results CSV')
parser.add_argument('--splits-dir', type=str, default=None, help='Optional override directory containing {pair}_folds.csv files')
parser.add_argument('--models-dir', type=str, default=None, help='Optional override directory to save trained models')
parser.add_argument('--outer-n-jobs', type=int, default=None, help='Optional cap on concurrent outer CV folds')
args = parser.parse_args()

np.random.seed(args.seed)

models_base_dir = args.models_dir if args.models_dir is not None else MODELS_DIR
os.makedirs(models_base_dir, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
default_results_file = f'{RESULTS_DIR}/results.csv' if args.split_type == 'species' else f'{RESULTS_DIR}/results_cluster_split_legacy.csv'
results_file = args.results_file if args.results_file is not None else default_results_file
os.makedirs(os.path.dirname(os.path.abspath(results_file)), exist_ok=True)

existing_results = []
computed_tasks = set()

if os.path.exists(results_file):
  try:
    df_existing = pd.read_csv(results_file)
    existing_results = df_existing.to_dict('records')
    for row in existing_results:
      if args.cv:
        if pd.notna(row.get('Test_Balanced_Accuracy_Std')):
          computed_tasks.add((row['Pair'], row['Feature']))
      else:
        computed_tasks.add((row['Pair'], row['Feature']))
  except pd.errors.EmptyDataError:
    pass

active_features = {k: v for k, v in FEATURE_FUNCS.items() if (args.features is None or k in args.features)}
pairs = get_all_pairs()
if args.pair:
  pairs = [p for p in pairs if f"{p[1]}_vs_{p[2]}" == args.pair]

def load_family_data(group, family):
  folds_path = f'{DATASET_DIR}/{group}/{family}_folds.csv'
  if os.path.exists(folds_path):
    df = pd.read_csv(folds_path)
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
    
  features = {}
  for feat_name, func in active_features.items():
    feat_list = [func(seq) for seq in df['Sequence']]
    features[feat_name] = np.array(feat_list)
    
  return df, features

def evaluate_single_svm_fold(
  k, feat1_arr, feat2_arr, folds1, folds2, sp_mask1, sp_mask2,
  use_gpu=False, seed=42, inner_n_jobs=4
):
  train_idx1 = np.where(folds1 != k)[0]
  train_idx2 = np.where(folds2 != k)[0]
  test_idx1 = np.where(folds1 == k)[0]
  test_idx2 = np.where(folds2 == k)[0]
  
  if len(test_idx1) == 0 or len(test_idx2) == 0:
    return None
    
  X_train_1 = feat1_arr[train_idx1]
  X_train_2 = feat2_arr[train_idx2]
  X_train = np.vstack([X_train_1, X_train_2])
  y_train = np.concatenate([np.zeros(len(X_train_1)), np.ones(len(X_train_2))])
  
  X_test_1 = feat1_arr[test_idx1]
  X_test_2 = feat2_arr[test_idx2]
  X_test = np.vstack([X_test_1, X_test_2])
  y_test = np.concatenate([np.zeros(len(X_test_1)), np.ones(len(X_test_2))])
  
  # 2-Stage coarse-to-fine (C, alpha) grid search
  t_fold = time.time()
  best_clf, best_C, best_alpha, val_acc, val_bal, val_f1 = train_linear_svm_grid_search(
    X_train, y_train, use_gpu=use_gpu, random_state=seed, n_jobs=inner_n_jobs
  )
  fold_elapsed = time.time() - t_fold
  print(f"    [live] Fold {k+1}/5 done: best C={best_C:.4g}, alpha={best_alpha:.2f} | Val AM: {val_bal:.4f} ({fold_elapsed:.1f}s)", flush=True)
  
  y_train_pred = best_clf.predict(X_train)
  y_test_pred = best_clf.predict(X_test)
  test_global_idx = np.concatenate([test_idx1, test_idx2])
  
  tr_acc = accuracy_score(y_train, y_train_pred)
  tr_bal = balanced_accuracy_score(y_train, y_train_pred)
  tr_f1 = f1_score(y_train, y_train_pred, average='macro')
  
  te_acc = accuracy_score(y_test, y_test_pred)
  te_bal = balanced_accuracy_score(y_test, y_test_pred)
  te_f1 = f1_score(y_test, y_test_pred, average='macro')
  
  sp_res = None
  sp_test_idx1 = np.where((folds1 == k) & sp_mask1)[0]
  sp_test_idx2 = np.where((folds2 == k) & sp_mask2)[0]
  if len(sp_test_idx1) > 0 and len(sp_test_idx2) > 0:
    X_sp_test_1 = feat1_arr[sp_test_idx1]
    X_sp_test_2 = feat2_arr[sp_test_idx2]
    X_sp_test = np.vstack([X_sp_test_1, X_sp_test_2])
    y_sp_test = np.concatenate([np.zeros(len(X_sp_test_1)), np.ones(len(X_sp_test_2))])
    y_sp_pred = best_clf.predict(X_sp_test)
    sp_res = (
      accuracy_score(y_sp_test, y_sp_pred),
      balanced_accuracy_score(y_sp_test, y_sp_pred),
      f1_score(y_sp_test, y_sp_pred, average='macro')
    )
    
  return {
    'k': k,
    'clf': best_clf,
    'best_C': best_C,
    'best_alpha': best_alpha,
    'val_acc': val_acc,
    'val_bal': val_bal,
    'val_f1': val_f1,
    'tr_acc': tr_acc,
    'tr_bal': tr_bal,
    'tr_f1': tr_f1,
    'te_acc': te_acc,
    'te_bal': te_bal,
    'te_f1': te_f1,
    'sp_res': sp_res,
    'test_idx1': test_idx1,
    'test_idx2': test_idx2,
    'y_test': y_test,
    'y_test_pred': y_test_pred,
    'elapsed': fold_elapsed
  }

for group, fam1, fam2 in pairs:
  pair_name = f"{fam1}_vs_{fam2}"
  print(f"\nProcessing models for {pair_name} (CV={args.cv})...")
  pair_dir = f'{models_base_dir}/{pair_name}' if (args.splits_dir is not None or args.split_type == 'species') else f'{models_base_dir}/{pair_name}_cluster'
  os.makedirs(pair_dir, exist_ok=True)

  if args.splits_dir is not None:
    pair_csv = os.path.join(args.splits_dir, f'{pair_name}_folds.csv')
    if not os.path.exists(pair_csv):
      print(f"  Error: {pair_csv} not found.")
      continue
    combined_df = pd.read_csv(pair_csv).dropna(subset=['Sequence']).reset_index(drop=True)
    if 'Species' not in combined_df.columns:
      combined_df['Species'] = 'Unknown'
    df1 = combined_df[combined_df['Family'] == fam1].reset_index(drop=True)
    df2 = combined_df[combined_df['Family'] == fam2].reset_index(drop=True)
    feat1 = {}
    feat2 = {}
  elif args.split_type == 'species':
    pair_csv = f'{DATASET_DIR}/species_splits/{pair_name}_folds.csv'
    if not os.path.exists(pair_csv):
      print(f"  Error: {pair_csv} not found. Run scripts/create_species_splits.py first.")
      continue
    combined_df = pd.read_csv(pair_csv)
    df1 = combined_df[combined_df['Family'] == fam1].reset_index(drop=True)
    df2 = combined_df[combined_df['Family'] == fam2].reset_index(drop=True)
    feat1 = {}
    feat2 = {}
  else:
    df1, feat1 = load_family_data(group, fam1)
    df2, feat2 = load_family_data(group, fam2)
  
  sp1 = set(df1['Species']) - {'Unknown'}
  sp2 = set(df2['Species']) - {'Unknown'}
  shared_species = sp1.intersection(sp2)
  sp_mask1 = df1['Species'].isin(shared_species).to_numpy()
  sp_mask2 = df2['Species'].isin(shared_species).to_numpy()
  
  print(f"  Shared species between {fam1} and {fam2}: {len(shared_species)} ({sp_mask1.sum()} vs {sp_mask2.sum()} seqs)")
  
  folds_to_eval = [0, 1, 2, 3, 4] if args.cv else [0]
  
  for feat_name in active_features.keys():
    model_path = f'{pair_dir}/{feat_name}.pkl'
    
    if not args.redo and (pair_name, feat_name) in computed_tasks and os.path.exists(model_path):
      print(f"  Skipping {feat_name} (already trained)")
      continue

    if feat_name not in feat1:
      feat1[feat_name] = np.array([active_features[feat_name](s) for s in df1['Sequence']], dtype=np.float32)
      feat2[feat_name] = np.array([active_features[feat_name](s) for s in df2['Sequence']], dtype=np.float32)
      
    device_mode = args.device if args.device is not None else ('auto' if args.gpu else 'cpu')
    use_gpu_for_feat = resolve_device_for_feature(
      device_mode=device_mode,
      feat_dim=feat1[feat_name].shape[1],
      n_samples=len(df1) + len(df2),
      gpu_min_n=args.gpu_min_n
    )
    gpu_tag = " [cuML GPU]" if use_gpu_for_feat else " [sklearn CPU]"
    print(f"  Training {feat_name}{gpu_tag} with (C, alpha) coarse-to-fine search...")
    
    fold_train_acc = []
    fold_train_bal_acc = []
    fold_train_f1 = []
    
    fold_val_acc = []
    fold_val_bal_acc = []
    fold_val_f1 = []
    
    fold_test_acc = []
    fold_test_bal_acc = []
    fold_test_f1 = []
    
    fold_sp_acc = []
    fold_sp_bal_acc = []
    fold_sp_f1 = []
    
    fold_best_c = []
    fold_best_alpha = []
    
    best_c_fold0 = None
    best_alpha_fold0 = None
    best_clf_fold0 = None
    
    n_total = len(df1) + len(df2)
    feat_dim = feat1[feat_name].shape[1]
    if use_gpu_for_feat:
      # cuML LinearSVC is not thread-safe under joblib prefer='threads'; keep single GPU worker to prevent SIGSEGV
      outer_n_jobs = 1
      inner_n_jobs = 1
    elif feat_dim >= 4000 and n_total >= 8000:
      # High-dim + large-N prepares 5x float64 inner CV splits (~3.8GB/fold); cap outer folds to avoid OOM
      outer_n_jobs = 1
      inner_n_jobs = min(16, max(1, (os.cpu_count() or 32) // 2))
    else:
      outer_n_jobs = min(len(folds_to_eval), 5)
      inner_n_jobs = min(4, max(1, (os.cpu_count() or 32) // outer_n_jobs))
    if args.outer_n_jobs is not None:
      outer_n_jobs = min(outer_n_jobs, max(1, args.outer_n_jobs))
    
    folds1 = df1['Fold'].to_numpy()
    folds2 = df2['Fold'].to_numpy()
    
    fold_results = Parallel(n_jobs=outer_n_jobs, prefer='threads')(
      delayed(evaluate_single_svm_fold)(
        k, feat1[feat_name], feat2[feat_name], folds1, folds2,
        sp_mask1, sp_mask2, use_gpu=use_gpu_for_feat, seed=args.seed, inner_n_jobs=inner_n_jobs
      )
      for k in folds_to_eval
    )
    
    fold_results = sorted([r for r in fold_results if r is not None], key=lambda x: x['k'])
    
    for r in fold_results:
      k = r['k']
      print(f"    Fold {k+1}/5: best C={r['best_C']:.4g}, alpha={r['best_alpha']:.2f} (Val AM: {r['val_bal']:.4f}, elapsed: {r['elapsed']:.1f}s)")
      fold_best_c.append(r['best_C'])
      fold_best_alpha.append(r['best_alpha'])
      fold_val_acc.append(r['val_acc'])
      fold_val_bal_acc.append(r['val_bal'])
      fold_val_f1.append(r['val_f1'])
      fold_train_acc.append(r['tr_acc'])
      fold_train_bal_acc.append(r['tr_bal'])
      fold_train_f1.append(r['tr_f1'])
      fold_test_acc.append(r['te_acc'])
      fold_test_bal_acc.append(r['te_bal'])
      fold_test_f1.append(r['te_f1'])
      if r['sp_res'] is not None:
        fold_sp_acc.append(r['sp_res'][0])
        fold_sp_bal_acc.append(r['sp_res'][1])
        fold_sp_f1.append(r['sp_res'][2])
      if k == 0:
        best_c_fold0 = r['best_C']
        best_alpha_fold0 = r['best_alpha']
        best_clf_fold0 = r['clf']
        
    if best_clf_fold0 is not None:
      joblib.dump(best_clf_fold0, model_path)

    # Save per-sequence out-of-fold test predictions for nearest-train-identity stratification
    pred_dir = os.path.join(os.path.dirname(os.path.abspath(results_file)), 'test_preds')
    os.makedirs(pred_dir, exist_ok=True)
    pred_rows = []
    for r in fold_results:
      k = r['k']
      entries_k = np.concatenate([
        df1['Entry'].iloc[r['test_idx1']].to_numpy(),
        df2['Entry'].iloc[r['test_idx2']].to_numpy(),
      ])
      for e_id, yt, yp in zip(entries_k, r['y_test'], r['y_test_pred']):
        pred_rows.append({'Entry': e_id, 'Fold': int(k), 'y_true': int(yt), 'y_pred': int(yp)})
    if pred_rows:
      pd.DataFrame(pred_rows).to_csv(os.path.join(pred_dir, f'{pair_name}__{feat_name}.csv'), index=False)
      
    def calc_mean_std(arr):
      if len(arr) == 0:
        return np.nan, np.nan
      m = float(np.mean(arr))
      s = float(np.std(arr)) if len(arr) > 1 else 0.0
      return m, s

    mean_tr_acc, std_tr_acc = calc_mean_std(fold_train_acc)
    mean_tr_bal, std_tr_bal = calc_mean_std(fold_train_bal_acc)
    mean_tr_f1, std_tr_f1 = calc_mean_std(fold_train_f1)

    mean_val_acc, std_val_acc = calc_mean_std(fold_val_acc)
    mean_val_bal, std_val_bal = calc_mean_std(fold_val_bal_acc)
    mean_val_f1, std_val_f1 = calc_mean_std(fold_val_f1)

    mean_te_acc, std_te_acc = calc_mean_std(fold_test_acc)
    mean_te_bal, std_te_bal = calc_mean_std(fold_test_bal_acc)
    mean_te_f1, std_te_f1 = calc_mean_std(fold_test_f1)

    mean_sp_acc, std_sp_acc = calc_mean_std(fold_sp_acc)
    mean_sp_bal, std_sp_bal = calc_mean_std(fold_sp_bal_acc)
    mean_sp_f1, std_sp_f1 = calc_mean_std(fold_sp_f1)
    
    c_folds_str = str([round(float(c), 5) for c in fold_best_c])
    alpha_folds_str = str([round(float(a), 5) for a in fold_best_alpha])
    test_bal_folds_str = str([round(float(s), 4) for s in fold_test_bal_acc])
    
    print(f"    Test Acc: {mean_te_acc:.4f} ± {std_te_acc:.4f} | Test Bal Acc: {mean_te_bal:.4f} ± {std_te_bal:.4f} | Test Macro F1: {mean_te_f1:.4f} ± {std_te_f1:.4f}")
    print(f"    Species-Matched Test Bal Acc: {mean_sp_bal:.4f} ± {std_sp_bal:.4f}")
    print(f"    Best C across folds: {c_folds_str} | Best Alpha across folds: {alpha_folds_str}")
    
    existing_results = [r for r in existing_results if not (r['Pair'] == pair_name and r['Feature'] == feat_name)]
    existing_results.append({
      'Pair': pair_name,
      'Feature': feat_name,
      'Best_C': best_c_fold0,
      'Best_Alpha': best_alpha_fold0,
      'Best_C_Folds': c_folds_str,
      'Best_Alpha_Folds': alpha_folds_str,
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
    })
    
    pd.DataFrame(existing_results).to_csv(results_file, index=False)
    if feat_name in feat1:
      del feat1[feat_name]
    if feat_name in feat2:
      del feat2[feat_name]

print(f"\nFinished training and evaluation. Results saved in {results_file}")
