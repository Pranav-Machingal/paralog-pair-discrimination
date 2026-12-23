import os
import sys
# Set thread limits before loading NumPy/BLAS/OpenMP to avoid thread contention
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import argparse
import time
import joblib
from joblib import Parallel, delayed
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from src.config import (
  DATASET_DIR, RESULTS_DIR, SWISSPROT_SPLITS_DIR, SWISSPROT_SPECIES_SPLITS_DIR,
  MODELS_SWISSPROT_DIR, MODELS_HMM_SWISSPROT_DIR,
  MODELS_SWISSPROT_SPECIES_DIR, MODELS_HMM_SWISSPROT_SPECIES_DIR,
  HMM_TEMP_DIR, get_all_pairs
)
from src.features import FEATURE_FUNCS
from src.models.svm import train_linear_svm_grid_search, is_cuml_available, resolve_device_for_feature
from src.models.hmm import evaluate_hmm_split

parser = argparse.ArgumentParser(description="Train and evaluate models on Swiss-Prot-only splits")
parser.add_argument('--pair', type=str, default=None, help='Specific pair to process (e.g. c3_nsat_vs_c4_nsat)')
parser.add_argument('--features', nargs='+', default=None, help='Features to evaluate (profile_hmm, aac, 2oaac, 3oaac, dpc, tpc)')
parser.add_argument('--split-type', type=str, choices=['species', 'sequence'], default='species', help='Split type: species (5-fold strict species-disjoint splits, Protocol A, default) or sequence')
parser.add_argument('--n-splits', type=int, default=5, help='Number of cross-validation folds (default: 5)')
parser.add_argument('--redo', action='store_true', help='Force recomputation even if already present')
parser.add_argument('--gpu', action='store_true', help='Use GPU cuML LinearSVC if available (default: False, use CPU LIBLINEAR)')
parser.add_argument('--device', type=str, choices=['auto', 'cpu', 'gpu'], default=None,
                    help='Execution device: auto (adaptive 2D: CPU for D<4000 or N<gpu-min-n, GPU for D>=4000 and N>=gpu-min-n), cpu, or gpu. (default: auto if --gpu passed, else cpu)')
parser.add_argument('--gpu-min-n', type=int, default=2500,
                    help='Minimum sample size N to dispatch D>=4000 features to GPU in auto mode (default: 2500)')
parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility (default: 42)')
parser.add_argument('--threads', type=int, default=8, help='Threads for HMMER and Clustal Omega (default: 8)')
parser.add_argument('--outer-n-jobs', type=int, default=None, help='Outer parallel jobs for SVM splits (default: min(n_splits, cpu_count))')
parser.add_argument('--inner-n-jobs', type=int, default=None, help='Inner parallel jobs for SVM grid search')
args = parser.parse_args()

np.random.seed(args.seed)

if args.device is not None:
  device_mode = args.device
elif args.gpu:
  device_mode = 'auto'
else:
  device_mode = 'cpu'

results_file = os.path.join(RESULTS_DIR, 'results_swissprot_only.csv')
svm_dir_base = MODELS_SWISSPROT_DIR
hmm_dir_base = MODELS_HMM_SWISSPROT_DIR
n_eval_splits = args.n_splits

os.makedirs(svm_dir_base, exist_ok=True)
os.makedirs(hmm_dir_base, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

DEFAULT_FEATURES = ['profile_hmm', 'aac', '2oaac', '3oaac', 'dpc', 'tpc']

# Normalize feature names (handle 'hmm' as alias for 'profile_hmm')
requested_features = []
if args.features is None:
  requested_features = list(DEFAULT_FEATURES)
else:
  for f in args.features:
    f_norm = 'profile_hmm' if f in ('hmm', 'profile_hmm') else f
    if f_norm not in requested_features:
      requested_features.append(f_norm)

cpu_count = os.cpu_count() or 4
outer_n_jobs = args.outer_n_jobs if args.outer_n_jobs is not None else min(n_eval_splits, cpu_count)
inner_n_jobs = args.inner_n_jobs if args.inner_n_jobs is not None else max(1, min(4, cpu_count // outer_n_jobs))

existing_results = []
computed_tasks = set()

if os.path.exists(results_file):
  try:
    df_existing = pd.read_csv(results_file)
    existing_results = df_existing.to_dict('records')
    for row in existing_results:
      if pd.notna(row.get('Test_Balanced_Accuracy_Std')):
        computed_tasks.add((row['Pair'], row['Feature']))
  except pd.errors.EmptyDataError:
    pass

pairs = get_all_pairs()
if args.pair:
  pairs = [p for p in pairs if f"{p[1]}_vs_{p[2]}" == args.pair]

def calc_mean_std(arr):
  valid = [x for x in arr if pd.notna(x)]
  if len(valid) == 0:
    return np.nan, np.nan
  m = float(np.mean(valid))
  s = float(np.std(valid)) if len(valid) > 1 else 0.0
  return m, s

def evaluate_single_svm_split(
  s, X_all, y_all, sp_df, fam1, fam2, feat_name, seed, inner_jobs, use_gpu=False, split_type='species'
):
  if 'Fold' in sp_df.columns:
    train_idx = np.where(sp_df['Fold'] != s)[0]
    test_idx = np.where(sp_df['Fold'] == s)[0]
  else:
    split_col = f"Split_{s}"
    train_idx = np.where(sp_df[split_col] == 'train')[0]
    test_idx = np.where(sp_df[split_col] == 'test')[0]

  if len(test_idx) == 0 or len(train_idx) == 0:
    return None

  X_tr, y_tr = X_all[train_idx], y_all[train_idx]
  X_te, y_te = X_all[test_idx], y_all[test_idx]

  t_start = time.time()
  best_clf, best_C, best_alpha, val_acc, val_bal, val_f1 = train_linear_svm_grid_search(
    X_tr, y_tr, use_gpu=use_gpu, random_state=seed + s, n_jobs=inner_jobs
  )
  elapsed = time.time() - t_start

  y_tr_pred = best_clf.predict(X_tr)
  y_te_pred = best_clf.predict(X_te)

  tr_acc = accuracy_score(y_tr, y_tr_pred)
  tr_bal = balanced_accuracy_score(y_tr, y_tr_pred)
  tr_f1 = f1_score(y_tr, y_tr_pred, average='macro')

  te_acc = accuracy_score(y_te, y_te_pred)
  te_bal = balanced_accuracy_score(y_te, y_te_pred)
  te_f1 = f1_score(y_te, y_te_pred, average='macro')

  # Species-matched test subset if applicable
  df_train = sp_df.iloc[train_idx]
  df_test = sp_df.iloc[test_idx]
  sp1 = set(sp_df[sp_df['Family'] == fam1]['Species']) - {'Unknown'}
  sp2 = set(sp_df[sp_df['Family'] == fam2]['Species']) - {'Unknown'}
  shared_sp = sp1.intersection(sp2)

  sp_mask1 = (df_test['Family'] == fam1) & df_test['Species'].isin(shared_sp)
  sp_mask2 = (df_test['Family'] == fam2) & df_test['Species'].isin(shared_sp)

  if sp_mask1.sum() > 0 and sp_mask2.sum() > 0:
    sp_test_idx = np.where(sp_mask1 | sp_mask2)[0]
    y_sp_test = y_te[sp_test_idx]
    y_sp_pred = y_te_pred[sp_test_idx]
    sp_acc = accuracy_score(y_sp_test, y_sp_pred)
    sp_bal = balanced_accuracy_score(y_sp_test, y_sp_pred)
    sp_f1 = f1_score(y_sp_test, y_sp_pred, average='macro')
  else:
    sp_acc, sp_bal, sp_f1 = np.nan, np.nan, np.nan

  return {
    'split': s,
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
    'sp_acc': sp_acc,
    'sp_bal': sp_bal,
    'sp_f1': sp_f1,
    'elapsed': elapsed
  }

print(f"============================================================")
print(f"Swiss-Prot Benchmark: {len(pairs)} pairs, {n_eval_splits} splits (split_type={args.split_type})")
print(f"Features: {requested_features}")
print(f"Device Mode: {device_mode} (GPU min N: {args.gpu_min_n})")
print(f"SVM Jobs: {outer_n_jobs} outer splits x {inner_n_jobs} inner CV jobs")
print(f"Results File: {results_file}")
print(f"============================================================\n")

for group, fam1, fam2 in pairs:
  pair_name = f"{fam1}_vs_{fam2}"
  splits_csv = f"{SWISSPROT_SPLITS_DIR}/{pair_name}_folds.csv"
  if not os.path.exists(splits_csv):
    splits_csv = f"{SWISSPROT_SPECIES_SPLITS_DIR}/{pair_name}_folds.csv"

  if not os.path.exists(splits_csv):
    print(f"Skipping {pair_name}: splits CSV not found ({splits_csv})")
    continue

  sp_df = pd.read_csv(splits_csv)
  sp_df = sp_df.dropna(subset=['Sequence']).reset_index(drop=True)

  pair_svm_dir = os.path.join(svm_dir_base, pair_name)
  pair_hmm_dir = os.path.join(hmm_dir_base, pair_name)
  os.makedirs(pair_svm_dir, exist_ok=True)
  os.makedirs(pair_hmm_dir, exist_ok=True)

  print(f"\n>>> Processing Pair: {pair_name} (Total Swiss-Prot sequences: {len(sp_df)}, Splits={args.split_type}, N_splits={n_eval_splits})")

  # -------------------------------------------------------------
  # Feature 1: Profile HMM
  # -------------------------------------------------------------
  if 'profile_hmm' in requested_features:
    hmm_done = not args.redo and (pair_name, 'profile_hmm') in computed_tasks
    if hmm_done:
      print(f"  Profile HMM: already evaluated, skipping (--redo to force)")
    else:
      print(f"  Training Profile HMM across {n_eval_splits} splits (threads={args.threads})...")
      t_hmm_start = time.time()
      hmm_tr_acc, hmm_tr_bal, hmm_tr_f1 = [], [], []
      hmm_te_acc, hmm_te_bal, hmm_te_f1 = [], [], []
      hmm_sp_acc, hmm_sp_bal, hmm_sp_f1 = [], [], []
      hmm_thetas = []

      for s in range(n_eval_splits):
        if 'Fold' in sp_df.columns:
          tr_mask = (sp_df['Fold'] != s)
          te_mask = (sp_df['Fold'] == s)
        else:
          split_col = f"Split_{s}"
          tr_mask = (sp_df[split_col] == 'train')
          te_mask = (sp_df[split_col] == 'test')

        df_train1 = sp_df[tr_mask & (sp_df['Family'] == fam1)].reset_index(drop=True)
        df_train2 = sp_df[tr_mask & (sp_df['Family'] == fam2)].reset_index(drop=True)
        df_test1 = sp_df[te_mask & (sp_df['Family'] == fam1)].reset_index(drop=True)
        df_test2 = sp_df[te_mask & (sp_df['Family'] == fam2)].reset_index(drop=True)

        temp_split_dir = os.path.join(HMM_TEMP_DIR, f"sp_{pair_name}_s{s}")
        res = evaluate_hmm_split(
          df_train1, df_train2, df_test1, df_test2,
          split_idx=s, fam1=fam1, fam2=fam2,
          out_dir=pair_hmm_dir, temp_dir=temp_split_dir,
          threads=args.threads, redo=args.redo, seed=args.seed + s
        )

        if res is not None:
          te_acc, te_bal, te_f1, sp_acc, sp_bal, sp_f1, tr_acc, tr_bal, tr_f1, best_params = res
          hmm_te_acc.append(te_acc)
          hmm_te_bal.append(te_bal)
          hmm_te_f1.append(te_f1)
          hmm_tr_acc.append(tr_acc)
          hmm_tr_bal.append(tr_bal)
          hmm_tr_f1.append(tr_f1)
          if pd.notna(sp_bal):
            hmm_sp_acc.append(sp_acc)
            hmm_sp_bal.append(sp_bal)
            hmm_sp_f1.append(sp_f1)
          hmm_thetas.append(round(float(best_params['theta']), 2))
          print(f"    Split {s+1}/{n_eval_splits}: stype={best_params['score_type']}, gamma={best_params['gamma']}, theta={best_params['theta']:.2f} | Train Bal: {tr_bal:.4f} | Test Bal: {te_bal:.4f}")

      m_te_acc, s_te_acc = calc_mean_std(hmm_te_acc)
      m_te_bal, s_te_bal = calc_mean_std(hmm_te_bal)
      m_te_f1, s_te_f1 = calc_mean_std(hmm_te_f1)

      m_tr_acc, s_tr_acc = calc_mean_std(hmm_tr_acc)
      m_tr_bal, s_tr_bal = calc_mean_std(hmm_tr_bal)
      m_tr_f1, s_tr_f1 = calc_mean_std(hmm_tr_f1)

      m_sp_acc, s_sp_acc = calc_mean_std(hmm_sp_acc)
      m_sp_bal, s_sp_bal = calc_mean_std(hmm_sp_bal)
      m_sp_f1, s_sp_f1 = calc_mean_std(hmm_sp_f1)

      m_theta, _ = calc_mean_std(hmm_thetas)
      elapsed_hmm = time.time() - t_hmm_start

      print(f"  Profile HMM Finished ({elapsed_hmm:.1f}s):")
      print(f"    Train Bal: {m_tr_bal:.4f} ± {s_tr_bal:.4f} | Test Bal: {m_te_bal:.4f} ± {s_te_bal:.4f} | Test Acc: {m_te_acc:.4f} ± {s_te_acc:.4f} | Test F1: {m_te_f1:.4f} ± {s_te_f1:.4f}")

      hmm_row = {
        'Pair': pair_name,
        'Feature': 'profile_hmm',
        'Best_C': np.nan,
        'Best_Alpha': m_theta,
        'Best_C_Folds': "",
        'Best_Alpha_Folds': str(hmm_thetas),
        'Test_Balanced_Accuracy_Folds': str([round(float(s), 4) for s in hmm_te_bal]),

        'Train_Accuracy': m_tr_acc,
        'Train_Accuracy_Std': s_tr_acc,
        'Train_Balanced_Accuracy': m_tr_bal,
        'Train_Balanced_Accuracy_Std': s_tr_bal,
        'Train_Macro_F1': m_tr_f1,
        'Train_Macro_F1_Std': s_tr_f1,

        'Val_Accuracy': m_tr_acc,
        'Val_Accuracy_Std': s_tr_acc,
        'Val_Balanced_Accuracy': m_tr_bal,
        'Val_Balanced_Accuracy_Std': s_tr_bal,
        'Val_Macro_F1': m_tr_f1,
        'Val_Macro_F1_Std': s_tr_f1,

        'Test_Accuracy': m_te_acc,
        'Test_Accuracy_Std': s_te_acc,
        'Test_Balanced_Accuracy': m_te_bal,
        'Test_Balanced_Accuracy_Std': s_te_bal,
        'Test_Macro_F1': m_te_f1,
        'Test_Macro_F1_Std': s_te_f1,

        'Species_Matched_Test_Accuracy': m_sp_acc,
        'Species_Matched_Test_Accuracy_Std': s_sp_acc,
        'Species_Matched_Test_Balanced_Accuracy': m_sp_bal,
        'Species_Matched_Test_Balanced_Accuracy_Std': s_sp_bal,
        'Species_Matched_Test_Macro_F1': m_sp_f1,
        'Species_Matched_Test_Macro_F1_Std': s_sp_f1
      }

      existing_results = [r for r in existing_results if not (r['Pair'] == pair_name and r['Feature'] == 'profile_hmm')]
      existing_results.append(hmm_row)
      pd.DataFrame(existing_results).to_csv(results_file, index=False)
      computed_tasks.add((pair_name, 'profile_hmm'))

  # -------------------------------------------------------------
  # Features 2-6: Linear SVMs (AAC, 2-OAAC, 3-OAAC, DPC, TPC)
  # -------------------------------------------------------------
  svm_features = [f for f in requested_features if f != 'profile_hmm']

  for feat_name in svm_features:
    svm_done = not args.redo and (pair_name, feat_name) in computed_tasks
    model_file = os.path.join(pair_svm_dir, f"{feat_name}.pkl")
    if svm_done and os.path.exists(model_file):
      print(f"  {feat_name.upper()}: already evaluated, skipping (--redo to force)")
      continue

    print(f"  Extracting {feat_name.upper()} features for {len(sp_df)} Swiss-Prot sequences...")
    feat_func = FEATURE_FUNCS[feat_name]
    X_all = np.array([feat_func(seq) for seq in sp_df['Sequence']], dtype=np.float32)
    y_all = (sp_df['Family'] == fam2).astype(int).to_numpy()

    feat_dim = X_all.shape[1]
    n_samples = X_all.shape[0]

    use_gpu_for_feat = resolve_device_for_feature(
      device_mode=device_mode,
      feat_dim=feat_dim,
      n_samples=n_samples,
      gpu_min_n=args.gpu_min_n
    )

    gpu_tag = " [cuML GPU]" if use_gpu_for_feat else " [sklearn CPU]"
    effective_outer_n_jobs = min(n_eval_splits, 2) if use_gpu_for_feat else outer_n_jobs
    effective_inner_n_jobs = 1 if use_gpu_for_feat else inner_n_jobs

    print(f"  Training {feat_name.upper()}{gpu_tag} across {n_eval_splits} splits (outer_jobs={effective_outer_n_jobs}, inner_jobs={effective_inner_n_jobs})...")
    t_svm_start = time.time()

    fold_results = Parallel(n_jobs=effective_outer_n_jobs, prefer='threads')(
      delayed(evaluate_single_svm_split)(
        s, X_all, y_all, sp_df, fam1, fam2, feat_name, args.seed, effective_inner_n_jobs,
        use_gpu=use_gpu_for_feat, split_type=args.split_type
      )
      for s in range(n_eval_splits)
    )

    fold_results = sorted([r for r in fold_results if r is not None], key=lambda x: x['split'])

    split_c, split_alpha = [], []
    split_tr_acc, split_tr_bal, split_tr_f1 = [], [], []
    split_val_acc, split_val_bal, split_val_f1 = [], [], []
    split_te_acc, split_te_bal, split_te_f1 = [], [], []
    split_sp_acc, split_sp_bal, split_sp_f1 = [], [], []

    best_clf_split0 = None
    all_models_dict = {}

    for r in fold_results:
      s = r['split']
      split_c.append(r['best_C'])
      split_alpha.append(r['best_alpha'])
      split_tr_acc.append(r['tr_acc'])
      split_tr_bal.append(r['tr_bal'])
      split_tr_f1.append(r['tr_f1'])
      split_val_acc.append(r['val_acc'])
      split_val_bal.append(r['val_bal'])
      split_val_f1.append(r['val_f1'])
      split_te_acc.append(r['te_acc'])
      split_te_bal.append(r['te_bal'])
      split_te_f1.append(r['te_f1'])
      if pd.notna(r['sp_bal']):
        split_sp_acc.append(r['sp_acc'])
        split_sp_bal.append(r['sp_bal'])
        split_sp_f1.append(r['sp_f1'])

      all_models_dict[s] = r['clf']
      if s == 0:
        best_clf_split0 = r['clf']

      print(f"    Split {s+1}/{n_eval_splits}: C={r['best_C']:.4g}, alpha={r['best_alpha']:.2f} | Val Bal: {r['val_bal']:.4f} | Test Bal: {r['te_bal']:.4f} ({r['elapsed']:.1f}s)")

    # Save trained classifiers
    if best_clf_split0 is not None:
      joblib.dump(best_clf_split0, model_file)
    all_models_file = os.path.join(pair_svm_dir, f"{feat_name}_all_splits.pkl")
    joblib.dump(all_models_dict, all_models_file)

    m_tr_acc, s_tr_acc = calc_mean_std(split_tr_acc)
    m_tr_bal, s_tr_bal = calc_mean_std(split_tr_bal)
    m_tr_f1, s_tr_f1 = calc_mean_std(split_tr_f1)

    m_val_acc, s_val_acc = calc_mean_std(split_val_acc)
    m_val_bal, s_val_bal = calc_mean_std(split_val_bal)
    m_val_f1, s_val_f1 = calc_mean_std(split_val_f1)

    m_te_acc, s_te_acc = calc_mean_std(split_te_acc)
    m_te_bal, s_te_bal = calc_mean_std(split_te_bal)
    m_te_f1, s_te_f1 = calc_mean_std(split_te_f1)

    m_sp_acc, s_sp_acc = calc_mean_std(split_sp_acc)
    m_sp_bal, s_sp_bal = calc_mean_std(split_sp_bal)
    m_sp_f1, s_sp_f1 = calc_mean_std(split_sp_f1)

    elapsed_svm = time.time() - t_svm_start
    print(f"  {feat_name.upper()} Finished ({elapsed_svm:.1f}s):")
    print(f"    Val Bal: {m_val_bal:.4f} ± {s_val_bal:.4f} | Test Bal: {m_te_bal:.4f} ± {s_te_bal:.4f} | Test Acc: {m_te_acc:.4f} ± {s_te_acc:.4f} | Test F1: {m_te_f1:.4f} ± {s_te_f1:.4f}")

    c_folds_str = str([round(float(c), 5) for c in split_c])
    alpha_folds_str = str([round(float(a), 5) for a in split_alpha])
    test_bal_folds_str = str([round(float(s), 4) for s in split_te_bal])

    best_c_split0 = split_c[0] if len(split_c) > 0 else np.nan
    best_alpha_split0 = split_alpha[0] if len(split_alpha) > 0 else np.nan

    svm_row = {
      'Pair': pair_name,
      'Feature': feat_name,
      'Best_C': best_c_split0,
      'Best_Alpha': best_alpha_split0,
      'Best_C_Folds': c_folds_str,
      'Best_Alpha_Folds': alpha_folds_str,
      'Test_Balanced_Accuracy_Folds': test_bal_folds_str,

      'Train_Accuracy': m_tr_acc,
      'Train_Accuracy_Std': s_tr_acc,
      'Train_Balanced_Accuracy': m_tr_bal,
      'Train_Balanced_Accuracy_Std': s_tr_bal,
      'Train_Macro_F1': m_tr_f1,
      'Train_Macro_F1_Std': s_tr_f1,

      'Val_Accuracy': m_val_acc,
      'Val_Accuracy_Std': s_val_acc,
      'Val_Balanced_Accuracy': m_val_bal,
      'Val_Balanced_Accuracy_Std': s_val_bal,
      'Val_Macro_F1': m_val_f1,
      'Val_Macro_F1_Std': s_val_f1,

      'Test_Accuracy': m_te_acc,
      'Test_Accuracy_Std': s_te_acc,
      'Test_Balanced_Accuracy': m_te_bal,
      'Test_Balanced_Accuracy_Std': s_te_bal,
      'Test_Macro_F1': m_te_f1,
      'Test_Macro_F1_Std': s_te_f1,

      'Species_Matched_Test_Accuracy': m_sp_acc,
      'Species_Matched_Test_Accuracy_Std': s_sp_acc,
      'Species_Matched_Test_Balanced_Accuracy': m_sp_bal,
      'Species_Matched_Test_Balanced_Accuracy_Std': s_sp_bal,
      'Species_Matched_Test_Macro_F1': m_sp_f1,
      'Species_Matched_Test_Macro_F1_Std': s_sp_f1
    }

    existing_results = [r for r in existing_results if not (r['Pair'] == pair_name and r['Feature'] == feat_name)]
    existing_results.append(svm_row)
    pd.DataFrame(existing_results).to_csv(results_file, index=False)
    computed_tasks.add((pair_name, feat_name))

    del X_all

print(f"\n============================================================")
print(f"All Swiss-Prot training and evaluation complete!")
print(f"Results saved in: {results_file}")
print(f"SVM Models saved in: {svm_dir_base}/")
print(f"HMM Models saved in: {hmm_dir_base}/")
print(f"============================================================")
