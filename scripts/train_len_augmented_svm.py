import os
import sys
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import argparse
import time
import warnings
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.config import BASE_DIR, get_all_pairs
from src.features import FEATURE_FUNCS
from src.models.svm import prepare_cv_splits

warnings.filterwarnings('ignore', category=ConvergenceWarning)

FEATURES = ['aac', 'dpc', '2oaac', 'tpc', '3oaac']
KERNELS = ['linear', 'rbf', 'poly2', 'poly3']
DEGREE_MAP = {'poly2': 2, 'poly3': 3}


def precompute_gram_pack(X_tr, X_va):
  G_tr = X_tr @ X_tr.T
  G_va = X_va @ X_tr.T
  sq_tr = np.einsum('ij,ij->i', X_tr, X_tr)
  sq_va = np.einsum('ij,ij->i', X_va, X_va)
  D2_tr = np.maximum(sq_tr[:, None] + sq_tr[None, :] - 2.0 * G_tr, 0.0)
  D2_va = np.maximum(sq_va[:, None] + sq_tr[None, :] - 2.0 * G_va, 0.0)
  var_all = float(X_tr.var())
  gamma_scale = 1.0 / max(X_tr.shape[1] * var_all, 1e-12)
  return G_tr, G_va, D2_tr, D2_va, gamma_scale


def build_kernel_matrix(kernel, G, D2, gamma, coef0=0.0):
  if kernel == 'linear':
    return G
  if kernel == 'rbf':
    return np.exp(-gamma * D2)
  deg = DEGREE_MAP[kernel]
  return (gamma * G + coef0) ** deg


def fit_predict_precomputed(K_tr, y_tr, K_ev, C, alpha, max_iter=20000, tol=1e-3, random_state=42):
  with warnings.catch_warnings():
    warnings.filterwarnings('ignore', category=ConvergenceWarning)
    clf = SVC(
      C=float(C),
      kernel='precomputed',
      class_weight={0: float(alpha), 1: float(1.0 - alpha)},
      tol=tol,
      max_iter=max_iter,
      cache_size=256,
      random_state=random_state,
    )
    clf.fit(K_tr, y_tr)
  return clf.predict(K_ev)


def fast_bal_acc(y_true, y_pred):
  m0 = y_true == 0
  m1 = ~m0
  r0 = np.mean(y_pred[m0] == 0) if np.any(m0) else 0.0
  r1 = np.mean(y_pred[m1] == 1) if np.any(m1) else 0.0
  return 0.5 * (float(r0) + float(r1))


def eval_chunk_inner(kernel, param_chunk, gram_folds, max_iter, tol, random_state):
  grouped = {}
  for p in param_chunk:
    grouped.setdefault((p[2], p[3]), []).append(p)
  results = []
  for (gamma, coef0), plist in grouped.items():
    k_folds = []
    unstable = False
    for G_tr, G_va, D2_tr, D2_va, y_tr, y_va in gram_folds:
      with np.errstate(over='ignore', invalid='ignore'):
        K_tr = build_kernel_matrix(kernel, G_tr, D2_tr, gamma, coef0)
        K_va = build_kernel_matrix(kernel, G_va, D2_va, gamma, coef0)
      if not (np.isfinite(K_tr).all() and np.isfinite(K_va).all()):
        unstable = True
        break
      max_k = max(float(np.max(np.abs(K_tr))), float(np.max(np.abs(K_va))))
      if max_k > 1e12:
        unstable = True
        break
      k_folds.append((
        np.ascontiguousarray(K_tr, dtype=np.float64),
        y_tr,
        np.ascontiguousarray(K_va, dtype=np.float64),
        y_va,
      ))
    if unstable:
      for p in plist:
        results.append((-1.0, p))
      continue
    for p in plist:
      C, alpha = p[0], p[1]
      total = 0.0
      for K_tr, y_tr, K_va, y_va in k_folds:
        preds = fit_predict_precomputed(K_tr, y_tr, K_va, C, alpha, max_iter=max_iter, tol=tol, random_state=random_state)
        total += fast_bal_acc(y_va, preds)
      results.append((total / len(k_folds), p))
  return results


def eval_grid_parallel(kernel, cands, gram_folds, n_jobs, max_iter, tol, random_state):
  if n_jobs <= 1 or len(cands) < 4:
    return eval_chunk_inner(kernel, cands, gram_folds, max_iter, tol, random_state)
  by_gk = {}
  for p in cands:
    by_gk.setdefault((p[2], p[3]), []).append(p)
  groups = list(by_gk.values())
  if len(groups) >= n_jobs:
    chunks = groups
  else:
    per = max(1, (len(cands) + n_jobs - 1) // n_jobs)
    chunks = [cands[i:i + per] for i in range(0, len(cands), per)]
  try:
    nested = Parallel(n_jobs=min(n_jobs, len(chunks)), prefer='processes')(
      delayed(eval_chunk_inner)(kernel, ch, gram_folds, max_iter, tol, random_state)
      for ch in chunks
    )
    return [item for sub in nested for item in sub]
  except Exception as e:
    print(f'  [WARN] worker crash ({type(e).__name__}) for kernel={kernel}, retrying sequentially...', flush=True)
    return eval_chunk_inner(kernel, cands, gram_folds, max_iter, tol, random_state)


def run_outer_fold_all_kernels(s, X_all, y_all, folds_arr, kernels, seed, inner_jobs, max_iter, tol):
  tr_idx = np.where(folds_arr != s)[0]
  te_idx = np.where(folds_arr == s)[0]
  if len(tr_idx) == 0 or len(te_idx) == 0:
    return []

  X_tr_raw, y_tr_raw = X_all[tr_idx], y_all[tr_idx]
  X_te_raw, y_te_raw = X_all[te_idx], y_all[te_idx]

  # Precompute inner and outer Gram packs once per fold (shared across all 4 kernels!)
  cv_splits = prepare_cv_splits(X_tr_raw, y_tr_raw, scale=True, n_splits=5, random_state=seed + s)
  gram_folds = []
  for X_itr, y_itr, X_iva, y_iva in cv_splits:
    G_tr, G_va, D2_tr, D2_va, _ = precompute_gram_pack(X_itr, X_iva)
    gram_folds.append((G_tr, G_va, D2_tr, D2_va, y_itr, y_iva))
  del cv_splits

  scaler_out = StandardScaler()
  X_tr_s = scaler_out.fit_transform(np.asarray(X_tr_raw, dtype=np.float64))
  X_te_s = scaler_out.transform(np.asarray(X_te_raw, dtype=np.float64))
  G_out_tr, G_out_te, D2_out_tr, D2_out_te, gamma_scale = precompute_gram_pack(X_tr_s, X_te_s)

  coarse_C = np.logspace(-4, 4, 9)
  coarse_alpha = [0.1, 0.3, 0.5, 0.7, 0.9]
  out = []

  for kernel in kernels:
    t0 = time.time()
    if kernel == 'linear':
      coarse_gamma = [1.0]
      coarse_coef0 = [0.0]
    elif kernel == 'rbf':
      coarse_gamma = gamma_scale * np.array([0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0])
      coarse_coef0 = [0.0]
    else:
      coarse_gamma = gamma_scale * np.array([0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0])
      coarse_coef0 = [0.0, 1.0, 5.0]

    stage1_cands = [
      (float(c), float(a), float(g), float(r))
      for c in coarse_C for a in coarse_alpha for g in coarse_gamma for r in coarse_coef0
    ]
    s1_res = eval_grid_parallel(kernel, stage1_cands, gram_folds, inner_jobs, max_iter, tol, seed + s)
    best_score, best_params = max(s1_res, key=lambda x: x[0])
    bC, bA, bG, bR = best_params

    fine_C = np.logspace(np.log10(bC) - 0.5, np.log10(bC) + 0.5, 3)
    fine_alpha = np.clip(np.linspace(bA - 0.1, bA + 0.1, 3), 0.05, 0.95)
    if kernel == 'linear':
      fine_gamma = [1.0]
      fine_coef0 = [0.0]
    elif kernel == 'rbf':
      fine_gamma = bG * np.logspace(-0.35, 0.35, 3)
      fine_coef0 = [0.0]
    else:
      fine_gamma = bG * np.logspace(-0.35, 0.35, 3)
      fine_coef0 = [0.0, 0.25, 0.5] if bR == 0.0 else [max(0.0, bR - 0.5), bR, bR + 0.5]

    stage2_cands = [
      (float(c), float(a), float(g), float(r))
      for c in fine_C for a in fine_alpha for g in fine_gamma for r in fine_coef0
    ]
    s2_res = eval_grid_parallel(kernel, stage2_cands, gram_folds, inner_jobs, max_iter, tol, seed + s)
    best_s2_score, best_s2_params = max(s2_res, key=lambda x: x[0])
    if best_s2_score > best_score:
      best_score, best_params = best_s2_score, best_s2_params

    C_f, A_f, G_f, R_f = best_params
    K_tr_out = build_kernel_matrix(kernel, G_out_tr, D2_out_tr, G_f, R_f)
    K_te_out = build_kernel_matrix(kernel, G_out_te, D2_out_te, G_f, R_f)
    clf_out = SVC(
      C=C_f, kernel='precomputed',
      class_weight={0: A_f, 1: 1.0 - A_f},
      tol=tol, max_iter=max_iter, cache_size=256, random_state=seed + s,
    )
    clf_out.fit(K_tr_out, y_tr_raw)
    y_tr_pred = clf_out.predict(K_tr_out)
    y_te_pred = clf_out.predict(K_te_out)

    out.append({
      'Fold': s,
      'Kernel': kernel,
      'Best_C': C_f,
      'Best_Alpha': A_f,
      'Best_Gamma': G_f,
      'Best_Coef0': R_f,
      'Gamma_Scale': gamma_scale,
      'Val_Balanced_Accuracy': float(best_score),
      'Train_Balanced_Accuracy': float(balanced_accuracy_score(y_tr_raw, y_tr_pred)),
      'Test_Balanced_Accuracy': float(balanced_accuracy_score(y_te_raw, y_te_pred)),
      'Elapsed_s': float(time.time() - t0),
    })

  return out


def main():
  parser = argparse.ArgumentParser(description='Length-augmented SVM evaluation (linear, rbf, poly2, poly3) on v2_sp_mm95')
  parser.add_argument('--splits-dir', type=str, default=os.path.join(BASE_DIR, 'datasets_v2', 'sp_mm95_splits'))
  parser.add_argument('--out-dir', type=str, default=os.path.join(BASE_DIR, 'saved_results', 'v2_sp_mm95', 'length_ablation'))
  parser.add_argument('--features', nargs='+', default=FEATURES)
  parser.add_argument('--kernels', nargs='+', default=KERNELS, choices=KERNELS)
  parser.add_argument('--n-splits', type=int, default=5)
  parser.add_argument('--seed', type=int, default=42)
  parser.add_argument('--outer-n-jobs', type=int, default=5)
  parser.add_argument('--inner-n-jobs', type=int, default=6)
  parser.add_argument('--max-iter', type=int, default=20000)
  parser.add_argument('--tol', type=float, default=1e-3)
  parser.add_argument('--redo', action='store_true')
  args = parser.parse_args()

  os.makedirs(args.out_dir, exist_ok=True)
  out_summary = os.path.join(args.out_dir, 'results_len_aug_svm.csv')
  out_folds = os.path.join(args.out_dir, 'results_len_aug_svm_folds.csv')

  summary_rows = []
  fold_rows = []
  done_keys = set()
  if os.path.exists(out_summary) and not args.redo:
    summary_rows = pd.read_csv(out_summary).to_dict('records')
    done_keys = {(r['Pair'], r['Variant'], r['Feature'], r['Kernel']) for r in summary_rows}
  if os.path.exists(out_folds) and not args.redo:
    fold_rows = pd.read_csv(out_folds).to_dict('records')

  # Variants:
  #  - 'len_only': 1d raw sequence length (all 4 kernels)
  #  - 'no_len_linear': original feature without L, linear Gram SVC (exact solver-matched baseline)
  #  - 'with_len': original feature + raw sequence length (all 4 kernels)
  pairs = get_all_pairs()
  t_start = time.time()

  for p_idx, (_, fam1, fam2) in enumerate(pairs, 1):
    pair_name = f'{fam1}_vs_{fam2}'
    sp_df = pd.read_csv(os.path.join(args.splits_dir, f'{pair_name}_folds.csv')).dropna(subset=['Sequence']).reset_index(drop=True)
    y_all = (sp_df['Family'] == fam2).astype(int).to_numpy()
    folds_arr = sp_df['Fold'].to_numpy()
    seqs = sp_df['Sequence'].tolist()
    lengths = np.array([len(s) for s in seqs], dtype=np.float64)[:, None]

    # Build task list for this pair
    tasks = [('len_only', 'len_only', args.kernels, lengths)]
    for feat_name in args.features:
      X_base = np.array([FEATURE_FUNCS[feat_name](s) for s in seqs], dtype=np.float64)
      tasks.append(('no_len_linear', feat_name, ['linear'], X_base))
      X_aug = np.hstack([X_base, lengths])
      tasks.append(('with_len', feat_name, args.kernels, X_aug))

    for variant, feat_name, klist, X_all in tasks:
      pending = [k for k in klist if args.redo or (pair_name, variant, feat_name, k) not in done_keys]
      if not pending:
        continue
      t0 = time.time()
      if args.outer_n_jobs > 1:
        nested = Parallel(n_jobs=min(args.outer_n_jobs, args.n_splits), prefer='processes')(
          delayed(run_outer_fold_all_kernels)(
            s, X_all, y_all, folds_arr, pending, args.seed, 1, args.max_iter, args.tol
          )
          for s in range(args.n_splits)
        )
        fres_all = [r for sub in nested for r in sub]
      else:
        fres_all = []
        for s in range(args.n_splits):
          fres_all.extend(run_outer_fold_all_kernels(
            s, X_all, y_all, folds_arr, pending, args.seed, args.inner_n_jobs, args.max_iter, args.tol
          ))

      elapsed_pair_feat = time.time() - t0
      for k in pending:
        fres = sorted([r for r in fres_all if r['Kernel'] == k], key=lambda x: x['Fold'])
        for r in fres:
          r['Pair'] = pair_name
          r['Variant'] = variant
          r['Feature'] = feat_name
        fold_rows = [
          r for r in fold_rows
          if not (r['Pair'] == pair_name and r['Variant'] == variant and r['Feature'] == feat_name and r['Kernel'] == k)
        ]
        fold_rows.extend(fres)

        srow = {
          'Pair': pair_name,
          'Variant': variant,
          'Feature': feat_name,
          'Kernel': k,
          'N_Samples': len(sp_df),
          'N_Features': int(X_all.shape[1]),
          'Train_Balanced_Accuracy': float(np.mean([r['Train_Balanced_Accuracy'] for r in fres])),
          'Val_Balanced_Accuracy': float(np.mean([r['Val_Balanced_Accuracy'] for r in fres])),
          'Test_Balanced_Accuracy': float(np.mean([r['Test_Balanced_Accuracy'] for r in fres])),
          'Test_Balanced_Accuracy_Std': float(np.std([r['Test_Balanced_Accuracy'] for r in fres])),
          'Test_Balanced_Accuracy_Folds': str([round(r['Test_Balanced_Accuracy'], 4) for r in fres]),
          'Elapsed_s': float(np.sum([r['Elapsed_s'] for r in fres])),
        }
        summary_rows = [
          r for r in summary_rows
          if not (r['Pair'] == pair_name and r['Variant'] == variant and r['Feature'] == feat_name and r['Kernel'] == k)
        ]
        summary_rows.append(srow)
        done_keys.add((pair_name, variant, feat_name, k))

      pd.DataFrame(summary_rows).to_csv(out_summary, index=False)
      pd.DataFrame(fold_rows).to_csv(out_folds, index=False)
      best_k_str = ', '.join(
        f"{k}={next(r['Test_Balanced_Accuracy'] for r in summary_rows if r['Pair']==pair_name and r['Variant']==variant and r['Feature']==feat_name and r['Kernel']==k):.3f}"
        for k in pending
      )
      print(f"[{p_idx:2d}/24] {pair_name:<42} {variant:<13} {feat_name:<8} d={X_all.shape[1]:4d} | {best_k_str} ({elapsed_pair_feat:.1f}s)", flush=True)

  print(f'\nALL DONE in {time.time() - t_start:.1f}s -> {out_summary}', flush=True)


if __name__ == '__main__':
  main()
