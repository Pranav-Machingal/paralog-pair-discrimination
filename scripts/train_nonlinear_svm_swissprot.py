import os
import sys
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import argparse
import hashlib
import time
import warnings
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.config import BASE_DIR, RESULTS_DIR, SWISSPROT_SPLITS_DIR, get_all_pairs
from src.features import FEATURE_FUNCS
from src.models.svm import prepare_cv_splits

warnings.filterwarnings('ignore', category=ConvergenceWarning)

FEATURES = ['aac', 'dpc', '2oaac', 'tpc', '3oaac', 'esmc_600m']
KERNELS = ['rbf', 'poly2', 'poly3']
DEGREE_MAP = {'poly2': 2, 'poly3': 3}


def load_esmc_lookup(emb_dir=None, emb_tag='swissprot'):
  if emb_dir is None:
    emb_dir = os.path.join(BASE_DIR, 'saved_embeddings')
  npz_path = os.path.join(emb_dir, f'esmc_600m_{emb_tag}.npz')
  idx_path = os.path.join(emb_dir, f'esmc_600m_{emb_tag}_index.csv')
  data = np.load(npz_path)
  emb_matrix = data['embeddings'].astype(np.float64)
  idx_df = pd.read_csv(idx_path)
  hash_to_row = dict(zip(idx_df['seq_hash'], idx_df['row_idx']))
  return emb_matrix, hash_to_row


def seq_hash(seq):
  return hashlib.sha256(str(seq).encode('utf-8')).hexdigest()


def precompute_gram_pack(X_tr, X_va):
  """Precompute exact dot-product and squared-Euclidean matrices once per fold."""
  G_tr = X_tr @ X_tr.T
  G_va = X_va @ X_tr.T
  sq_tr = np.einsum('ij,ij->i', X_tr, X_tr)
  sq_va = np.einsum('ij,ij->i', X_va, X_va)
  D2_tr = np.maximum(sq_tr[:, None] + sq_tr[None, :] - 2.0 * G_tr, 0.0)
  D2_va = np.maximum(sq_va[:, None] + sq_tr[None, :] - 2.0 * G_va, 0.0)
  # Exact sklearn 'scale' gamma = 1 / (n_features * X.var())
  var_all = float(X_tr.var())
  gamma_scale = 1.0 / max(X_tr.shape[1] * var_all, 1e-12)
  return G_tr, G_va, D2_tr, D2_va, gamma_scale


def build_kernel_matrix(kernel, G, D2, gamma, coef0=0.0):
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


def eval_candidate_inner(kernel, params, gram_folds, max_iter, tol, random_state):
  C, alpha, gamma, coef0 = params
  total = 0.0
  for G_tr, G_va, D2_tr, D2_va, y_tr, y_va in gram_folds:
    K_tr = build_kernel_matrix(kernel, G_tr, D2_tr, gamma, coef0)
    K_va = build_kernel_matrix(kernel, G_va, D2_va, gamma, coef0)
    preds = fit_predict_precomputed(K_tr, y_tr, K_va, C, alpha, max_iter=max_iter, tol=tol, random_state=random_state)
    total += fast_bal_acc(y_va, preds)
  return total / len(gram_folds), params


def eval_chunk_inner(kernel, param_chunk, gram_folds, max_iter, tol, random_state):
  """Evaluate a chunk of candidate params inside one worker process, caching K per (gamma, coef0)."""
  grouped = {}
  for p in param_chunk:
    key = (p[2], p[3])
    grouped.setdefault(key, []).append(p)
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
      # Exact scale-invariant preconditioning only if values are huge (>1e6) is NOT used; skip extreme degenerate kernels
      k_folds.append((np.ascontiguousarray(K_tr, dtype=np.float64), y_tr, np.ascontiguousarray(K_va, dtype=np.float64), y_va))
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
  chunks = []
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
    # Rare libsvm SIGSEGV on an extreme poly kernel: isolate safely inside single process / skip crashing chunk
    print(f'  [WARN] worker crash ({type(e).__name__}) for kernel={kernel}, retrying sequentially...', flush=True)
    return eval_chunk_inner(kernel, cands, gram_folds, max_iter, tol, random_state)


def eval_all_metrics_inner(kernel, params, gram_folds, max_iter, tol, random_state):
  C, alpha, gamma, coef0 = params
  accs, bals, f1s = [], [], []
  for G_tr, G_va, D2_tr, D2_va, y_tr, y_va in gram_folds:
    K_tr = build_kernel_matrix(kernel, G_tr, D2_tr, gamma, coef0)
    K_va = build_kernel_matrix(kernel, G_va, D2_va, gamma, coef0)
    preds = fit_predict_precomputed(K_tr, y_tr, K_va, C, alpha, max_iter=max_iter, tol=tol, random_state=random_state)
    accs.append(accuracy_score(y_va, preds))
    bals.append(balanced_accuracy_score(y_va, preds))
    f1s.append(f1_score(y_va, preds, average='macro'))
  return float(np.mean(accs)), float(np.mean(bals)), float(np.mean(f1s))


def run_outer_fold(s, X_all, y_all, sp_df, kernel, seed, inner_jobs, max_iter, tol):
  tr_idx = np.where(sp_df['Fold'] != s)[0]
  te_idx = np.where(sp_df['Fold'] == s)[0]
  if len(tr_idx) == 0 or len(te_idx) == 0:
    return None

  X_tr_raw, y_tr_raw = X_all[tr_idx], y_all[tr_idx]
  X_te_raw, y_te_raw = X_all[te_idx], y_all[te_idx]

  t0 = time.time()
  # Pre-split and standardize inner CV folds (exact same split logic/seed as linear SVM)
  cv_splits = prepare_cv_splits(X_tr_raw, y_tr_raw, scale=True, n_splits=5, random_state=seed + s)
  gram_folds = []
  for X_itr, y_itr, X_iva, y_iva in cv_splits:
    G_tr, G_va, D2_tr, D2_va, _ = precompute_gram_pack(X_itr, X_iva)
    gram_folds.append((G_tr, G_va, D2_tr, D2_va, y_itr, y_iva))

  # Outer fold scaler & gamma_scale reference
  scaler_out = StandardScaler()
  X_tr_s = scaler_out.fit_transform(np.asarray(X_tr_raw, dtype=np.float64))
  X_te_s = scaler_out.transform(np.asarray(X_te_raw, dtype=np.float64))
  G_out_tr, G_out_te, D2_out_tr, D2_out_te, gamma_scale = precompute_gram_pack(X_tr_s, X_te_s)

  # Stage 1: Widened coarse grid covering near-linear (tiny gamma) through localised regimes
  coarse_C = np.logspace(-4, 4, 9)  # 1e-4, 1e-3, ..., 1e3, 1e4
  coarse_alpha = [0.1, 0.3, 0.5, 0.7, 0.9]
  if kernel == 'rbf':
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

  # Stage 2: Fine grid centered at Stage 1 optimum
  fine_C = np.logspace(np.log10(bC) - 0.5, np.log10(bC) + 0.5, 3)
  fine_alpha = np.clip(np.linspace(bA - 0.1, bA + 0.1, 3), 0.05, 0.95)
  fine_gamma = bG * np.logspace(-0.35, 0.35, 3)
  if kernel == 'rbf':
    fine_coef0 = [0.0]
  else:
    fine_coef0 = [0.0, 0.25, 0.5] if bR == 0.0 else [max(0.0, bR - 0.5), bR, bR + 0.5]

  stage2_cands = [
    (float(c), float(a), float(g), float(r))
    for c in fine_C for a in fine_alpha for g in fine_gamma for r in fine_coef0
  ]
  s2_res = eval_grid_parallel(kernel, stage2_cands, gram_folds, inner_jobs, max_iter, tol, seed + s)
  best_s2_score, best_s2_params = max(s2_res, key=lambda x: x[0])
  if best_s2_score > best_score:
    best_score, best_params = best_s2_score, best_s2_params

  val_acc, val_bal, val_f1 = eval_all_metrics_inner(
    kernel, best_params, gram_folds, max_iter, tol, seed + s
  )

  # Refit on complete outer training fold and evaluate on held-out test fold
  C_f, A_f, G_f, R_f = best_params
  K_tr_out = build_kernel_matrix(kernel, G_out_tr, D2_out_tr, G_f, R_f)
  K_te_out = build_kernel_matrix(kernel, G_out_te, D2_out_te, G_f, R_f)
  clf_out = SVC(
    C=C_f, kernel='precomputed',
    class_weight={0: A_f, 1: 1.0 - A_f},
    tol=tol, max_iter=max_iter, cache_size=256, random_state=seed + s
  )
  clf_out.fit(K_tr_out, y_tr_raw)
  y_tr_pred = clf_out.predict(K_tr_out)
  y_te_pred = clf_out.predict(K_te_out)

  return {
    'Fold': s,
    'Kernel': kernel,
    'Best_C': C_f,
    'Best_Alpha': A_f,
    'Best_Gamma': G_f,
    'Best_Coef0': R_f,
    'Gamma_Scale': gamma_scale,
    'Val_Accuracy': val_acc,
    'Val_Balanced_Accuracy': val_bal,
    'Val_Macro_F1': val_f1,
    'Train_Accuracy': float(accuracy_score(y_tr_raw, y_tr_pred)),
    'Train_Balanced_Accuracy': float(balanced_accuracy_score(y_tr_raw, y_tr_pred)),
    'Train_Macro_F1': float(f1_score(y_tr_raw, y_tr_pred, average='macro')),
    'Test_Accuracy': float(accuracy_score(y_te_raw, y_te_pred)),
    'Test_Balanced_Accuracy': float(balanced_accuracy_score(y_te_raw, y_te_pred)),
    'Test_Macro_F1': float(f1_score(y_te_raw, y_te_pred, average='macro')),
    'Elapsed_s': float(time.time() - t0),
    'N_Stage1': len(stage1_cands),
    'N_Stage2': len(stage2_cands),
  }


def main():
  parser = argparse.ArgumentParser(description='Evaluate RBF, Poly-2, and Poly-3 kernel SVMs on Swiss-Prot-only splits')
  parser.add_argument('--features', nargs='+', default=FEATURES)
  parser.add_argument('--kernels', nargs='+', default=KERNELS, choices=KERNELS)
  parser.add_argument('--pair', type=str, default=None)
  parser.add_argument('--n-splits', type=int, default=5)
  parser.add_argument('--seed', type=int, default=42)
  parser.add_argument('--outer-n-jobs', type=int, default=5)
  parser.add_argument('--inner-n-jobs', type=int, default=6)
  parser.add_argument('--max-iter', type=int, default=20000)
  parser.add_argument('--tol', type=float, default=1e-3)
  parser.add_argument('--splits-dir', type=str, default=SWISSPROT_SPLITS_DIR)
  parser.add_argument('--emb-tag', type=str, default='swissprot')
  parser.add_argument('--out-summary', type=str, default=os.path.join(RESULTS_DIR, 'results_nonlinear_svm_swissprot_only.csv'))
  parser.add_argument('--out-folds', type=str, default=os.path.join(RESULTS_DIR, 'results_nonlinear_svm_swissprot_folds.csv'))
  parser.add_argument('--redo', action='store_true')
  args = parser.parse_args()

  out_summary = args.out_summary
  out_folds = args.out_folds
  os.makedirs(os.path.dirname(os.path.abspath(out_summary)), exist_ok=True)
  os.makedirs(os.path.dirname(os.path.abspath(out_folds)), exist_ok=True)

  summary_rows = []
  fold_rows = []
  done_keys = set()
  if os.path.exists(out_summary) and not args.redo:
    summary_rows = pd.read_csv(out_summary).to_dict('records')
    done_keys = {(r['Pair'], r['Feature'], r['Kernel']) for r in summary_rows}
  if os.path.exists(out_folds) and not args.redo:
    fold_rows = pd.read_csv(out_folds).to_dict('records')

  pairs = get_all_pairs()
  if args.pair:
    pairs = [p for p in pairs if f'{p[1]}_vs_{p[2]}' == args.pair]

  esmc_matrix, esmc_hash_to_row = (None, None)
  if 'esmc_600m' in args.features:
    esmc_matrix, esmc_hash_to_row = load_esmc_lookup(emb_tag=args.emb_tag)
    print(f'Loaded ESM-C 600M embeddings: {esmc_matrix.shape}', flush=True)

  t_start = time.time()
  total_tasks = len(pairs) * len(args.features) * len(args.kernels)
  completed = 0

  for _, fam1, fam2 in pairs:
    pair_name = f'{fam1}_vs_{fam2}'
    splits_csv = os.path.join(args.splits_dir, f'{pair_name}_folds.csv')
    sp_df = pd.read_csv(splits_csv).dropna(subset=['Sequence']).reset_index(drop=True)
    y_all = (sp_df['Family'] == fam2).astype(int).to_numpy()

    for feat_name in args.features:
      # Check if all requested kernels for this (pair, feat) are already done
      pending_kernels = [k for k in args.kernels if args.redo or (pair_name, feat_name, k) not in done_keys]
      if not pending_kernels:
        completed += len(args.kernels)
        continue

      if feat_name == 'esmc_600m':
        row_indices = [esmc_hash_to_row[seq_hash(s)] for s in sp_df['Sequence']]
        X_all = esmc_matrix[row_indices].copy()
      else:
        feat_func = FEATURE_FUNCS[feat_name]
        X_all = np.array([feat_func(seq) for seq in sp_df['Sequence']], dtype=np.float64)

      for kernel in pending_kernels:
        t0 = time.time()
        fres = []
        for s in range(args.n_splits):
          r = run_outer_fold(
            s, X_all, y_all, sp_df, kernel, args.seed, args.inner_n_jobs, args.max_iter, args.tol
          )
          if r is not None:
            fres.append(r)
        fres = sorted(fres, key=lambda x: x['Fold'])
        for r in fres:
          r['Pair'] = pair_name
          r['Feature'] = feat_name

        # Save fold rows (replace old entry if --redo)
        fold_rows = [r for r in fold_rows if not (r['Pair'] == pair_name and r['Feature'] == feat_name and r['Kernel'] == kernel)]
        fold_rows.extend(fres)

        srow = {
          'Pair': pair_name,
          'Feature': feat_name,
          'Kernel': kernel,
          'N_Samples': len(sp_df),
          'Train_Balanced_Accuracy': float(np.mean([r['Train_Balanced_Accuracy'] for r in fres])),
          'Train_Balanced_Accuracy_Std': float(np.std([r['Train_Balanced_Accuracy'] for r in fres])),
          'Val_Balanced_Accuracy': float(np.mean([r['Val_Balanced_Accuracy'] for r in fres])),
          'Val_Balanced_Accuracy_Std': float(np.std([r['Val_Balanced_Accuracy'] for r in fres])),
          'Test_Accuracy': float(np.mean([r['Test_Accuracy'] for r in fres])),
          'Test_Accuracy_Std': float(np.std([r['Test_Accuracy'] for r in fres])),
          'Test_Balanced_Accuracy': float(np.mean([r['Test_Balanced_Accuracy'] for r in fres])),
          'Test_Balanced_Accuracy_Std': float(np.std([r['Test_Balanced_Accuracy'] for r in fres])),
          'Test_Macro_F1': float(np.mean([r['Test_Macro_F1'] for r in fres])),
          'Test_Macro_F1_Std': float(np.std([r['Test_Macro_F1'] for r in fres])),
          'Test_Balanced_Accuracy_Folds': str([round(r['Test_Balanced_Accuracy'], 4) for r in fres]),
          'Elapsed_s': float(time.time() - t0),
        }
        summary_rows = [r for r in summary_rows if not (r['Pair'] == pair_name and r['Feature'] == feat_name and r['Kernel'] == kernel)]
        summary_rows.append(srow)
        done_keys.add((pair_name, feat_name, kernel))
        completed += 1

        print(f'[{completed:3d}/{total_tasks}] {pair_name:<42} {feat_name:<6} {kernel:<5} '
              f'n={len(sp_df):4d} | Val={srow["Val_Balanced_Accuracy"]:.4f} '
              f'| Test AM={srow["Test_Balanced_Accuracy"]:.4f}±{srow["Test_Balanced_Accuracy_Std"]:.4f} '
              f'({srow["Elapsed_s"]:.1f}s)', flush=True)

        pd.DataFrame(summary_rows).to_csv(out_summary, index=False)
        pd.DataFrame(fold_rows).to_csv(out_folds, index=False)

      del X_all

  print(f'\nAll done in {time.time() - t_start:.1f}s -> {out_summary}')


if __name__ == '__main__':
  main()
