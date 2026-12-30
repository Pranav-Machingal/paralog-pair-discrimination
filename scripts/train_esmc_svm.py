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
import joblib
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from src.config import BASE_DIR, RESULTS_DIR, SWISSPROT_SPLITS_DIR, get_all_pairs
from src.models.svm import train_linear_svm_grid_search


def seq_hash(seq):
  return hashlib.sha256(seq.encode('utf-8')).hexdigest()


def calc_mean_std(arr):
  valid = [x for x in arr if pd.notna(x)]
  if not valid:
    return np.nan, np.nan
  m = float(np.mean(valid))
  s = float(np.std(valid)) if len(valid) > 1 else 0.0
  return m, s


def eval_split(s, X_all, y_all, sp_df, seed, inner_jobs):
  tr_idx = np.where(sp_df['Fold'] != s)[0]
  te_idx = np.where(sp_df['Fold'] == s)[0]
  if len(tr_idx) == 0 or len(te_idx) == 0:
    return None
  X_tr, y_tr = X_all[tr_idx], y_all[tr_idx]
  X_te, y_te = X_all[te_idx], y_all[te_idx]

  t0 = time.time()
  best_clf, best_C, best_alpha, val_acc, val_bal, val_f1 = train_linear_svm_grid_search(
    X_tr, y_tr, use_gpu=False, random_state=seed + s, n_jobs=inner_jobs
  )
  elapsed = time.time() - t0

  y_tr_pred = best_clf.predict(X_tr)
  y_te_pred = best_clf.predict(X_te)
  return {
    'split': s,
    'clf': best_clf,
    'best_C': best_C,
    'best_alpha': best_alpha,
    'val_acc': val_acc,
    'val_bal': val_bal,
    'val_f1': val_f1,
    'tr_acc': accuracy_score(y_tr, y_tr_pred),
    'tr_bal': balanced_accuracy_score(y_tr, y_tr_pred),
    'tr_f1': f1_score(y_tr, y_tr_pred, average='macro'),
    'te_acc': accuracy_score(y_te, y_te_pred),
    'te_bal': balanced_accuracy_score(y_te, y_te_pred),
    'te_f1': f1_score(y_te, y_te_pred, average='macro'),
    'test_idx': te_idx,
    'y_te': y_te,
    'y_te_pred': y_te_pred,
    'elapsed': elapsed,
  }


def main():
  parser = argparse.ArgumentParser(description='Train linear SVMs on ESM-C 600M embeddings')
  parser.add_argument('--emb-dir', type=str, default=os.path.join(BASE_DIR, 'saved_embeddings'))
  parser.add_argument('--emb-tag', type=str, default='swissprot', help='Tag matching esmc_600m_{tag}.npz')
  parser.add_argument('--splits-dir', type=str, default=SWISSPROT_SPLITS_DIR)
  parser.add_argument('--out-csv', type=str, default=os.path.join(RESULTS_DIR, 'results_esmc_swissprot_only.csv'))
  parser.add_argument('--models-dir', type=str, default=os.path.join(BASE_DIR, 'saved_classifiers_esmc_swissprot'))
  parser.add_argument('--feature-name', type=str, default='esmc_600m')
  parser.add_argument('--n-splits', type=int, default=5)
  parser.add_argument('--seed', type=int, default=42)
  parser.add_argument('--outer-n-jobs', type=int, default=5)
  parser.add_argument('--inner-n-jobs', type=int, default=4)
  parser.add_argument('--pair', type=str, default=None)
  parser.add_argument('--redo', action='store_true')
  args = parser.parse_args()

  npz_path = os.path.join(args.emb_dir, f'esmc_600m_{args.emb_tag}.npz')
  idx_path = os.path.join(args.emb_dir, f'esmc_600m_{args.emb_tag}_index.csv')
  if not (os.path.exists(npz_path) and os.path.exists(idx_path)):
    raise FileNotFoundError(f'Embeddings not found in {args.emb_dir} for tag={args.emb_tag}. Run scripts/extract_esmc_embeddings.py first.')

  print(f'Loading embeddings from {npz_path}...', flush=True)
  data = np.load(npz_path)
  emb_matrix = data['embeddings'].astype(np.float32)
  idx_df = pd.read_csv(idx_path)
  hash_to_row = dict(zip(idx_df['seq_hash'], idx_df['row_idx']))
  print(f'Loaded {emb_matrix.shape[0]} unique embeddings of dim {emb_matrix.shape[1]}', flush=True)

  out_csv = args.out_csv
  models_dir = args.models_dir
  os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
  os.makedirs(models_dir, exist_ok=True)

  existing = []
  done_pairs = set()
  if os.path.exists(out_csv) and not args.redo:
    df_ex = pd.read_csv(out_csv)
    existing = df_ex.to_dict('records')
    done_pairs = {r['Pair'] for r in existing if r.get('Feature') == args.feature_name}

  pairs = get_all_pairs()
  if args.pair:
    pairs = [p for p in pairs if f'{p[1]}_vs_{p[2]}' == args.pair]

  t_all = time.time()
  for _, fam1, fam2 in pairs:
    pair_name = f'{fam1}_vs_{fam2}'
    if pair_name in done_pairs and not args.redo:
      print(f'Skipping {pair_name} (already evaluated)')
      continue

    splits_csv = os.path.join(args.splits_dir, f'{pair_name}_folds.csv')
    sp_df = pd.read_csv(splits_csv).dropna(subset=['Sequence']).reset_index(drop=True)
    row_indices = [hash_to_row[seq_hash(str(s))] for s in sp_df['Sequence']]
    X_all = emb_matrix[row_indices]
    y_all = (sp_df['Family'] == fam2).astype(int).to_numpy()

    t0 = time.time()
    res_list = Parallel(n_jobs=args.outer_n_jobs, prefer='threads')(
      delayed(eval_split)(s, X_all, y_all, sp_df, args.seed, args.inner_n_jobs)
      for s in range(args.n_splits)
    )
    res_list = sorted([r for r in res_list if r is not None], key=lambda x: x['split'])

    pair_dir = os.path.join(models_dir, pair_name)
    os.makedirs(pair_dir, exist_ok=True)
    all_models = {r['split']: r['clf'] for r in res_list}
    joblib.dump(all_models, os.path.join(pair_dir, f'{args.feature_name}_all_splits.pkl'))
    if 0 in all_models:
      joblib.dump(all_models[0], os.path.join(pair_dir, f'{args.feature_name}.pkl'))

    # Save per-sequence out-of-fold test predictions for identity stratification
    pred_dir = os.path.join(os.path.dirname(os.path.abspath(out_csv)), 'test_preds')
    os.makedirs(pred_dir, exist_ok=True)
    pred_rows = []
    has_entry = 'Entry' in sp_df.columns
    for r in res_list:
      e_ids = sp_df['Entry'].iloc[r['test_idx']].to_numpy() if has_entry else r['test_idx']
      for e_id, yt, yp in zip(e_ids, r['y_te'], r['y_te_pred']):
        pred_rows.append({'Entry': e_id, 'Fold': int(r['split']), 'y_true': int(yt), 'y_pred': int(yp)})
    if pred_rows:
      pd.DataFrame(pred_rows).to_csv(os.path.join(pred_dir, f'{pair_name}__{args.feature_name}.csv'), index=False)

    tr_acc, tr_acc_s = calc_mean_std([r['tr_acc'] for r in res_list])
    tr_bal, tr_bal_s = calc_mean_std([r['tr_bal'] for r in res_list])
    tr_f1, tr_f1_s = calc_mean_std([r['tr_f1'] for r in res_list])
    val_acc, val_acc_s = calc_mean_std([r['val_acc'] for r in res_list])
    val_bal, val_bal_s = calc_mean_std([r['val_bal'] for r in res_list])
    val_f1, val_f1_s = calc_mean_std([r['val_f1'] for r in res_list])
    te_acc, te_acc_s = calc_mean_std([r['te_acc'] for r in res_list])
    te_bal, te_bal_s = calc_mean_std([r['te_bal'] for r in res_list])
    te_f1, te_f1_s = calc_mean_std([r['te_f1'] for r in res_list])

    row = {
      'Pair': pair_name,
      'Feature': args.feature_name,
      'Best_C': res_list[0]['best_C'],
      'Best_Alpha': res_list[0]['best_alpha'],
      'Best_C_Folds': str([round(float(r['best_C']), 5) for r in res_list]),
      'Best_Alpha_Folds': str([round(float(r['best_alpha']), 5) for r in res_list]),
      'Test_Balanced_Accuracy_Folds': str([round(float(r['te_bal']), 4) for r in res_list]),
      'Train_Accuracy': tr_acc,
      'Train_Accuracy_Std': tr_acc_s,
      'Train_Balanced_Accuracy': tr_bal,
      'Train_Balanced_Accuracy_Std': tr_bal_s,
      'Train_Macro_F1': tr_f1,
      'Train_Macro_F1_Std': tr_f1_s,
      'Val_Accuracy': val_acc,
      'Val_Accuracy_Std': val_acc_s,
      'Val_Balanced_Accuracy': val_bal,
      'Val_Balanced_Accuracy_Std': val_bal_s,
      'Val_Macro_F1': val_f1,
      'Val_Macro_F1_Std': val_f1_s,
      'Test_Accuracy': te_acc,
      'Test_Accuracy_Std': te_acc_s,
      'Test_Balanced_Accuracy': te_bal,
      'Test_Balanced_Accuracy_Std': te_bal_s,
      'Test_Macro_F1': te_f1,
      'Test_Macro_F1_Std': te_f1_s,
    }
    existing = [r for r in existing if not (r['Pair'] == pair_name and r['Feature'] == args.feature_name)]
    existing.append(row)
    pd.DataFrame(existing).to_csv(out_csv, index=False)
    print(f'[{pair_name:<45}] n={len(sp_df):4d} | Test AM: {te_bal:.4f} ± {te_bal_s:.4f} | Test Acc: {te_acc:.4f} | ({time.time() - t0:.1f}s)', flush=True)

  res_df = pd.DataFrame(existing)
  print(f'\nDone in {time.time() - t_all:.1f}s -> {out_csv}')
  vals = res_df['Test_Balanced_Accuracy'].to_numpy()
  print(f'Summary across {len(vals)} pairs: mean={vals.mean():.4f} ± {vals.std(ddof=0):.4f} | min={vals.min():.4f} | >=0.90: {(vals>=0.90).sum()}/{len(vals)} | >=0.95: {(vals>=0.95).sum()}/{len(vals)}')


if __name__ == '__main__':
  main()
