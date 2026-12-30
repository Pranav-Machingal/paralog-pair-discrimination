import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import argparse
import time
import warnings
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import balanced_accuracy_score

from src.config import RESULTS_DIR, SWISSPROT_SPLITS_DIR, get_pair_map
from src.features import FEATURE_FUNCS
from src.models.svm import train_linear_svm_grid_search


OUT_DIR = os.path.join(RESULTS_DIR, 'validation')


def expand_aa_indices(aa_idx, feat_name):
  if feat_name in ('2oaac', 'dpc'):
    return [int(i) * 20 + int(j) for i in aa_idx for j in aa_idx]
  if feat_name in ('3oaac', 'tpc'):
    return [
      int(i) * 400 + int(j) * 20 + int(l)
      for i in aa_idx for j in aa_idx for l in aa_idx
    ]
  return [int(i) for i in aa_idx]


def run_single_subset_fold(pair_name, feat_name, k_val, fk, rep_id, aa_idx, seed, splits_dir=SWISSPROT_SPLITS_DIR):
  """
  Runs one exact 2-stage (C, alpha) grid search (CPU liblinear) for a single (pair, feat, k, fold, rep).
  rep_id = -1 denotes bottom-k MCI; rep_id >= 0 denotes random draw index.
  """
  pair_csv = os.path.join(splits_dir, f'{pair_name}_folds.csv')
  df = pd.read_csv(pair_csv).dropna(subset=['Sequence']).reset_index(drop=True)
  f0, f1 = pair_name.split('_vs_')
  df1 = df[df['Family'] == f0].reset_index(drop=True)
  df2 = df[df['Family'] == f1].reset_index(drop=True)
  fn = FEATURE_FUNCS[feat_name]
  tr1 = df1[df1['Fold'] != fk]['Sequence']
  tr2 = df2[df2['Fold'] != fk]['Sequence']
  te1 = df1[df1['Fold'] == fk]['Sequence']
  te2 = df2[df2['Fold'] == fk]['Sequence']
  if len(tr1) == 0 or len(tr2) == 0 or len(te1) == 0 or len(te2) == 0:
    return None

  feat_idx = expand_aa_indices(aa_idx, feat_name)
  X_tr = np.vstack([
    np.array([fn(s) for s in tr1], dtype=np.float32),
    np.array([fn(s) for s in tr2], dtype=np.float32),
  ])[:, feat_idx]
  y_tr = np.concatenate([np.zeros(len(tr1)), np.ones(len(tr2))])
  X_te = np.vstack([
    np.array([fn(s) for s in te1], dtype=np.float32),
    np.array([fn(s) for s in te2], dtype=np.float32),
  ])[:, feat_idx]
  y_te = np.concatenate([np.zeros(len(te1)), np.ones(len(te2))])

  with warnings.catch_warnings():
    warnings.simplefilter('ignore', ConvergenceWarning)
    clf, *_ = train_linear_svm_grid_search(
      X_tr, y_tr, use_gpu=False, random_state=seed, n_jobs=1
    )
  return {
    'Pair': pair_name,
    'Feature': feat_name,
    'K': k_val,
    'Fold': fk,
    'Rep': rep_id,
    'Test_AM': float(balanced_accuracy_score(y_te, clf.predict(X_te))),
  }


def run_bundle(pair_name, feat_name, k_val, bot_dict, rand_draws, base_seed, n_folds=5, splits_dir=SWISSPROT_SPLITS_DIR):
  """Fast path for small/medium pairs: computes all 5 folds x (1 bottom + n_random) in one process."""
  pair_csv = os.path.join(splits_dir, f'{pair_name}_folds.csv')
  df = pd.read_csv(pair_csv).dropna(subset=['Sequence']).reset_index(drop=True)
  f0, f1 = pair_name.split('_vs_')
  df1 = df[df['Family'] == f0].reset_index(drop=True)
  df2 = df[df['Family'] == f1].reset_index(drop=True)
  fn = FEATURE_FUNCS[feat_name]
  feat1 = np.array([fn(s) for s in df1['Sequence']], dtype=np.float32)
  feat2 = np.array([fn(s) for s in df2['Sequence']], dtype=np.float32)
  folds1 = df1['Fold'].to_numpy()
  folds2 = df2['Fold'].to_numpy()

  out = []
  with warnings.catch_warnings():
    warnings.simplefilter('ignore', ConvergenceWarning)
    for fk in range(n_folds):
      tr1 = np.where(folds1 != fk)[0]
      tr2 = np.where(folds2 != fk)[0]
      te1 = np.where(folds1 == fk)[0]
      te2 = np.where(folds2 == fk)[0]
      if len(tr1) == 0 or len(tr2) == 0 or len(te1) == 0 or len(te2) == 0:
        continue
      X_tr = np.vstack([feat1[tr1], feat2[tr2]])
      y_tr = np.concatenate([np.zeros(len(tr1)), np.ones(len(tr2))])
      X_te = np.vstack([feat1[te1], feat2[te2]])
      y_te = np.concatenate([np.zeros(len(te1)), np.ones(len(te2))])

      bot_idx = expand_aa_indices(bot_dict[fk], feat_name)
      clf_b, *_ = train_linear_svm_grid_search(
        X_tr[:, bot_idx], y_tr, use_gpu=False, random_state=base_seed + fk, n_jobs=1
      )
      out.append({
        'Pair': pair_name, 'Feature': feat_name, 'K': k_val, 'Fold': fk, 'Rep': -1,
        'Test_AM': float(balanced_accuracy_score(y_te, clf_b.predict(X_te[:, bot_idx]))),
      })

      for r, draw in enumerate(rand_draws):
        r_idx = expand_aa_indices(draw, feat_name)
        clf_r, *_ = train_linear_svm_grid_search(
          X_tr[:, r_idx], y_tr, use_gpu=False, random_state=base_seed + 1000 * (r + 1) + fk, n_jobs=1
        )
        out.append({
          'Pair': pair_name, 'Feature': feat_name, 'K': k_val, 'Fold': fk, 'Rep': r,
          'Test_AM': float(balanced_accuracy_score(y_te, clf_r.predict(X_te[:, r_idx]))),
        })
  return out


def aggregate_and_save(raw_df, topk_df, args):
  rows = []
  for (pair_name, feat_name, k_val), grp in raw_df.groupby(['Pair', 'Feature', 'K']):
    bot_g = grp[grp['Rep'] == -1]['Test_AM']
    rand_g = grp[grp['Rep'] >= 0].groupby('Rep')['Test_AM'].mean()
    if len(bot_g) == 0 or len(rand_g) == 0:
      continue
    rows.append({
      'Pair': pair_name,
      'Feature': feat_name,
      'K': int(k_val),
      'BottomK_Test_AM': float(bot_g.mean()),
      'BottomK_Test_AM_Std': float(bot_g.std(ddof=0)),
      'RandomK_Test_AM_Mean': float(rand_g.mean()),
      'RandomK_Test_AM_RepStd': float(rand_g.std(ddof=0)),
      'RandomK_Test_AM_MinRep': float(rand_g.min()),
      'RandomK_Test_AM_MaxRep': float(rand_g.max()),
      'N_Random': int(len(rand_g)),
    })
  res_df = pd.DataFrame(rows)
  tk_sub = topk_df[['Pair', 'Feature', 'K', 'Test_Balanced_Accuracy']].rename(
    columns={'Test_Balanced_Accuracy': 'TopK_Test_AM'}
  )
  merged = res_df.merge(tk_sub, on=['Pair', 'Feature', 'K'], how='left')
  merged['Top_minus_Random'] = merged['TopK_Test_AM'] - merged['RandomK_Test_AM_Mean']
  merged['Top_minus_Bottom'] = merged['TopK_Test_AM'] - merged['BottomK_Test_AM']
  per_pair_path = os.path.join(args.out_dir, 'topk_vs_random_tuned_swissprot_per_pair.csv')
  merged.to_csv(per_pair_path, index=False)

  sum_rows = []
  for feat_name in args.features:
    for k_val in args.k:
      sub = merged[(merged['Feature'] == feat_name) & (merged['K'] == k_val)].copy()
      if len(sub) == 0:
        continue
      d_rand = sub['Top_minus_Random'].to_numpy()
      d_bot = sub['Top_minus_Bottom'].to_numpy()
      p_rand = float(wilcoxon(d_rand, zero_method='wilcox', alternative='two-sided').pvalue) if np.any(d_rand != 0) else 1.0
      p_bot = float(wilcoxon(d_bot, zero_method='wilcox', alternative='two-sided').pvalue) if np.any(d_bot != 0) else 1.0
      sum_rows.append({
        'Feature': feat_name,
        'K': k_val,
        'N_Pairs': len(sub),
        'TopK_Mean': float(sub['TopK_Test_AM'].mean()),
        'TopK_Std': float(sub['TopK_Test_AM'].std(ddof=0)),
        'RandomK_Mean': float(sub['RandomK_Test_AM_Mean'].mean()),
        'RandomK_Std': float(sub['RandomK_Test_AM_Mean'].std(ddof=0)),
        'BottomK_Mean': float(sub['BottomK_Test_AM'].mean()),
        'BottomK_Std': float(sub['BottomK_Test_AM'].std(ddof=0)),
        'Mean_Top_minus_Random': float(d_rand.mean()),
        'Wins_vs_Random': int((d_rand > 0).sum()),
        'Losses_vs_Random': int((d_rand < 0).sum()),
        'Wilcoxon_p_vs_Random': p_rand,
        'Mean_Top_minus_Bottom': float(d_bot.mean()),
        'Wins_vs_Bottom': int((d_bot > 0).sum()),
        'Losses_vs_Bottom': int((d_bot < 0).sum()),
        'Wilcoxon_p_vs_Bottom': p_bot,
      })
  sum_df = pd.DataFrame(sum_rows)
  sum_path = os.path.join(args.out_dir, 'topk_vs_random_tuned_swissprot_summary.csv')
  sum_df.to_csv(sum_path, index=False)
  return per_pair_path, sum_path, sum_df


def main():
  parser = argparse.ArgumentParser(description='Fully tuned top-k MCI vs. random-k / bottom-k (load-balanced CPU)')
  parser.add_argument('--features', nargs='+', default=['aac', 'dpc', '2oaac', 'tpc', '3oaac'])
  parser.add_argument('--k', type=int, nargs='+', default=[3, 5, 7, 10])
  parser.add_argument('--n-random', type=int, default=30)
  parser.add_argument('--n-jobs', type=int, default=30)
  parser.add_argument('--seed', type=int, default=42)
  parser.add_argument('--splits-dir', type=str, default=SWISSPROT_SPLITS_DIR)
  parser.add_argument('--scores-file', type=str, default=os.path.join(RESULTS_DIR, 'feature_importance_scores_swissprot_only.csv'))
  parser.add_argument('--topk-file', type=str, default=os.path.join(RESULTS_DIR, 'topk_mci_results_swissprot_only.csv'))
  parser.add_argument('--out-dir', type=str, default=OUT_DIR)
  args = parser.parse_args()

  os.makedirs(args.out_dir, exist_ok=True)
  t0 = time.time()

  scores_df = pd.read_csv(args.scores_file)
  topk_df = pd.read_csv(args.topk_file)
  pairs = list(get_pair_map().keys())

  raw_path = os.path.join(args.out_dir, 'topk_vs_random_tuned_raw_folds.csv')
  all_raw = []
  done_bundles = set()
  done_singles = set()
  if os.path.exists(raw_path):
    ex = pd.read_csv(raw_path)
    all_raw = ex.to_dict('records')
    for _, r in ex.iterrows():
      done_singles.add((r['Pair'], r['Feature'], int(r['K']), int(r['Fold']), int(r['Rep'])))
    for (p, f, k), grp in ex.groupby(['Pair', 'Feature', 'K']):
      if len(grp) >= 5 * (args.n_random + 1):
        done_bundles.add((p, f, int(k)))

  bundle_tasks = []
  single_tasks = []
  for p_idx, pair_name in enumerate(pairs):
    n_rows = sum(1 for _ in open(os.path.join(args.splits_dir, f'{pair_name}_folds.csv'))) - 1
    for f_idx, feat_name in enumerate(args.features):
      pf = scores_df[(scores_df['Pair'] == pair_name) & (scores_df['Feature_Group'] == feat_name)]
      for k_idx, k_val in enumerate(args.k):
        base_seed = args.seed + 100000 * p_idx + 1000 * f_idx + 10 * k_idx
        rng = np.random.default_rng(base_seed)
        rand_draws = [rng.choice(20, size=k_val, replace=False) for _ in range(args.n_random)]
        bot_dict = {}
        for fk in range(5):
          col = f'MCI_Score_Fold{fk}' if f'MCI_Score_Fold{fk}' in pf.columns else 'MCI_Score'
          bot_dict[fk] = pf.nsmallest(k_val, col)['Feature_Idx'].to_numpy()

        # Fan out the 2 huge GPCR pairs on multi-dim features to single (fold, rep) jobs for zero stragglers
        if n_rows > 1000 and feat_name in ('dpc', '2oaac', 'tpc', '3oaac'):
          for fk in range(5):
            if (pair_name, feat_name, k_val, fk, -1) not in done_singles:
              single_tasks.append((pair_name, feat_name, k_val, fk, -1, bot_dict[fk], base_seed + fk))
            for r, draw in enumerate(rand_draws):
              if (pair_name, feat_name, k_val, fk, r) not in done_singles:
                single_tasks.append((pair_name, feat_name, k_val, fk, r, draw, base_seed + 1000 * (r + 1) + fk))
        else:
          if (pair_name, feat_name, k_val) not in done_bundles:
            bundle_tasks.append((n_rows, pair_name, feat_name, k_val, bot_dict, rand_draws, base_seed))

  bundle_tasks.sort(key=lambda x: -x[0])
  print(f'Phase 1: {len(bundle_tasks)} bundle tasks (22 small/med + GPCR AAC) on {args.n_jobs} cores...', flush=True)
  if bundle_tasks:
    out_b = Parallel(n_jobs=args.n_jobs)(
      delayed(run_bundle)(p, f, k, bd, rd, bs, 5, args.splits_dir)
      for _, p, f, k, bd, rd, bs in bundle_tasks
    )
    for sub in out_b:
      all_raw.extend(sub)
    pd.DataFrame(all_raw).to_csv(raw_path, index=False)
    print(f'  Phase 1 complete ({time.time() - t0:.1f}s elapsed). Saved checkpoint.', flush=True)

  print(f'Phase 2: {len(single_tasks)} fine-grained large-GPCR (fold, rep) tasks on {args.n_jobs} cores...', flush=True)
  if single_tasks:
    # Run in chunks of 300 to checkpoint every few minutes
    chunk_sz = 300
    for start in range(0, len(single_tasks), chunk_sz):
      chunk = single_tasks[start:start + chunk_sz]
      out_s = Parallel(n_jobs=args.n_jobs)(
        delayed(run_single_subset_fold)(p, f, k, fk, r, aa, s, args.splits_dir)
        for p, f, k, fk, r, aa, s in chunk
      )
      all_raw.extend([x for x in out_s if x is not None])
      pd.DataFrame(all_raw).to_csv(raw_path, index=False)
      print(f'  Phase 2 checkpoint: {min(start + chunk_sz, len(single_tasks))}/{len(single_tasks)} ({time.time() - t0:.1f}s elapsed)', flush=True)

  raw_df = pd.DataFrame(all_raw)
  pp_path, sum_path, sum_df = aggregate_and_save(raw_df, topk_df, args)
  print(f'\nALL DONE in {time.time() - t0:.1f}s. Saved {pp_path} and {sum_path}\n', flush=True)
  pd.set_option('display.max_columns', 25)
  pd.set_option('display.width', 200)
  print(sum_df.to_string(index=False))


if __name__ == '__main__':
  main()
