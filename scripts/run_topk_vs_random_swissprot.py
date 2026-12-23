import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import argparse
import ast
import time
import warnings
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.config import RESULTS_DIR, SWISSPROT_SPLITS_DIR, get_pair_map
from src.features import FEATURE_FUNCS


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


def fit_eval_svm(X_tr_sub, y_tr, X_te_sub, y_te, C_val, alpha_val, seed):
  cw = {0: float(alpha_val), 1: float(1.0 - alpha_val)}
  with warnings.catch_warnings():
    warnings.simplefilter('ignore', ConvergenceWarning)
    clf = LinearSVC(
      C=float(C_val), loss='hinge', class_weight=cw,
      max_iter=10000, random_state=seed
    )
    clf.fit(X_tr_sub, y_tr)
  return float(balanced_accuracy_score(y_te, clf.predict(X_te_sub)))


def process_pair_feature(pair_name, feat_name, scores_pf, c_folds, a_folds, k_vals, n_random, seed, n_folds=5):
  pair_csv = os.path.join(SWISSPROT_SPLITS_DIR, f'{pair_name}_folds.csv')
  df = pd.read_csv(pair_csv).dropna(subset=['Sequence']).reset_index(drop=True)
  f0, f1 = pair_name.split('_vs_')
  df1 = df[df['Family'] == f0].reset_index(drop=True)
  df2 = df[df['Family'] == f1].reset_index(drop=True)
  fn = FEATURE_FUNCS[feat_name]
  feat1 = np.array([fn(s) for s in df1['Sequence']], dtype=np.float32)
  feat2 = np.array([fn(s) for s in df2['Sequence']], dtype=np.float32)
  folds1 = df1['Fold'].to_numpy()
  folds2 = df2['Fold'].to_numpy()

  # Pre-standardize once per fold (column-wise StandardScaler is identical on any subset of columns)
  fold_data = []
  for fk in range(n_folds):
    tr1 = np.where(folds1 != fk)[0]
    tr2 = np.where(folds2 != fk)[0]
    te1 = np.where(folds1 == fk)[0]
    te2 = np.where(folds2 == fk)[0]
    if len(tr1) == 0 or len(tr2) == 0 or len(te1) == 0 or len(te2) == 0:
      fold_data.append(None)
      continue
    X_tr = np.vstack([feat1[tr1], feat2[tr2]])
    y_tr = np.concatenate([np.zeros(len(tr1)), np.ones(len(tr2))])
    X_te = np.vstack([feat1[te1], feat2[te2]])
    y_te = np.concatenate([np.zeros(len(te1)), np.ones(len(te2))])
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr).astype(np.float32)
    X_te_s = scaler.transform(X_te).astype(np.float32)
    fold_data.append((X_tr_s, y_tr, X_te_s, y_te))

  rng = np.random.default_rng(seed)
  rows = []

  for k_val in k_vals:
    top_fold_scores = []
    bot_fold_scores = []
    rand_rep_scores = [[] for _ in range(n_random)]
    # Pre-draw fixed random subsets across folds for clean per-rep pair means
    rand_aa_draws = [rng.choice(20, size=k_val, replace=False) for _ in range(n_random)]

    for fk in range(n_folds):
      if fold_data[fk] is None:
        continue
      X_tr_s, y_tr, X_te_s, y_te = fold_data[fk]
      C_val = c_folds[fk]
      alpha_val = a_folds[fk]

      sort_col = f'MCI_Score_Fold{fk}' if f'MCI_Score_Fold{fk}' in scores_pf.columns else 'MCI_Score'
      top_aa = scores_pf.nlargest(k_val, sort_col)['Feature_Idx'].to_numpy()
      bot_aa = scores_pf.nsmallest(k_val, sort_col)['Feature_Idx'].to_numpy()

      top_idx = expand_aa_indices(top_aa, feat_name)
      bot_idx = expand_aa_indices(bot_aa, feat_name)

      top_fold_scores.append(fit_eval_svm(X_tr_s[:, top_idx], y_tr, X_te_s[:, top_idx], y_te, C_val, alpha_val, seed + fk))
      bot_fold_scores.append(fit_eval_svm(X_tr_s[:, bot_idx], y_tr, X_te_s[:, bot_idx], y_te, C_val, alpha_val, seed + fk))

      for r in range(n_random):
        rand_idx = expand_aa_indices(rand_aa_draws[r], feat_name)
        ram = fit_eval_svm(X_tr_s[:, rand_idx], y_tr, X_te_s[:, rand_idx], y_te, C_val, alpha_val, seed + 1000 * (r + 1) + fk)
        rand_rep_scores[r].append(ram)

    if not top_fold_scores:
      continue

    rep_pair_means = [float(np.mean(rs)) for rs in rand_rep_scores if rs]
    top_mean = float(np.mean(top_fold_scores))
    bot_mean = float(np.mean(bot_fold_scores))
    rand_mean = float(np.mean(rep_pair_means))
    # Empirical percentile: fraction of random draws beaten by top-k
    frac_beats_rand = float(np.mean([top_mean > rm for rm in rep_pair_means]))

    rows.append({
      'Pair': pair_name,
      'Feature': feat_name,
      'K': k_val,
      'TopK_Test_AM': top_mean,
      'TopK_Test_AM_Std': float(np.std(top_fold_scores)),
      'BottomK_Test_AM': bot_mean,
      'BottomK_Test_AM_Std': float(np.std(bot_fold_scores)),
      'RandomK_Test_AM_Mean': rand_mean,
      'RandomK_Test_AM_RepStd': float(np.std(rep_pair_means)),
      'RandomK_Test_AM_MinRep': float(np.min(rep_pair_means)),
      'RandomK_Test_AM_MaxRep': float(np.max(rep_pair_means)),
      'Top_Beats_Rand_Frac': frac_beats_rand,
      'Top_minus_Random': top_mean - rand_mean,
      'Top_minus_Bottom': top_mean - bot_mean,
      'N_Random': n_random,
    })

  return rows


def main():
  parser = argparse.ArgumentParser(description='Matched-hyperparameter Top-K MCI vs. Random-K and Bottom-K on Swiss-Prot-only')
  parser.add_argument('--features', nargs='+', default=['aac', 'dpc', '2oaac', 'tpc', '3oaac'])
  parser.add_argument('--k', type=int, nargs='+', default=[3, 5, 7, 10])
  parser.add_argument('--n-random', type=int, default=30)
  parser.add_argument('--n-jobs', type=int, default=24)
  parser.add_argument('--seed', type=int, default=42)
  args = parser.parse_args()

  os.makedirs(OUT_DIR, exist_ok=True)
  t0 = time.time()

  scores_df = pd.read_csv(os.path.join(RESULTS_DIR, 'feature_importance_scores_swissprot_only.csv'))
  res_sp = pd.read_csv(os.path.join(RESULTS_DIR, 'results_swissprot_only.csv'))
  pairs = list(get_pair_map().keys())

  tasks = []
  for p_idx, pair_name in enumerate(pairs):
    for f_idx, feat_name in enumerate(args.features):
      pf = scores_df[(scores_df['Pair'] == pair_name) & (scores_df['Feature_Group'] == feat_name)].copy()
      rr = res_sp[(res_sp['Pair'] == pair_name) & (res_sp['Feature'] == feat_name)].iloc[0]
      c_folds = ast.literal_eval(rr['Best_C_Folds'])
      a_folds = ast.literal_eval(rr['Best_Alpha_Folds'])
      task_seed = args.seed + 10000 * p_idx + 100 * f_idx
      tasks.append((pair_name, feat_name, pf, c_folds, a_folds, task_seed))

  print(f'Running {len(tasks)} pair-feature tasks ({len(args.k)} ks, n_random={args.n_random}, n_jobs={args.n_jobs})...', flush=True)
  all_rows = Parallel(n_jobs=args.n_jobs)(
    delayed(process_pair_feature)(p, f, pf, cf, af, args.k, args.n_random, s)
    for p, f, pf, cf, af, s in tasks
  )
  flat = [r for sub in all_rows for r in sub]
  merged = pd.DataFrame(flat)

  per_pair_path = os.path.join(OUT_DIR, 'topk_vs_random_swissprot_per_pair.csv')
  merged.to_csv(per_pair_path, index=False)

  sum_rows = []
  for feat_name in args.features:
    for k_val in args.k:
      sub = merged[(merged['Feature'] == feat_name) & (merged['K'] == k_val)].copy()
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
  sum_path = os.path.join(OUT_DIR, 'topk_vs_random_swissprot_summary.csv')
  sum_df.to_csv(sum_path, index=False)

  print(f'\nDone in {time.time() - t0:.1f}s. Saved {per_pair_path} and {sum_path}\n', flush=True)
  pd.set_option('display.max_columns', 25)
  pd.set_option('display.width', 200)
  print(sum_df.to_string(index=False))


if __name__ == '__main__':
  main()
