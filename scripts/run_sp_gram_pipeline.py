import os
import sys
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('BLIS_NUM_THREADS', '1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
os.environ.setdefault('NUMBA_NUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import hashlib
import time
import types
import warnings
import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.config import BASE_DIR, get_all_pairs
from src.features import FEATURE_FUNCS
from src.models.svm import prepare_cv_splits

warnings.filterwarnings('ignore', category=ConvergenceWarning)

COMP_FEATURES = ['aac', 'dpc', '2oaac', 'tpc', '3oaac']
ALL_FEATURES = COMP_FEATURES + ['esmc_600m']
K_VALS = [3, 5, 7, 10]
COARSE_C = np.logspace(-4, 4, 9)
COARSE_ALPHA = [0.1, 0.3, 0.5, 0.7, 0.9]
MAX_ITER = 20000
TOL = 1e-3
SEED = 42


def seq_hash(seq):
  return hashlib.sha256(str(seq).encode('utf-8')).hexdigest()


def load_esmc_lookup(emb_tag='v2_sp_mm95'):
  emb_dir = os.path.join(BASE_DIR, 'saved_embeddings')
  data = np.load(os.path.join(emb_dir, f'esmc_600m_{emb_tag}.npz'))
  emb_matrix = data['embeddings'].astype(np.float64)
  idx_df = pd.read_csv(os.path.join(emb_dir, f'esmc_600m_{emb_tag}_index.csv'))
  hash_to_row = dict(zip(idx_df['seq_hash'], idx_df['row_idx']))
  return emb_matrix, hash_to_row


def expand_aa_indices(aa_idx, feat_name):
  if feat_name in ('2oaac', 'dpc'):
    return [int(i) * 20 + int(j) for i in aa_idx for j in aa_idx]
  if feat_name in ('3oaac', 'tpc'):
    return [
      int(i) * 400 + int(j) * 20 + int(l)
      for i in aa_idx for j in aa_idx for l in aa_idx
    ]
  return [int(i) for i in aa_idx]


def fast_bal_acc(y_true, y_pred):
  m0 = y_true == 0
  m1 = ~m0
  r0 = np.mean(y_pred[m0] == 0) if np.any(m0) else 0.0
  r1 = np.mean(y_pred[m1] == 1) if np.any(m1) else 0.0
  return 0.5 * (float(r0) + float(r1))


def fit_predict_gram(K_tr, y_tr, K_ev, C, alpha, seed):
  with warnings.catch_warnings():
    warnings.filterwarnings('ignore', category=ConvergenceWarning)
    clf = SVC(
      C=float(C),
      kernel='precomputed',
      class_weight={0: float(alpha), 1: float(1.0 - alpha)},
      tol=TOL,
      max_iter=MAX_ITER,
      cache_size=256,
      random_state=seed,
    )
    clf.fit(K_tr, y_tr)
  return clf.predict(K_ev), clf


def tune_and_eval_linear_gram_fold(X_tr_raw, y_tr_raw, X_te_raw, y_te_raw, seed, return_primal=False):
  """Two-stage (C, alpha) inner-CV linear SVC using precomputed Gram matrices."""
  cv_splits = prepare_cv_splits(X_tr_raw, y_tr_raw, scale=True, n_splits=5, random_state=seed)
  gram_folds = []
  for X_itr, y_itr, X_iva, y_iva in cv_splits:
    G_tr = np.ascontiguousarray(X_itr @ X_itr.T, dtype=np.float64)
    G_va = np.ascontiguousarray(X_iva @ X_itr.T, dtype=np.float64)
    gram_folds.append((G_tr, y_itr, G_va, y_iva))
  del cv_splits

  def eval_cands(cands):
    best_s, best_p = -1.0, cands[0]
    for c, a in cands:
      tot = 0.0
      for G_tr, y_itr, G_va, y_iva in gram_folds:
        preds, _ = fit_predict_gram(G_tr, y_itr, G_va, c, a, seed)
        tot += fast_bal_acc(y_iva, preds)
      sc = tot / len(gram_folds)
      if sc > best_s:
        best_s, best_p = sc, (float(c), float(a))
    return best_s, best_p

  s1_cands = [(float(c), float(a)) for c in COARSE_C for a in COARSE_ALPHA]
  best_score, (bC, bA) = eval_cands(s1_cands)

  fine_C = np.logspace(np.log10(bC) - 0.5, np.log10(bC) + 0.5, 3)
  fine_alpha = np.clip(np.linspace(bA - 0.1, bA + 0.1, 3), 0.05, 0.95)
  s2_cands = [(float(c), float(a)) for c in fine_C for a in fine_alpha]
  s2_score, s2_params = eval_cands(s2_cands)
  if s2_score > best_score:
    best_score, (bC, bA) = s2_score, s2_params

  scaler_out = StandardScaler()
  X_tr_s = scaler_out.fit_transform(np.asarray(X_tr_raw, dtype=np.float64))
  X_te_s = scaler_out.transform(np.asarray(X_te_raw, dtype=np.float64))
  G_out_tr = np.ascontiguousarray(X_tr_s @ X_tr_s.T, dtype=np.float64)
  G_out_te = np.ascontiguousarray(X_te_s @ X_tr_s.T, dtype=np.float64)
  y_te_pred, clf_out = fit_predict_gram(G_out_tr, y_tr_raw, G_out_te, bC, bA, seed)
  y_tr_pred = clf_out.predict(G_out_tr)

  res = {
    'Best_C': float(bC),
    'Best_Alpha': float(bA),
    'Val_Balanced_Accuracy': float(best_score),
    'Train_Balanced_Accuracy': float(balanced_accuracy_score(y_tr_raw, y_tr_pred)),
    'Test_Balanced_Accuracy': float(balanced_accuracy_score(y_te_raw, y_te_pred)),
  }
  if return_primal:
    # Exact primal weight vector from dual support vectors (verified against decision_function)
    w = np.asarray(clf_out.dual_coef_[0] @ X_tr_s[clf_out.support_], dtype=np.float64)
    df_primal = X_te_s @ w + float(clf_out.intercept_[0])
    df_dual = clf_out.decision_function(G_out_te)
    if not np.allclose(df_primal, df_dual, rtol=1e-4, atol=1e-4):
      raise RuntimeError(f'Primal/dual decision mismatch: max diff {np.max(np.abs(df_primal - df_dual)):.3e}')
    holder = types.SimpleNamespace(
      named_steps={
        'standardscaler': scaler_out,
        'svc': types.SimpleNamespace(
          coef_=w[None, :],
          intercept_=np.asarray(clf_out.intercept_, dtype=np.float64),
        ),
      }
    )
    res['Model'] = holder
    res['Coef'] = w
  return res


def run_ablation_fold_batch(pair_name, feat_name, npy_path, y_all, folds_arr, tasks_for_feat, seed):
  """Runs a batch of (k, fold, rep, aa_idx, run_seed) tasks loading memory-mapped X_all."""
  X_all = np.load(npy_path, mmap_mode='r')
  out = []
  for k_val, fk, rep_id, aa_idx, run_seed in tasks_for_feat:
    tr_idx = np.where(folds_arr != fk)[0]
    te_idx = np.where(folds_arr == fk)[0]
    if len(tr_idx) == 0 or len(te_idx) == 0:
      continue
    feat_idx = expand_aa_indices(aa_idx, feat_name)
    r = tune_and_eval_linear_gram_fold(
      X_all[tr_idx][:, feat_idx], y_all[tr_idx],
      X_all[te_idx][:, feat_idx], y_all[te_idx],
      seed=run_seed, return_primal=False,
    )
    out.append({
      'Pair': pair_name,
      'Feature': feat_name,
      'K': int(k_val),
      'Fold': int(fk),
      'Rep': int(rep_id),
      'Test_AM': r['Test_Balanced_Accuracy'],
      'Val_AM': r['Val_Balanced_Accuracy'],
      'Best_C': r['Best_C'],
      'Best_Alpha': r['Best_Alpha'],
    })
  return out


def main():
  t_all = time.time()
  splits_dir = os.path.join(BASE_DIR, 'datasets_v2', 'sp_mm95_splits')
  src_fi = os.path.join(BASE_DIR, 'saved_results', 'v2_sp_mm95', 'feature_importance_scores.csv')
  out_dir = os.path.join(BASE_DIR, 'saved_results', 'v2_sp_mm95_gram')
  val_dir = os.path.join(out_dir, 'validation')
  cache_dir = os.path.join(out_dir, '_feat_cache')
  models_dir = os.path.join(BASE_DIR, 'saved_classifiers_v2_sp_mm95_gram')
  os.makedirs(val_dir, exist_ok=True)
  os.makedirs(cache_dir, exist_ok=True)
  os.makedirs(models_dir, exist_ok=True)

  pairs = get_all_pairs()
  scores_df = pd.read_csv(src_fi)
  esmc_matrix, esmc_hash_to_row = load_esmc_lookup('v2_sp_mm95')
  print(f'Loaded ESM-C embeddings: {esmc_matrix.shape} | FI rows: {len(scores_df)}', flush=True)

  # =========================================================================
  # STAGE 1: Full 24-pair linear Gram SVC (5 comp features + ESM-C 600M) + AFS
  # =========================================================================
  print('\n=== [1/3] FULL 24-PAIR LINEAR GRAM SVC BENCHMARK (6 features) ===', flush=True)
  t_s1 = time.time()
  comp_rows = []
  esmc_rows = []
  feat_wall_s = {f: 0.0 for f in ALL_FEATURES}
  pair_feat_cache = {}
  pair_meta = {}

  for p_idx, (_, fam1, fam2) in enumerate(pairs, 1):
    pair_name = f'{fam1}_vs_{fam2}'
    df = pd.read_csv(os.path.join(splits_dir, f'{pair_name}_folds.csv')).dropna(subset=['Sequence']).reset_index(drop=True)
    y_all = (df['Family'] == fam2).astype(int).to_numpy()
    folds_arr = df['Fold'].to_numpy()
    seqs = df['Sequence'].tolist()
    pair_meta[pair_name] = (y_all, folds_arr, len(df))

    for feat_name in ALL_FEATURES:
      tf0 = time.time()
      if feat_name == 'esmc_600m':
        row_idx = [esmc_hash_to_row[seq_hash(s)] for s in seqs]
        X_all = esmc_matrix[row_idx].copy()
      else:
        fn = FEATURE_FUNCS[feat_name]
        X_all = np.array([fn(s) for s in seqs], dtype=np.float64)
        npy_path = os.path.join(cache_dir, f'{pair_name}__{feat_name}.npy')
        np.save(npy_path, X_all)
        pair_feat_cache[(pair_name, feat_name)] = npy_path

      need_primal = (feat_name == 'aac')
      fres = Parallel(n_jobs=5, prefer='processes')(
        delayed(tune_and_eval_linear_gram_fold)(
          X_all[folds_arr != s], y_all[folds_arr != s],
          X_all[folds_arr == s], y_all[folds_arr == s],
          SEED + s, need_primal,
        )
        for s in range(5)
      )
      elapsed_pf = time.time() - tf0
      feat_wall_s[feat_name] += elapsed_pf

      if need_primal:
        pdir = os.path.join(models_dir, pair_name)
        os.makedirs(pdir, exist_ok=True)
        splits_dict = {s: fres[s]['Model'] for s in range(5)}
        joblib.dump(splits_dict, os.path.join(pdir, 'aac_all_splits.pkl'))

      vals_tr = [r['Train_Balanced_Accuracy'] for r in fres]
      vals_va = [r['Val_Balanced_Accuracy'] for r in fres]
      vals_te = [r['Test_Balanced_Accuracy'] for r in fres]
      cs = [r['Best_C'] for r in fres]
      als = [r['Best_Alpha'] for r in fres]

      row = {
        'Pair': pair_name,
        'Feature': feat_name,
        'Best_C': float(np.median(cs)),
        'Best_Alpha': float(np.mean(als)),
        'Best_C_Folds': str([round(c, 5) for c in cs]),
        'Best_Alpha_Folds': str([round(a, 2) for a in als]),
        'Test_Balanced_Accuracy_Folds': str([round(v, 4) for v in vals_te]),
        'Train_Balanced_Accuracy': float(np.mean(vals_tr)),
        'Train_Balanced_Accuracy_Std': float(np.std(vals_tr)),
        'Val_Balanced_Accuracy': float(np.mean(vals_va)),
        'Val_Balanced_Accuracy_Std': float(np.std(vals_va)),
        'Test_Balanced_Accuracy': float(np.mean(vals_te)),
        'Test_Balanced_Accuracy_Std': float(np.std(vals_te)),
        'Elapsed_s': float(elapsed_pf),
      }
      if feat_name == 'esmc_600m':
        esmc_rows.append(row)
      else:
        comp_rows.append(row)

    print(f'  [{p_idx:2d}/24] {pair_name:<44} n={len(df):4d} done', flush=True)

  lin_df = pd.DataFrame(comp_rows)
  esmc_df = pd.DataFrame(esmc_rows)
  lin_df.to_csv(os.path.join(out_dir, 'results_linear_svm.csv'), index=False)
  esmc_df.to_csv(os.path.join(out_dir, 'results_esmc.csv'), index=False)
  print(f'Stage 1 DONE in {time.time() - t_s1:.1f}s!', flush=True)
  for f in ALL_FEATURES:
    src = esmc_df if f == 'esmc_600m' else lin_df[lin_df['Feature'] == f]
    s = src['Test_Balanced_Accuracy']
    print(f'  {f:10s}: {s.mean():.4f}±{s.std(ddof=0):.4f} min={s.min():.4f} >=0.90:{(s>=0.90).sum():2d} wall={feat_wall_s[f]:.1f}s', flush=True)

  # =========================================================================
  # STAGE 2: Top-k MCI evaluation (24 pairs x 5 features x 4 k = 480 rows)
  # =========================================================================
  print('\n=== [2/3] TOP-K MCI LINEAR GRAM SVC (480 rows) ===', flush=True)
  t_s2 = time.time()
  topk_tasks_by_pf = {}
  for p_idx, (_, fam1, fam2) in enumerate(pairs):
    pair_name = f'{fam1}_vs_{fam2}'
    for f_idx, feat_name in enumerate(COMP_FEATURES):
      pf = scores_df[(scores_df['Pair'] == pair_name) & (scores_df['Feature_Group'] == feat_name)]
      tlist = []
      for k_idx, k_val in enumerate(K_VALS):
        for fk in range(5):
          col = f'MCI_Score_Fold{fk}' if f'MCI_Score_Fold{fk}' in pf.columns else 'MCI_Score'
          top_idx = pf.nlargest(k_val, col)['Feature_Idx'].to_numpy()
          tlist.append((k_val, fk, 999, top_idx, SEED + fk))
      topk_tasks_by_pf[(pair_name, feat_name)] = tlist

  out_s2 = Parallel(n_jobs=30, prefer='processes')(
    delayed(run_ablation_fold_batch)(
      p, f, pair_feat_cache[(p, f)], pair_meta[p][0], pair_meta[p][1], tlist, SEED
    )
    for (p, f), tlist in topk_tasks_by_pf.items()
  )
  s2_raw = pd.DataFrame([r for sub in out_s2 for r in sub])
  topk_rows = []
  for (p, f, k), grp in s2_raw.groupby(['Pair', 'Feature', 'K']):
    vals = grp.sort_values('Fold')['Test_AM'].to_numpy()
    vvals = grp.sort_values('Fold')['Val_AM'].to_numpy()
    pf_s = scores_df[(scores_df['Pair'] == p) & (scores_df['Feature_Group'] == f)]
    aas_folds = []
    for fk in range(5):
      col = f'MCI_Score_Fold{fk}' if f'MCI_Score_Fold{fk}' in pf_s.columns else 'MCI_Score'
      aas_folds.append(pf_s.nlargest(int(k), col)['Amino_Acid'].tolist())
    topk_rows.append({
      'Pair': p,
      'Feature': f,
      'K': int(k),
      'Metric': 'mci',
      'TopK_AAs_Folds': str(aas_folds),
      'Test_Balanced_Accuracy_Folds': str([round(float(v), 4) for v in vals]),
      'Val_Balanced_Accuracy': float(np.mean(vvals)),
      'Test_Balanced_Accuracy': float(np.mean(vals)),
      'Test_Balanced_Accuracy_Std': float(np.std(vals)),
    })
  topk_df = pd.DataFrame(topk_rows)
  topk_df.to_csv(os.path.join(out_dir, 'topk_mci_results.csv'), index=False)
  print(f'Stage 2 DONE in {time.time() - t_s2:.1f}s ({len(topk_df)} rows)!', flush=True)

  # =========================================================================
  # STAGE 3: Tuned top-k vs random-k (30 draws) / bottom-k (74,400 grid searches)
  # =========================================================================
  print('\n=== [3/3] TUNED TOP-K VS RANDOM-K / BOTTOM-K (74,400 grid searches, 30 cores) ===', flush=True)
  t_s3 = time.time()
  n_random = 30
  batches = []
  # Exact same seeds/draws as run_topk_vs_random_tuned_swissprot.py
  for p_idx, (_, fam1, fam2) in enumerate(pairs):
    pair_name = f'{fam1}_vs_{fam2}'
    n_rows = pair_meta[pair_name][2]
    for f_idx, feat_name in enumerate(COMP_FEATURES):
      pf = scores_df[(scores_df['Pair'] == pair_name) & (scores_df['Feature_Group'] == feat_name)]
      small_batch = []
      for k_idx, k_val in enumerate(K_VALS):
        base_seed = SEED + 100000 * p_idx + 1000 * f_idx + 10 * k_idx
        rng = np.random.default_rng(base_seed)
        rand_draws = [rng.choice(20, size=k_val, replace=False) for _ in range(n_random)]
        bot_dict = {}
        for fk in range(5):
          col = f'MCI_Score_Fold{fk}' if f'MCI_Score_Fold{fk}' in pf.columns else 'MCI_Score'
          bot_dict[fk] = pf.nsmallest(k_val, col)['Feature_Idx'].to_numpy()
        if n_rows > 1000:
          # Fine-grained batches of ~10 subset-folds for balanced 30-core load
          items = []
          for fk in range(5):
            items.append((k_val, fk, -1, bot_dict[fk], base_seed + fk))
            for r, draw in enumerate(rand_draws):
              items.append((k_val, fk, r, draw, base_seed + 1000 * (r + 1) + fk))
          for start in range(0, len(items), 10):
            batches.append((n_rows, pair_name, feat_name, items[start:start + 10]))
        else:
          for fk in range(5):
            small_batch.append((k_val, fk, -1, bot_dict[fk], base_seed + fk))
            for r, draw in enumerate(rand_draws):
              small_batch.append((k_val, fk, r, draw, base_seed + 1000 * (r + 1) + fk))
      if small_batch:
        batches.append((n_rows, pair_name, feat_name, small_batch))

  # Sort heaviest first (LPT scheduling) so zero tail bubbles!
  batches.sort(key=lambda x: -x[0])
  print(f'  Total batches: {len(batches)} (LPT-ordered on 30 cores)', flush=True)
  raw_path = os.path.join(val_dir, 'topk_vs_random_tuned_raw_folds.csv')
  all_raw = []
  # Process in 4 waves to avoid huge IPC spikes & save checkpoints
  wave_sz = max(1, (len(batches) + 3) // 4)
  for w_idx, start in enumerate(range(0, len(batches), wave_sz), 1):
    wave = batches[start:start + wave_sz]
    out_w = Parallel(n_jobs=30, prefer='processes')(
      delayed(run_ablation_fold_batch)(
        p, f, pair_feat_cache[(p, f)], pair_meta[p][0], pair_meta[p][1], tlist, SEED
      )
      for _, p, f, tlist in wave
    )
    for sub in out_w:
      all_raw.extend(sub)
    pd.DataFrame(all_raw).to_csv(raw_path, index=False)
    print(f'  Wave {w_idx}/4 done: {len(all_raw)} rows saved ({time.time() - t_s3:.1f}s elapsed)', flush=True)

  raw_df = pd.DataFrame(all_raw)
  # Aggregate per-pair and summary
  pp_rows = []
  for (pair_name, feat_name, k_val), grp in raw_df.groupby(['Pair', 'Feature', 'K']):
    bot_g = grp[grp['Rep'] == -1]['Test_AM']
    rand_g = grp[grp['Rep'] >= 0].groupby('Rep')['Test_AM'].mean()
    pp_rows.append({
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
  res_df = pd.DataFrame(pp_rows)
  tk_sub = topk_df[['Pair', 'Feature', 'K', 'Test_Balanced_Accuracy']].rename(
    columns={'Test_Balanced_Accuracy': 'TopK_Test_AM'}
  )
  merged = res_df.merge(tk_sub, on=['Pair', 'Feature', 'K'], how='left')
  merged['Top_minus_Random'] = merged['TopK_Test_AM'] - merged['RandomK_Test_AM_Mean']
  merged['Top_minus_Bottom'] = merged['TopK_Test_AM'] - merged['BottomK_Test_AM']
  merged.to_csv(os.path.join(val_dir, 'topk_vs_random_tuned_swissprot_per_pair.csv'), index=False)

  sum_rows = []
  for feat_name in COMP_FEATURES:
    for k_val in K_VALS:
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
  sum_df.to_csv(os.path.join(val_dir, 'topk_vs_random_tuned_swissprot_summary.csv'), index=False)
  import shutil
  shutil.rmtree(cache_dir, ignore_errors=True)
  print(f'Stage 3 DONE in {time.time() - t_s3:.1f}s!', flush=True)
  print(f'\n=== ALL 3 STAGES COMPLETE in {time.time() - t_all:.1f}s -> {out_dir} ===', flush=True)


if __name__ == '__main__':
  main()
