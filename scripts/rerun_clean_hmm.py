import os
import sys
os.environ.setdefault('OMP_NUM_THREADS', '4')
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import shutil
import time
import numpy as np
import pandas as pd

from src.config import (
  RESULTS_DIR, SWISSPROT_SPLITS_DIR, DATASET_DIR,
  MODELS_HMM_SWISSPROT_DIR, get_all_pairs
)
from src.models.hmm import evaluate_hmm_split


def _run_one_split(args_tuple):
  df_tr0, df_tr1, df_te0, df_te1, s, fam1, fam2, pair_out, threads, seed, use_max = args_tuple
  res = evaluate_hmm_split(
    df_tr0, df_tr1, df_te0, df_te1, split_idx=s, fam1=fam1, fam2=fam2,
    out_dir=pair_out, threads=threads, redo=True, seed=seed + s,
    n_inner_splits=5, use_max=use_max, return_preds=True
  )
  return s, res


def calc_mean_std(arr):
  valid = [x for x in arr if pd.notna(x)]
  if not valid:
    return np.nan, np.nan
  m = float(np.mean(valid))
  s = float(np.std(valid)) if len(valid) > 1 else 0.0
  return m, s


def main():
  parser = argparse.ArgumentParser(description='Clean zero-cache inner-CV Profile HMM re-run')
  parser.add_argument('--dataset', choices=['swissprot', 'full'], default='swissprot')
  parser.add_argument('--splits-dir', type=str, default=None, help='Optional override directory containing {pair}_folds.csv')
  parser.add_argument('--results-file', type=str, default=None, help='Optional override path for results CSV')
  parser.add_argument('--audit-csv', type=str, default=None, help='Optional override path for HMM audit CSV')
  parser.add_argument('--models-dir', type=str, default=None, help='Optional override directory for saved HMM models')
  parser.add_argument('--pair', type=str, default=None)
  parser.add_argument('--threads', type=int, default=4)
  parser.add_argument('--fold-workers', type=int, default=1, help='Parallel outer-fold workers (e.g., 5 with --threads 6 on 32 cores)')
  parser.add_argument('--resume', action='store_true', help='Skip pairs already present in audit CSV')
  parser.add_argument('--n-splits', type=int, default=5)
  parser.add_argument('--seed', type=int, default=42)
  parser.add_argument('--use-max', action='store_true', default=None)
  args = parser.parse_args()

  if args.dataset == 'swissprot':
    splits_dir = SWISSPROT_SPLITS_DIR
    results_file = os.path.join(RESULTS_DIR, 'results_swissprot_only.csv')
    out_models_base = MODELS_HMM_SWISSPROT_DIR
    audit_csv = os.path.join(RESULTS_DIR, 'validation', 'clean_hmm_swissprot.csv')
    use_max = True if args.use_max is None else args.use_max
  else:
    splits_dir = os.path.join(DATASET_DIR, 'species_splits')
    results_file = os.path.join(RESULTS_DIR, 'results.csv')
    out_models_base = os.path.join(os.path.dirname(RESULTS_DIR), 'saved_classifiers_hmm')
    audit_csv = os.path.join(RESULTS_DIR, 'validation', 'clean_hmm_full.csv')
    use_max = False if args.use_max is None else args.use_max

  if args.splits_dir is not None:
    splits_dir = args.splits_dir
  if args.results_file is not None:
    results_file = args.results_file
  if args.audit_csv is not None:
    audit_csv = args.audit_csv
  if args.models_dir is not None:
    out_models_base = args.models_dir

  os.makedirs(os.path.dirname(os.path.abspath(audit_csv)), exist_ok=True)
  os.makedirs(os.path.dirname(os.path.abspath(results_file)), exist_ok=True)
  os.makedirs(out_models_base, exist_ok=True)

  # Archive existing results CSV once before updating
  if os.path.exists(results_file):
    arch_dir = os.path.join(RESULTS_DIR, 'archive_stale_hmm')
    os.makedirs(arch_dir, exist_ok=True)
    arch_path = os.path.join(arch_dir, os.path.basename(results_file))
    if not os.path.exists(arch_path) and os.path.dirname(os.path.abspath(results_file)) == os.path.abspath(RESULTS_DIR):
      shutil.copy2(results_file, arch_path)
      print(f'Archived previous results to {arch_path}', flush=True)
    df_res = pd.read_csv(results_file)
    old_hmm = df_res[df_res['Feature'] == 'profile_hmm'].set_index('Pair')['Test_Balanced_Accuracy'].to_dict() if len(df_res) else {}
    existing = df_res.to_dict('records')
  else:
    old_hmm = {}
    existing = []

  pairs = get_all_pairs()
  if args.pair:
    pairs = [p for p in pairs if f'{p[1]}_vs_{p[2]}' == args.pair]

  audit_rows = []
  done_pairs = set()
  if args.resume and os.path.exists(audit_csv):
    prev_adf = pd.read_csv(audit_csv)
    audit_rows = prev_adf.to_dict('records')
    done_pairs = set(prev_adf['Pair'].astype(str).tolist())
    print(f'Resuming: skipping {len(done_pairs)} completed pair(s) from {audit_csv}', flush=True)

  t_all = time.time()
  print(f'Clean inner-CV HMM run: dataset={args.dataset}, pairs={len(pairs)}, fold_workers={args.fold_workers}, threads={args.threads}, use_max={use_max}\n', flush=True)

  for idx, (_, fam1, fam2) in enumerate(pairs, 1):
    pair_name = f'{fam1}_vs_{fam2}'
    if pair_name in done_pairs:
      print(f'[{idx:2d}/{len(pairs)}] {pair_name:<45} SKIPPED (already in audit CSV)', flush=True)
      continue
    csv_path = os.path.join(splits_dir, f'{pair_name}_folds.csv')
    df = pd.read_csv(csv_path).dropna(subset=['Sequence']).reset_index(drop=True)
    pair_out = os.path.join(out_models_base, pair_name)
    os.makedirs(pair_out, exist_ok=True)

    t0 = time.time()
    val_accs, val_bals, val_f1s = [], [], []
    te_accs, te_bals, te_f1s = [], [], []
    sp_accs, sp_bals, sp_f1s = [], [], []
    thetas, stypes, gammas, miss_tot = [], [], [], 0

    tasks = []
    for s in range(args.n_splits):
      tr_m = df['Fold'] != s
      te_m = df['Fold'] == s
      tr0 = df[tr_m & (df['Family'] == fam1)].reset_index(drop=True)
      tr1 = df[tr_m & (df['Family'] == fam2)].reset_index(drop=True)
      te0 = df[te_m & (df['Family'] == fam1)].reset_index(drop=True)
      te1 = df[te_m & (df['Family'] == fam2)].reset_index(drop=True)
      tasks.append((tr0, tr1, te0, te1, s, fam1, fam2, pair_out, args.threads, args.seed, use_max))

    split_results = {}
    if args.fold_workers > 1:
      with ProcessPoolExecutor(max_workers=min(args.fold_workers, len(tasks))) as ex:
        futs = [ex.submit(_run_one_split, t) for t in tasks]
        for fut in as_completed(futs):
          s_idx, res = fut.result()
          split_results[s_idx] = res
    else:
      for t in tasks:
        s_idx, res = _run_one_split(t)
        split_results[s_idx] = res

    pred_frames = []
    for s in range(args.n_splits):
      res = split_results.get(s)
      if res is None:
        continue
      if len(res) == 11:
        te_a, te_b, te_f, sp_a, sp_b, sp_f, v_a, v_b, v_f, bp, pdf = res
        pred_frames.append(pdf)
      else:
        te_a, te_b, te_f, sp_a, sp_b, sp_f, v_a, v_b, v_f, bp = res
      te_accs.append(te_a); te_bals.append(te_b); te_f1s.append(te_f)
      val_accs.append(v_a); val_bals.append(v_b); val_f1s.append(v_f)
      if pd.notna(sp_b):
        sp_accs.append(sp_a); sp_bals.append(sp_b); sp_f1s.append(sp_f)
      thetas.append(round(float(bp['theta']), 3))
      stypes.append(bp['score_type'])
      gammas.append(bp['gamma'])
      miss_tot += int(bp.get('test_miss_both', 0))

    if pred_frames:
      pred_dir = os.path.join(os.path.dirname(os.path.abspath(results_file)), 'test_preds')
      os.makedirs(pred_dir, exist_ok=True)
      pd.concat(pred_frames, ignore_index=True).to_csv(os.path.join(pred_dir, f'{pair_name}__profile_hmm.csv'), index=False)

    m_te_acc, s_te_acc = calc_mean_std(te_accs)
    m_te_bal, s_te_bal = calc_mean_std(te_bals)
    m_te_f1, s_te_f1 = calc_mean_std(te_f1s)
    m_v_acc, s_v_acc = calc_mean_std(val_accs)
    m_v_bal, s_v_bal = calc_mean_std(val_bals)
    m_v_f1, s_v_f1 = calc_mean_std(val_f1s)
    m_sp_acc, s_sp_acc = calc_mean_std(sp_accs)
    m_sp_bal, s_sp_bal = calc_mean_std(sp_bals)
    m_sp_f1, s_sp_f1 = calc_mean_std(sp_f1s)
    m_th, _ = calc_mean_std(thetas)
    old_v = old_hmm.get(pair_name, np.nan)
    elapsed = time.time() - t0

    row = {
      'Pair': pair_name,
      'Feature': 'profile_hmm',
      'Best_C': np.nan,
      'Best_Alpha': m_th,
      'Best_C_Folds': '',
      'Best_Alpha_Folds': str(thetas),
      'Test_Balanced_Accuracy_Folds': str([round(float(x), 4) for x in te_bals]),
      'Train_Accuracy': m_v_acc,
      'Train_Accuracy_Std': s_v_acc,
      'Train_Balanced_Accuracy': m_v_bal,
      'Train_Balanced_Accuracy_Std': s_v_bal,
      'Train_Macro_F1': m_v_f1,
      'Train_Macro_F1_Std': s_v_f1,
      'Val_Accuracy': m_v_acc,
      'Val_Accuracy_Std': s_v_acc,
      'Val_Balanced_Accuracy': m_v_bal,
      'Val_Balanced_Accuracy_Std': s_v_bal,
      'Val_Macro_F1': m_v_f1,
      'Val_Macro_F1_Std': s_v_f1,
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
      'Species_Matched_Test_Macro_F1_Std': s_sp_f1,
    }
    existing = [r for r in existing if not (r['Pair'] == pair_name and r['Feature'] == 'profile_hmm')]
    existing.append(row)
    pd.DataFrame(existing).to_csv(results_file, index=False)

    audit_rows.append({
      'Pair': pair_name,
      'N': len(df),
      'Old_Test_AM': old_v,
      'Clean_Test_AM': m_te_bal,
      'Clean_Test_AM_Std': s_te_bal,
      'Delta': m_te_bal - old_v if pd.notna(old_v) else np.nan,
      'Val_AM': m_v_bal,
      'Miss_Both': miss_tot,
      'Thetas': str(thetas),
      'ScoreTypes': str(stypes),
      'Gammas': str(gammas),
      'Elapsed_s': elapsed,
    })
    pd.DataFrame(audit_rows).to_csv(audit_csv, index=False)

    print(f'[{idx:2d}/{len(pairs)}] {pair_name:<45} n={len(df):5d} | '
          f'old={old_v:.4f} -> clean={m_te_bal:.4f}±{s_te_bal:.4f} (Δ={m_te_bal-old_v:+.4f}) '
          f'| val={m_v_bal:.4f} miss={miss_tot} ({elapsed:.1f}s)', flush=True)

  adf = pd.DataFrame(audit_rows)
  v = adf['Clean_Test_AM'].to_numpy()
  print(f'\nDone in {time.time() - t_all:.1f}s -> {results_file} & {audit_csv}')
  print(f'Summary ({args.dataset}): mean={v.mean():.4f} ± {v.std(ddof=0):.4f} | min={v.min():.4f} | '
        f'>=0.85: {(v>=0.85).sum()}/{len(v)} | >=0.90: {(v>=0.90).sum()}/{len(v)} | >=0.95: {(v>=0.95).sum()}/{len(v)}')


if __name__ == '__main__':
  main()
