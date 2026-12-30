import os
import sys
import json
import shutil
import tempfile
import subprocess
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from src.config import HMM_TEMP_DIR

# Ensure current environment bin and CONDA_PREFIX bin are on PATH for clustalo and hmmer
candidates = [os.path.join(sys.prefix, 'bin')]
conda_prefix = os.environ.get('CONDA_PREFIX')
if conda_prefix:
  candidates.append(os.path.join(conda_prefix, 'bin'))

for b in candidates:
  if os.path.exists(b) and b not in os.environ.get('PATH', ''):
    os.environ['PATH'] = f"{b}:{os.environ.get('PATH', '')}"

os.makedirs(HMM_TEMP_DIR, exist_ok=True)


def write_fasta(df, out_path):
  """Write sequences using unique UniProt Entry IDs to prevent silent index misalignment."""
  seen = set()
  with open(out_path, 'w') as f:
    for idx, row in df.iterrows():
      seq = row['Sequence']
      if pd.isna(seq) or len(str(seq).strip()) == 0:
        continue
      if 'Entry' in df.columns and pd.notna(row['Entry']):
        rec_id = str(row['Entry']).strip()
      else:
        rec_id = f"seq_{idx}"
      if rec_id in seen:
        raise ValueError(f"Duplicate FASTA ID '{rec_id}' encountered while writing {out_path}")
      seen.add(rec_id)
      f.write(f">{rec_id}\n{str(seq).strip()}\n")


def _record_ids(df):
  ids = []
  for idx, row in df.iterrows():
    seq = row['Sequence']
    if pd.isna(seq) or len(str(seq).strip()) == 0:
      continue
    if 'Entry' in df.columns and pd.notna(row['Entry']):
      ids.append(str(row['Entry']).strip())
    else:
      ids.append(f"seq_{idx}")
  return ids


def get_hmm_length(hmm_path):
  """Extracts consensus model length (LENG) from an HMM file."""
  if not os.path.exists(hmm_path):
    return 1
  with open(hmm_path, 'r') as f:
    for line in f:
      if line.startswith('LENG'):
        parts = line.split()
        if len(parts) >= 2:
          try:
            return int(parts[1])
          except ValueError:
            return 1
  return 1


def parse_hmmsearch_all(tblout_path):
  """Parses both full sequence bit score (col 5) and best 1-domain bit score (col 8)."""
  full_scores = {}
  dom_scores = {}
  if not os.path.exists(tblout_path):
    return full_scores, dom_scores
  with open(tblout_path, 'r') as f:
    for line in f:
      if line.startswith('#'):
        continue
      parts = line.split()
      if len(parts) <= 8:
        continue
      target_name = parts[0]
      try:
        s_full = float(parts[5])
        s_dom = float(parts[8])
      except ValueError:
        continue
      if target_name not in full_scores or s_full > full_scores[target_name]:
        full_scores[target_name] = s_full
      if target_name not in dom_scores or s_dom > dom_scores[target_name]:
        dom_scores[target_name] = s_dom
  return full_scores, dom_scores


def _build_hmm(df_train, fa_path, aln_path, hmm_path, threads, seed):
  write_fasta(df_train, fa_path)
  subprocess.run(
    ['clustalo', '-i', fa_path, '-o', aln_path, f'--threads={threads}', '--force'],
    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
  )
  subprocess.run(
    ['hmmbuild', '--seed', str(seed), '--cpu', str(threads), hmm_path, aln_path],
    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
  )
  return get_hmm_length(hmm_path)


def _search_hmm(hmm_path, query_fa, tblout_path, threads, seed, use_max=False):
  cmd = ['hmmsearch', '--seed', str(seed), '--noali', '--cpu', str(threads)]
  if use_max:
    cmd.append('--max')
  else:
    cmd.extend(['-E', '1000', '--domE', '1000'])
  cmd.extend(['--tblout', tblout_path, hmm_path, query_fa])
  subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
  return parse_hmmsearch_all(tblout_path)


def _predict_from_scores(rec_ids, d1, d2, norm1, norm2, theta, default_class):
  preds = np.empty(len(rec_ids), dtype=int)
  for i, rid in enumerate(rec_ids):
    s1 = d1.get(rid, None)
    s2 = d2.get(rid, None)
    if s1 is None and s2 is None:
      preds[i] = default_class
    elif s1 is None:
      preds[i] = 1
    elif s2 is None:
      preds[i] = 0
    else:
      preds[i] = 0 if ((s1 / norm1) - (s2 / norm2)) > theta else 1
  return preds


def tune_decision_hyperparams_oof(oof_records):
  """
  Tunes (score_type, gamma, theta) strictly on out-of-fold inner-CV predictions.
  Each element of oof_records is a dict with keys:
    ids, y, full1, dom1, full2, dom2, m1, m2, default_class
  Maximises mean inner-fold balanced accuracy (AM score).
  Ties break toward smallest |theta|, gamma=0.0, score_type='full'.
  """
  best_bal = -1.0
  best_params = {'score_type': 'full', 'gamma': 0.0, 'theta': 0.0}
  best_acc = 0.5
  best_f1 = 0.5

  for stype in ['full', 'dom']:
    for gamma in [0.0, 1.0]:
      # Collect all finite OOF score differences for threshold grid construction
      finite_diffs = []
      for rec in oof_records:
        d1 = rec['full1'] if stype == 'full' else rec['dom1']
        d2 = rec['full2'] if stype == 'full' else rec['dom2']
        n1 = float(rec['m1'] ** gamma)
        n2 = float(rec['m2'] ** gamma)
        for rid in rec['ids']:
          s1 = d1.get(rid, None)
          s2 = d2.get(rid, None)
          if s1 is not None and s2 is not None:
            finite_diffs.append((s1 / n1) - (s2 / n2))

      if finite_diffs:
        arr = np.asarray(finite_diffs, dtype=float)
        low = float(np.percentile(arr, 2)) - 5.0
        high = float(np.percentile(arr, 98)) + 5.0
        grid = np.unique(np.concatenate([np.linspace(low, high, 201), [0.0]]))
      else:
        grid = np.array([0.0])

      for th in grid:
        bals = []
        accs = []
        f1s = []
        for rec in oof_records:
          d1 = rec['full1'] if stype == 'full' else rec['dom1']
          d2 = rec['full2'] if stype == 'full' else rec['dom2']
          n1 = float(rec['m1'] ** gamma)
          n2 = float(rec['m2'] ** gamma)
          preds = _predict_from_scores(rec['ids'], d1, d2, n1, n2, float(th), rec['default_class'])
          bals.append(balanced_accuracy_score(rec['y'], preds))
          accs.append(accuracy_score(rec['y'], preds))
          f1s.append(f1_score(rec['y'], preds, average='macro'))

        mean_bal = float(np.mean(bals))
        is_better = (
          mean_bal > best_bal + 1e-12
          or (abs(mean_bal - best_bal) <= 1e-12 and abs(th) < abs(best_params['theta']) - 1e-12)
          or (abs(mean_bal - best_bal) <= 1e-12 and abs(abs(th) - abs(best_params['theta'])) <= 1e-12 and gamma < best_params['gamma'])
          or (abs(mean_bal - best_bal) <= 1e-12 and abs(abs(th) - abs(best_params['theta'])) <= 1e-12 and gamma == best_params['gamma'] and stype == 'full' and best_params['score_type'] != 'full')
        )
        if is_better:
          best_bal = mean_bal
          best_acc = float(np.mean(accs))
          best_f1 = float(np.mean(f1s))
          best_params = {'score_type': stype, 'gamma': float(gamma), 'theta': float(th)}

  return best_params, best_acc, best_bal, best_f1


def evaluate_hmm_split(
  df_train1, df_train2, df_test1, df_test2, split_idx, fam1, fam2,
  out_dir=None, temp_dir=None, threads=4, redo=True, seed=42,
  n_inner_splits=5, use_max=True, return_preds=False
):
  """
  Leakage-free, zero-stale-cache Profile HMM evaluation:
  1. Uses a fresh TemporaryDirectory per split so stale alignments/tblouts can never be reused.
  2. Uses unique UniProt Entry IDs in all FASTA/HMMER calls.
  3. Tunes (score_type, gamma, theta) strictly via inner stratified CV (OOF validation scores).
  4. Rebuilds final class HMMs on the complete outer training fold and evaluates on outer test fold.
  Returns:
    (te_acc, te_bal, te_f1, sp_acc, sp_bal, sp_f1, val_acc, val_bal, val_f1, best_params)
  """
  if len(df_test1) == 0 or len(df_test2) == 0:
    return None

  if out_dir is not None:
    os.makedirs(out_dir, exist_ok=True)

  with tempfile.TemporaryDirectory(prefix=f"hmm_{fam1}_{fam2}_s{split_idx}_") as work_dir:
    # -------------------------------------------------------------
    # 1. Inner stratified CV for (score_type, gamma, theta)
    # -------------------------------------------------------------
    train_df = pd.concat([df_train1, df_train2], ignore_index=True)
    y_train = np.array([0] * len(df_train1) + [1] * len(df_train2), dtype=int)
    min_cls = int(np.min(np.bincount(y_train)))
    k_inner = max(2, min(n_inner_splits, min_cls))
    skf = StratifiedKFold(n_splits=k_inner, shuffle=True, random_state=seed)

    oof_records = []
    for inner_i, (itr, iva) in enumerate(skf.split(train_df, y_train)):
      itr_df = train_df.iloc[itr].reset_index(drop=True)
      iy_tr = y_train[itr]
      iva_df = train_df.iloc[iva].reset_index(drop=True)
      iy_va = y_train[iva]

      itr0 = itr_df[iy_tr == 0].reset_index(drop=True)
      itr1 = itr_df[iy_tr == 1].reset_index(drop=True)
      idir = os.path.join(work_dir, f'inner_{inner_i}')
      os.makedirs(idir, exist_ok=True)

      m1_i = _build_hmm(itr0, f'{idir}/tr0.fa', f'{idir}/tr0.aln', f'{idir}/h0.hmm', threads, seed + inner_i)
      m2_i = _build_hmm(itr1, f'{idir}/tr1.fa', f'{idir}/tr1.aln', f'{idir}/h1.hmm', threads, seed + inner_i)

      va_fa = f'{idir}/va.fa'
      write_fasta(iva_df, va_fa)
      va_full1, va_dom1 = _search_hmm(f'{idir}/h0.hmm', va_fa, f'{idir}/va_h0.tbl', threads, seed + inner_i, use_max=use_max)
      va_full2, va_dom2 = _search_hmm(f'{idir}/h1.hmm', va_fa, f'{idir}/va_h1.tbl', threads, seed + inner_i, use_max=use_max)

      oof_records.append({
        'ids': _record_ids(iva_df),
        'y': iy_va,
        'full1': va_full1,
        'dom1': va_dom1,
        'full2': va_full2,
        'dom2': va_dom2,
        'm1': m1_i,
        'm2': m2_i,
        'default_class': 0 if len(itr0) >= len(itr1) else 1,
      })

    best_params, val_acc, val_bal, val_f1 = tune_decision_hyperparams_oof(oof_records)

    # -------------------------------------------------------------
    # 2. Rebuild final HMMs on complete outer training fold
    # -------------------------------------------------------------
    odir = os.path.join(work_dir, 'outer')
    os.makedirs(odir, exist_ok=True)
    hmm1_tmp = f'{odir}/{fam1}.hmm'
    hmm2_tmp = f'{odir}/{fam2}.hmm'
    m1 = _build_hmm(df_train1, f'{odir}/tr0.fa', f'{odir}/tr0.aln', hmm1_tmp, threads, seed)
    m2 = _build_hmm(df_train2, f'{odir}/tr1.fa', f'{odir}/tr1.aln', hmm2_tmp, threads, seed)

    if out_dir is not None:
      shutil.copyfile(hmm1_tmp, f'{out_dir}/{fam1}_split{split_idx}.hmm')
      shutil.copyfile(hmm2_tmp, f'{out_dir}/{fam2}_split{split_idx}.hmm')
      if split_idx == 0:
        shutil.copyfile(hmm1_tmp, f'{out_dir}/{fam1}.hmm')
        shutil.copyfile(hmm2_tmp, f'{out_dir}/{fam2}.hmm')
      with open(f'{out_dir}/params_split{split_idx}.json', 'w') as f:
        json.dump(best_params, f, indent=2)
      if split_idx == 0:
        with open(f'{out_dir}/best_params.json', 'w') as f:
          json.dump(best_params, f, indent=2)

    # -------------------------------------------------------------
    # 3. Evaluate on held-out outer test fold
    # -------------------------------------------------------------
    test_df = pd.concat([df_test1, df_test2], ignore_index=True)
    test_fa = f'{odir}/test.fa'
    write_fasta(test_df, test_fa)
    te_full1, te_dom1 = _search_hmm(hmm1_tmp, test_fa, f'{odir}/te_h0.tbl', threads, seed, use_max=use_max)
    te_full2, te_dom2 = _search_hmm(hmm2_tmp, test_fa, f'{odir}/te_h1.tbl', threads, seed, use_max=use_max)

    stype = best_params['score_type']
    gamma = best_params['gamma']
    theta = best_params['theta']
    norm1 = float(m1 ** gamma)
    norm2 = float(m2 ** gamma)
    te_d1 = te_full1 if stype == 'full' else te_dom1
    te_d2 = te_full2 if stype == 'full' else te_dom2

    default_class = 0 if len(df_train1) >= len(df_train2) else 1
    test_ids = _record_ids(test_df)
    y_true = np.array([0] * len(df_test1) + [1] * len(df_test2), dtype=int)
    y_pred = _predict_from_scores(test_ids, te_d1, te_d2, norm1, norm2, theta, default_class)

    te_acc = float(accuracy_score(y_true, y_pred))
    te_bal = float(balanced_accuracy_score(y_true, y_pred))
    te_f1 = float(f1_score(y_true, y_pred, average='macro'))

    # Species-matched test subset
    sp1 = set(df_train1['Species']).union(set(df_test1['Species'])) - {'Unknown'}
    sp2 = set(df_train2['Species']).union(set(df_test2['Species'])) - {'Unknown'}
    shared_sp = sp1.intersection(sp2)
    sp_mask = np.concatenate([
      df_test1['Species'].isin(shared_sp).to_numpy(),
      df_test2['Species'].isin(shared_sp).to_numpy()
    ])
    if (sp_mask & (y_true == 0)).sum() > 0 and (sp_mask & (y_true == 1)).sum() > 0:
      sp_acc = float(accuracy_score(y_true[sp_mask], y_pred[sp_mask]))
      sp_bal = float(balanced_accuracy_score(y_true[sp_mask], y_pred[sp_mask]))
      sp_f1 = float(f1_score(y_true[sp_mask], y_pred[sp_mask], average='macro'))
    else:
      sp_acc, sp_bal, sp_f1 = np.nan, np.nan, np.nan

    n_miss_both = sum((rid not in te_d1 and rid not in te_d2) for rid in test_ids)
    best_params = dict(best_params)
    best_params['test_miss_both'] = int(n_miss_both)

  if return_preds:
    preds_df = pd.DataFrame({
      'Entry': test_ids,
      'Fold': int(split_idx),
      'y_true': y_true.astype(int),
      'y_pred': y_pred.astype(int),
    })
    return te_acc, te_bal, te_f1, sp_acc, sp_bal, sp_f1, val_acc, val_bal, val_f1, best_params, preds_df
  return te_acc, te_bal, te_f1, sp_acc, sp_bal, sp_f1, val_acc, val_bal, val_f1, best_params


def evaluate_hmm_fold(df1, df2, k, fam1, fam2, threads=4, redo=True, seed=42, use_max=True):
  """Backward-compatible wrapper delegating to leakage-free evaluate_hmm_split."""
  df_train1 = df1[df1['Fold'] != k].reset_index(drop=True)
  df_train2 = df2[df2['Fold'] != k].reset_index(drop=True)
  df_test1 = df1[df1['Fold'] == k].reset_index(drop=True)
  df_test2 = df2[df2['Fold'] == k].reset_index(drop=True)
  return evaluate_hmm_split(
    df_train1, df_train2, df_test1, df_test2,
    split_idx=k, fam1=fam1, fam2=fam2,
    threads=threads, redo=redo, seed=seed, use_max=use_max
  )
