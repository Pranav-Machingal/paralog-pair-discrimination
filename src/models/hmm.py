import os
import sys
import json
import shutil
import subprocess
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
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
  with open(out_path, 'w') as f:
    for idx, row in df.iterrows():
      seq = row['Sequence']
      if pd.isna(seq) or len(seq.strip()) == 0:
        continue
      f.write(f">seq_{idx}\n{seq}\n")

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

def parse_hmmsearch(tblout_path, score_type='full'):
  """
  Parses HMMER tblout file.
  score_type: 'full' (col 5, full sequence bit score) or 'dom' (col 8, best 1 domain bit score).
  """
  scores = {}
  if not os.path.exists(tblout_path):
    return scores
  col_idx = 5 if score_type == 'full' else 8
  with open(tblout_path, 'r') as f:
    for line in f:
      if line.startswith('#'):
        continue
      parts = line.split()
      if len(parts) <= col_idx:
        continue
      target_name = parts[0]
      try:
        score = float(parts[col_idx])
      except ValueError:
        continue
      if target_name not in scores or score > scores[target_name]:
        scores[target_name] = score
  return scores

def parse_hmmsearch_all(tblout_path):
  """Parses both full sequence score and best domain score simultaneously."""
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

def tune_decision_hyperparams(tr_full1, tr_dom1, tr_full2, tr_dom2, m1, m2, y_tr, n_tr):
  """
  Tunes Tier-1 decision hyperparameters on training scores:
  - score_type: 'full' vs 'dom'
  - gamma: model length normalization power (0.0 or 1.0)
  - theta: decision threshold offset
  Maximizes balanced accuracy on the training set.
  """
  best_bal = -1.0
  best_params = {'score_type': 'full', 'gamma': 0.0, 'theta': 0.0}
  best_preds = None

  for stype in ['full', 'dom']:
    d1 = tr_full1 if stype == 'full' else tr_dom1
    d2 = tr_full2 if stype == 'full' else tr_dom2
    for gamma in [0.0, 1.0]:
      norm1 = float(m1 ** gamma)
      norm2 = float(m2 ** gamma)
      diffs = []
      for i in range(n_tr):
        name = f"seq_{i}"
        s1 = d1.get(name, -999.0) / norm1
        s2 = d2.get(name, -999.0) / norm2
        diffs.append(s1 - s2)
      diffs = np.array(diffs)

      finite = diffs[(diffs > -500) & (diffs < 500)]
      if len(finite) > 0:
        low = np.percentile(finite, 2) - 5
        high = np.percentile(finite, 98) + 5
        grid = np.unique(np.concatenate([np.linspace(low, high, 201), [0.0]]))
      else:
        grid = np.array([0.0])

      for th in grid:
        preds = np.where(diffs > th, 0, 1)
        bal = balanced_accuracy_score(y_tr, preds)
        # Select best balanced accuracy; break ties with smallest |theta|, gamma=0.0, stype='full'
        if bal > best_bal or (bal == best_bal and abs(th) < abs(best_params['theta'])):
          best_bal = bal
          best_params = {'score_type': stype, 'gamma': gamma, 'theta': float(th)}
          best_preds = preds

  tr_acc = accuracy_score(y_tr, best_preds) if best_preds is not None else 0.5
  tr_bal = best_bal if best_bal >= 0 else 0.5
  tr_f1 = f1_score(y_tr, best_preds, average='macro') if best_preds is not None else 0.5

  return best_params, tr_acc, tr_bal, tr_f1

def evaluate_hmm_fold(df1, df2, k, fam1, fam2, threads=16, redo=False, seed=42):
  """
  Builds Profile HMM on train folds (Fold != k), tunes Tier-1 decision hyperparameters
  on the training set, and evaluates on test fold (Fold == k).
  Returns:
    (te_acc, te_bal, te_f1, sp_acc, sp_bal, sp_f1, tr_acc, tr_bal, tr_f1, best_params)
  """
  df_train1 = df1[df1['Fold'] != k].reset_index(drop=True)
  df_train2 = df2[df2['Fold'] != k].reset_index(drop=True)
  df_test1 = df1[df1['Fold'] == k].reset_index(drop=True)
  df_test2 = df2[df2['Fold'] == k].reset_index(drop=True)
  
  if len(df_test1) == 0 or len(df_test2) == 0:
    return None
    
  fa_train1 = f'{HMM_TEMP_DIR}/{fam1}_fold{k}_train.fa'
  fa_train2 = f'{HMM_TEMP_DIR}/{fam2}_fold{k}_train.fa'
  write_fasta(df_train1, fa_train1)
  write_fasta(df_train2, fa_train2)
  
  aln1 = f'{HMM_TEMP_DIR}/{fam1}_fold{k}.aln'
  aln2 = f'{HMM_TEMP_DIR}/{fam2}_fold{k}.aln'
  
  if redo or not os.path.exists(aln1):
    subprocess.run(['clustalo', '-i', fa_train1, '-o', aln1, f'--threads={threads}', '--force'], check=True, stdout=subprocess.DEVNULL)
  if redo or not os.path.exists(aln2):
    subprocess.run(['clustalo', '-i', fa_train2, '-o', aln2, f'--threads={threads}', '--force'], check=True, stdout=subprocess.DEVNULL)
    
  hmm1 = f'{HMM_TEMP_DIR}/{fam1}_fold{k}.hmm'
  hmm2 = f'{HMM_TEMP_DIR}/{fam2}_fold{k}.hmm'
  
  if redo or not os.path.exists(hmm1):
    subprocess.run(['hmmbuild', '--seed', str(seed), '--cpu', str(threads), hmm1, aln1], check=True, stdout=subprocess.DEVNULL)
  if redo or not os.path.exists(hmm2):
    subprocess.run(['hmmbuild', '--seed', str(seed), '--cpu', str(threads), hmm2, aln2], check=True, stdout=subprocess.DEVNULL)

  m1 = get_hmm_length(hmm1)
  m2 = get_hmm_length(hmm2)

  # 1. Score training set to tune decision hyperparameters
  train_df = pd.concat([df_train1, df_train2], ignore_index=True)
  train_fa = f'{HMM_TEMP_DIR}/{fam1}_{fam2}_fold{k}_train.fa'
  write_fasta(train_df, train_fa)

  tr_out1 = f'{HMM_TEMP_DIR}/{fam1}_{fam2}_fold{k}_tr_h1.tblout'
  tr_out2 = f'{HMM_TEMP_DIR}/{fam1}_{fam2}_fold{k}_tr_h2.tblout'

  if redo or not os.path.exists(tr_out1):
    subprocess.run(['hmmsearch', '--seed', str(seed), '--noali', '--cpu', str(threads), '--tblout', tr_out1, hmm1, train_fa], check=True, stdout=subprocess.DEVNULL)
  if redo or not os.path.exists(tr_out2):
    subprocess.run(['hmmsearch', '--seed', str(seed), '--noali', '--cpu', str(threads), '--tblout', tr_out2, hmm2, train_fa], check=True, stdout=subprocess.DEVNULL)

  tr_full1, tr_dom1 = parse_hmmsearch_all(tr_out1)
  tr_full2, tr_dom2 = parse_hmmsearch_all(tr_out2)

  y_train = np.array([0] * len(df_train1) + [1] * len(df_train2))
  best_params, tr_acc, tr_bal, tr_f1 = tune_decision_hyperparams(
    tr_full1, tr_dom1, tr_full2, tr_dom2, m1, m2, y_train, len(train_df)
  )

  # 2. Evaluate on test set
  test_df = pd.concat([df_test1, df_test2], ignore_index=True)
  test_fa = f'{HMM_TEMP_DIR}/{fam1}_{fam2}_fold{k}_test.fa'
  write_fasta(test_df, test_fa)
  
  out1 = f'{HMM_TEMP_DIR}/{fam1}_fold{k}_test_hmm1.tblout'
  out2 = f'{HMM_TEMP_DIR}/{fam2}_fold{k}_test_hmm2.tblout'
  
  if redo or not os.path.exists(out1):
    subprocess.run(['hmmsearch', '--seed', str(seed), '--noali', '--cpu', str(threads), '--tblout', out1, hmm1, test_fa], check=True, stdout=subprocess.DEVNULL)
  if redo or not os.path.exists(out2):
    subprocess.run(['hmmsearch', '--seed', str(seed), '--noali', '--cpu', str(threads), '--tblout', out2, hmm2, test_fa], check=True, stdout=subprocess.DEVNULL)
  
  te_full1, te_dom1 = parse_hmmsearch_all(out1)
  te_full2, te_dom2 = parse_hmmsearch_all(out2)

  stype = best_params['score_type']
  gamma = best_params['gamma']
  theta = best_params['theta']

  norm1 = float(m1 ** gamma)
  norm2 = float(m2 ** gamma)
  te_d1 = te_full1 if stype == 'full' else te_dom1
  te_d2 = te_full2 if stype == 'full' else te_dom2

  default_class = 0 if len(df_train1) >= len(df_train2) else 1
  y_true = [0] * len(df_test1) + [1] * len(df_test2)
  y_pred = []

  for idx in range(len(test_df)):
    name = f"seq_{idx}"
    s1_raw = te_d1.get(name, None)
    s2_raw = te_d2.get(name, None)

    if s1_raw is None and s2_raw is None:
      y_pred.append(default_class)
    elif s1_raw is None:
      y_pred.append(1)
    elif s2_raw is None:
      y_pred.append(0)
    else:
      diff = (s1_raw / norm1) - (s2_raw / norm2)
      y_pred.append(0 if diff > theta else 1)
      
  te_acc = accuracy_score(y_true, y_pred)
  te_bal = balanced_accuracy_score(y_true, y_pred)
  te_f1 = f1_score(y_true, y_pred, average='macro')
  
  # Species-matched test subset
  sp1 = set(df1['Species']) - {'Unknown'}
  sp2 = set(df2['Species']) - {'Unknown'}
  shared_sp = sp1.intersection(sp2)
  
  sp_mask1 = df_test1['Species'].isin(shared_sp).to_numpy()
  sp_mask2 = df_test2['Species'].isin(shared_sp).to_numpy()
  sp_mask = np.concatenate([sp_mask1, sp_mask2])
  
  if sp_mask1.sum() > 0 and sp_mask2.sum() > 0:
    y_true_arr = np.array(y_true)[sp_mask]
    y_pred_arr = np.array(y_pred)[sp_mask]
    sp_acc = accuracy_score(y_true_arr, y_pred_arr)
    sp_bal = balanced_accuracy_score(y_true_arr, y_pred_arr)
    sp_f1 = f1_score(y_true_arr, y_pred_arr, average='macro')
  else:
    sp_acc = np.nan
    sp_bal = np.nan
    sp_f1 = np.nan
    
  return te_acc, te_bal, te_f1, sp_acc, sp_bal, sp_f1, tr_acc, tr_bal, tr_f1, best_params

def evaluate_hmm_split(
  df_train1, df_train2, df_test1, df_test2, split_idx, fam1, fam2,
  out_dir=None, temp_dir=None, threads=8, redo=False, seed=42
):
  """
  Builds Profile HMM on training sequences of a specific split, tunes Tier-1 decision hyperparameters
  on the training set, evaluates on test sequences, and optionally saves models and params.
  Returns:
    (te_acc, te_bal, te_f1, sp_acc, sp_bal, sp_f1, tr_acc, tr_bal, tr_f1, best_params)
  """
  if len(df_test1) == 0 or len(df_test2) == 0:
    return None

  if out_dir is not None:
    os.makedirs(out_dir, exist_ok=True)
  if temp_dir is None:
    temp_dir = os.path.join(HMM_TEMP_DIR, f"{fam1}_vs_{fam2}_split{split_idx}")
  os.makedirs(temp_dir, exist_ok=True)

  fa_train1 = f'{temp_dir}/{fam1}_train.fa'
  fa_train2 = f'{temp_dir}/{fam2}_train.fa'
  write_fasta(df_train1, fa_train1)
  write_fasta(df_train2, fa_train2)

  aln1 = f'{temp_dir}/{fam1}.aln'
  aln2 = f'{temp_dir}/{fam2}.aln'

  if redo or not os.path.exists(aln1):
    subprocess.run(['clustalo', '-i', fa_train1, '-o', aln1, f'--threads={threads}', '--force'], check=True, stdout=subprocess.DEVNULL)
  if redo or not os.path.exists(aln2):
    subprocess.run(['clustalo', '-i', fa_train2, '-o', aln2, f'--threads={threads}', '--force'], check=True, stdout=subprocess.DEVNULL)

  hmm1 = f'{out_dir}/{fam1}_split{split_idx}.hmm' if out_dir else f'{temp_dir}/{fam1}.hmm'
  hmm2 = f'{out_dir}/{fam2}_split{split_idx}.hmm' if out_dir else f'{temp_dir}/{fam2}.hmm'

  if redo or not os.path.exists(hmm1):
    subprocess.run(['hmmbuild', '--seed', str(seed), '--cpu', str(threads), hmm1, aln1], check=True, stdout=subprocess.DEVNULL)
  if redo or not os.path.exists(hmm2):
    subprocess.run(['hmmbuild', '--seed', str(seed), '--cpu', str(threads), hmm2, aln2], check=True, stdout=subprocess.DEVNULL)

  if out_dir and split_idx == 0:
    shutil.copyfile(hmm1, f'{out_dir}/{fam1}.hmm')
    shutil.copyfile(hmm2, f'{out_dir}/{fam2}.hmm')

  m1 = get_hmm_length(hmm1)
  m2 = get_hmm_length(hmm2)

  # 1. Score training set to tune decision hyperparameters
  train_df = pd.concat([df_train1, df_train2], ignore_index=True)
  train_fa = f'{temp_dir}/train.fa'
  write_fasta(train_df, train_fa)

  tr_out1 = f'{temp_dir}/tr_h1.tblout'
  tr_out2 = f'{temp_dir}/tr_h2.tblout'

  if redo or not os.path.exists(tr_out1):
    subprocess.run(['hmmsearch', '--seed', str(seed), '--noali', '--cpu', str(threads), '--tblout', tr_out1, hmm1, train_fa], check=True, stdout=subprocess.DEVNULL)
  if redo or not os.path.exists(tr_out2):
    subprocess.run(['hmmsearch', '--seed', str(seed), '--noali', '--cpu', str(threads), '--tblout', tr_out2, hmm2, train_fa], check=True, stdout=subprocess.DEVNULL)

  tr_full1, tr_dom1 = parse_hmmsearch_all(tr_out1)
  tr_full2, tr_dom2 = parse_hmmsearch_all(tr_out2)

  y_train = np.array([0] * len(df_train1) + [1] * len(df_train2))
  best_params, tr_acc, tr_bal, tr_f1 = tune_decision_hyperparams(
    tr_full1, tr_dom1, tr_full2, tr_dom2, m1, m2, y_train, len(train_df)
  )

  if out_dir:
    with open(f'{out_dir}/params_split{split_idx}.json', 'w') as f:
      json.dump(best_params, f, indent=2)
    if split_idx == 0:
      with open(f'{out_dir}/best_params.json', 'w') as f:
        json.dump(best_params, f, indent=2)

  # 2. Evaluate on test set
  test_df = pd.concat([df_test1, df_test2], ignore_index=True)
  test_fa = f'{temp_dir}/test.fa'
  write_fasta(test_df, test_fa)

  out1 = f'{temp_dir}/te_h1.tblout'
  out2 = f'{temp_dir}/te_h2.tblout'

  if redo or not os.path.exists(out1):
    subprocess.run(['hmmsearch', '--seed', str(seed), '--noali', '--cpu', str(threads), '--tblout', out1, hmm1, test_fa], check=True, stdout=subprocess.DEVNULL)
  if redo or not os.path.exists(out2):
    subprocess.run(['hmmsearch', '--seed', str(seed), '--noali', '--cpu', str(threads), '--tblout', out2, hmm2, test_fa], check=True, stdout=subprocess.DEVNULL)

  te_full1, te_dom1 = parse_hmmsearch_all(out1)
  te_full2, te_dom2 = parse_hmmsearch_all(out2)

  stype = best_params['score_type']
  gamma = best_params['gamma']
  theta = best_params['theta']

  norm1 = float(m1 ** gamma)
  norm2 = float(m2 ** gamma)
  te_d1 = te_full1 if stype == 'full' else te_dom1
  te_d2 = te_full2 if stype == 'full' else te_dom2

  default_class = 0 if len(df_train1) >= len(df_train2) else 1
  y_true = [0] * len(df_test1) + [1] * len(df_test2)
  y_pred = []

  for idx in range(len(test_df)):
    name = f"seq_{idx}"
    s1_raw = te_d1.get(name, None)
    s2_raw = te_d2.get(name, None)

    if s1_raw is None and s2_raw is None:
      y_pred.append(default_class)
    elif s1_raw is None:
      y_pred.append(1)
    elif s2_raw is None:
      y_pred.append(0)
    else:
      diff = (s1_raw / norm1) - (s2_raw / norm2)
      y_pred.append(0 if diff > theta else 1)

  te_acc = accuracy_score(y_true, y_pred)
  te_bal = balanced_accuracy_score(y_true, y_pred)
  te_f1 = f1_score(y_true, y_pred, average='macro')

  # 3. Species-matched test subset
  sp1 = set(df_train1['Species']).union(set(df_test1['Species'])) - {'Unknown'}
  sp2 = set(df_train2['Species']).union(set(df_test2['Species'])) - {'Unknown'}
  shared_sp = sp1.intersection(sp2)

  sp_mask1 = df_test1['Species'].isin(shared_sp).to_numpy()
  sp_mask2 = df_test2['Species'].isin(shared_sp).to_numpy()
  sp_mask = np.concatenate([sp_mask1, sp_mask2])

  if sp_mask1.sum() > 0 and sp_mask2.sum() > 0:
    y_true_arr = np.array(y_true)[sp_mask]
    y_pred_arr = np.array(y_pred)[sp_mask]
    sp_acc = accuracy_score(y_true_arr, y_pred_arr)
    sp_bal = balanced_accuracy_score(y_true_arr, y_pred_arr)
    sp_f1 = f1_score(y_true_arr, y_pred_arr, average='macro')
  else:
    sp_acc = np.nan
    sp_bal = np.nan
    sp_f1 = np.nan

  return te_acc, te_bal, te_f1, sp_acc, sp_bal, sp_f1, tr_acc, tr_bal, tr_f1, best_params
