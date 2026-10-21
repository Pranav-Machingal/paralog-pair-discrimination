import os
import argparse
import pandas as pd
import numpy as np
import subprocess
from itertools import combinations
from sklearn.metrics import balanced_accuracy_score

parser = argparse.ArgumentParser(description="Profile HMM baseline classification for paralog pairs with cluster CV")
parser.add_argument('--pair', type=str, default=None, help='Specific pair to process (e.g. c3_nsat_vs_c4_nsat)')
parser.add_argument('--redo', action='store_true', help='Force recomputation')
parser.add_argument('--threads', type=int, default=20, help='Number of threads for Clustal Omega and HMMER')
parser.add_argument('--cv', action='store_true', help='Run 5-fold cluster cross-validation')
args = parser.parse_args()

dataset_dir = 'datasets'
results_dir = 'saved_results'
os.makedirs('hmm_temp', exist_ok=True)

groups = {
  'lysozyme_like': ['lysozyme_c', 'alpha_lactalbumin'],
  'protease': ['trypsin', 'chymotrypsin'],
  'tubulin': ['tubulin_alpha', 'tubulin_beta'],
  'interleukin_1': ['interleukin_1_alpha', 'interleukin_1_beta'],
  'histone': ['histone_h2a', 'histone_h2b'],
  'cytochrome_p450': ['cytochrome_p450_cyp3', 'cytochrome_p450_cyp51'],
  'globins': ['myoglobin', 'hemoglobin_alpha', 'hemoglobin_beta'],
  'dehydrogenase': ['lactate_dehydrogenase', 'malate_dehydrogenase'],
  'ldh': ['ldh_a', 'ldh_b'],
  'g_alpha': ['g_alpha_s', 'g_alpha_i'],
  'cdk': ['cdk1', 'cdk2'],
  'shsp': ['alpha_crystallin', 'shsp_other'],
  'nsat': ['c3_nsat', 'c4_nsat']
}

gpcr_super = ['gpcr_rhodopsin_like', 'gpcr_glutamate_like', 'gpcr_secretin_like']
gpcr_sub = ['gpcr_lipid', 'gpcr_peptide', 'gpcr_aminergic']

pairs = []
for group_name, families in groups.items():
  for pair in combinations(families, 2):
    pairs.append((group_name, pair[0], pair[1]))

for pair in combinations(gpcr_super, 2):
  pairs.append(('gpcrs', pair[0], pair[1]))
  
for pair in combinations(gpcr_sub, 2):
  pairs.append(('gpcrs', pair[0], pair[1]))

if args.pair:
  pairs = [p for p in pairs if f"{p[1]}_vs_{p[2]}" == args.pair]

def write_fasta(df, out_path):
  with open(out_path, 'w') as f:
    for idx, row in df.iterrows():
      seq = row['Sequence']
      if pd.isna(seq) or len(seq.strip()) == 0:
        continue
      f.write(f">{idx}\n{seq}\n")

def parse_hmmsearch(tblout_path):
  scores = {}
  if not os.path.exists(tblout_path):
    return scores
  with open(tblout_path, 'r') as f:
    for line in f:
      if line.startswith('#'):
        continue
      parts = line.split()
      target_name = parts[0]
      try:
        score = float(parts[5])
      except ValueError:
        continue
      if target_name not in scores or score > scores[target_name]:
        scores[target_name] = score
  return scores

def load_family_df(group, family):
  folds_p = f'{dataset_dir}/{group}/{family}_folds.csv'
  if os.path.exists(folds_p):
    df = pd.read_csv(folds_p)
  else:
    tr = pd.read_csv(f'{dataset_dir}/{group}/{family}_train.csv')
    te = pd.read_csv(f'{dataset_dir}/{group}/{family}_test.csv')
    tr['Fold'] = 1
    te['Fold'] = 0
    df = pd.concat([tr, te], ignore_index=True)
  df = df.dropna(subset=['Sequence']).reset_index(drop=True)
  if 'Species' not in df.columns:
    df['Species'] = 'Unknown'
  if 'Fold' not in df.columns:
    df['Fold'] = 0
  return df

results = []

for group, fam1, fam2 in pairs:
  pair_name = f"{fam1}_vs_{fam2}"
  
  # Check if already computed
  if not args.redo and os.path.exists(f'{results_dir}/results.csv'):
    try:
      curr_df = pd.read_csv(f'{results_dir}/results.csv')
      match = curr_df[(curr_df['Pair'] == pair_name) & (curr_df['Feature'] == 'profile_hmm')]
      if not match.empty:
        if args.cv and pd.notna(match.iloc[0].get('Test_Balanced_Accuracy_Std')):
          print(f"Skipping {pair_name} Profile HMM (already computed with CV)")
          continue
        elif not args.cv:
          print(f"Skipping {pair_name} Profile HMM (already computed)")
          continue
    except Exception:
      pass

  print(f"\nProcessing {pair_name} Profile HMM (CV={args.cv})...")
  
  df1 = load_family_df(group, fam1)
  df2 = load_family_df(group, fam2)
  
  sp1 = set(df1['Species']) - {'Unknown'}
  sp2 = set(df2['Species']) - {'Unknown'}
  shared_species = sp1.intersection(sp2)
  sp_mask1 = df1['Species'].isin(shared_species).to_numpy()
  sp_mask2 = df2['Species'].isin(shared_species).to_numpy()
  
  folds_to_eval = [0, 1, 2, 3, 4] if args.cv else [0]
  
  fold_test_am = []
  fold_sp_am = []
  fold_train_am = []
  
  for k in folds_to_eval:
    df_train1 = df1[df1['Fold'] != k].reset_index(drop=True)
    df_train2 = df2[df2['Fold'] != k].reset_index(drop=True)
    df_test1 = df1[df1['Fold'] == k].reset_index(drop=True)
    df_test2 = df2[df2['Fold'] == k].reset_index(drop=True)
    
    if len(df_test1) == 0 or len(df_test2) == 0:
      continue
      
    fa_train1 = f'hmm_temp/{fam1}_fold{k}_train.fa'
    fa_train2 = f'hmm_temp/{fam2}_fold{k}_train.fa'
    write_fasta(df_train1, fa_train1)
    write_fasta(df_train2, fa_train2)
    
    aln1 = f'hmm_temp/{fam1}_fold{k}.aln'
    aln2 = f'hmm_temp/{fam2}_fold{k}.aln'
    
    # Run clustalo
    if args.redo or not os.path.exists(aln1):
      subprocess.run(['conda', 'run', '-n', 'afs', 'clustalo', '-i', fa_train1, '-o', aln1, f'--threads={args.threads}', '--force'], check=True, stdout=subprocess.DEVNULL)
    if args.redo or not os.path.exists(aln2):
      subprocess.run(['conda', 'run', '-n', 'afs', 'clustalo', '-i', fa_train2, '-o', aln2, f'--threads={args.threads}', '--force'], check=True, stdout=subprocess.DEVNULL)
      
    # Run hmmbuild
    hmm1 = f'hmm_temp/{fam1}_fold{k}.hmm'
    hmm2 = f'hmm_temp/{fam2}_fold{k}.hmm'
    subprocess.run(['conda', 'run', '-n', 'afs', 'hmmbuild', hmm1, aln1], check=True, stdout=subprocess.DEVNULL)
    subprocess.run(['conda', 'run', '-n', 'afs', 'hmmbuild', hmm2, aln2], check=True, stdout=subprocess.DEVNULL)
    
    # Test Evaluation
    df_test = pd.concat([df_test1, df_test2], ignore_index=True)
    y_true = np.array([0]*len(df_test1) + [1]*len(df_test2))
    
    # Species-matched mask
    test_sp_mask = np.concatenate([
      df_test1['Species'].isin(shared_species).to_numpy(),
      df_test2['Species'].isin(shared_species).to_numpy()
    ])
    has_sp_test = (np.sum((y_true == 0) & test_sp_mask) > 0 and np.sum((y_true == 1) & test_sp_mask) > 0)
    
    test_fa = f'hmm_temp/test_{fam1}_{fam2}_fold{k}.fa'
    with open(test_fa, 'w') as f:
      for idx, seq in enumerate(df_test['Sequence']):
        f.write(f">seq_{idx}\n{seq}\n")
            
    out1 = f'hmm_temp/{fam1}_fold{k}_search.tbl'
    out2 = f'hmm_temp/{fam2}_fold{k}_search.tbl'
    subprocess.run(['conda', 'run', '-n', 'afs', 'hmmsearch', '--noali', f'--cpu', str(args.threads), '--tblout', out1, hmm1, test_fa], stdout=subprocess.DEVNULL)
    subprocess.run(['conda', 'run', '-n', 'afs', 'hmmsearch', '--noali', f'--cpu', str(args.threads), '--tblout', out2, hmm2, test_fa], stdout=subprocess.DEVNULL)
    
    scores1 = parse_hmmsearch(out1)
    scores2 = parse_hmmsearch(out2)
    
    y_pred = []
    for idx in range(len(df_test)):
      name = f"seq_{idx}"
      s1 = scores1.get(name, -float('inf'))
      s2 = scores2.get(name, -float('inf'))
      if s1 == -float('inf') and s2 == -float('inf'):
        y_pred.append(0)
      elif s1 > s2:
        y_pred.append(0)
      else:
        y_pred.append(1)
    y_pred = np.array(y_pred)
    
    am_score = balanced_accuracy_score(y_true, y_pred)
    fold_test_am.append(am_score)
    
    if has_sp_test:
      sp_am = balanced_accuracy_score(y_true[test_sp_mask], y_pred[test_sp_mask])
      fold_sp_am.append(sp_am)
      
    # Train evaluation on fold 0 (or fold k)
    if k == 0:
      train_df = pd.concat([df_train1, df_train2], ignore_index=True)
      train_fa = f'hmm_temp/train_{fam1}_{fam2}_fold{k}.fa'
      with open(train_fa, 'w') as f:
        for idx, seq in enumerate(train_df['Sequence']):
          f.write(f">seq_{idx}\n{seq}\n")
              
      out1_tr = f'hmm_temp/{fam1}_fold{k}_search_tr.tbl'
      out2_tr = f'hmm_temp/{fam2}_fold{k}_search_tr.tbl'
      subprocess.run(['conda', 'run', '-n', 'afs', 'hmmsearch', '--noali', f'--cpu', str(args.threads), '--tblout', out1_tr, hmm1, train_fa], stdout=subprocess.DEVNULL)
      subprocess.run(['conda', 'run', '-n', 'afs', 'hmmsearch', '--noali', f'--cpu', str(args.threads), '--tblout', out2_tr, hmm2, train_fa], stdout=subprocess.DEVNULL)
      
      tr_scores1 = parse_hmmsearch(out1_tr)
      tr_scores2 = parse_hmmsearch(out2_tr)
      y_train_true = [0]*len(df_train1) + [1]*len(df_train2)
      y_train_pred = []
      for idx in range(len(train_df)):
        name = f"seq_{idx}"
        s1 = tr_scores1.get(name, -float('inf'))
        s2 = tr_scores2.get(name, -float('inf'))
        if s1 == -float('inf') and s2 == -float('inf'):
          y_train_pred.append(0)
        elif s1 > s2:
          y_train_pred.append(0)
        else:
          y_train_pred.append(1)
      fold_train_am.append(balanced_accuracy_score(y_train_true, y_train_pred))
      
  mean_te_am = np.mean(fold_test_am)
  std_te_am = np.std(fold_test_am) if len(fold_test_am) > 1 else 0.0
  mean_sp_am = np.mean(fold_sp_am) if len(fold_sp_am) > 0 else np.nan
  std_sp_am = np.std(fold_sp_am) if len(fold_sp_am) > 1 else 0.0
  tr_am_score = fold_train_am[0] if fold_train_am else np.nan
  
  print(f"  Profile HMM Test AM: {mean_te_am:.4f} ± {std_te_am:.4f} | Species-Matched AM: {mean_sp_am:.4f} ± {std_sp_am:.4f}")
  
  pair_row = {
    'Pair': pair_name,
    'Feature': 'profile_hmm',
    'Train_Balanced_Accuracy': tr_am_score,
    'Test_Balanced_Accuracy': mean_te_am,
    'Test_Balanced_Accuracy_Std': std_te_am,
    'Species_Matched_Test_Balanced_Accuracy': mean_sp_am,
    'Species_Matched_Test_Balanced_Accuracy_Std': std_sp_am
  }
  
  if os.path.exists(f'{results_dir}/results.csv'):
    res_df = pd.read_csv(f'{results_dir}/results.csv')
    res_df = res_df[~((res_df['Pair'] == pair_name) & (res_df['Feature'] == 'profile_hmm'))]
    res_df = pd.concat([res_df, pd.DataFrame([pair_row])], ignore_index=True)
    res_df.to_csv(f'{results_dir}/results.csv', index=False)
  else:
    pd.DataFrame([pair_row]).to_csv(f'{results_dir}/results.csv', index=False)

print("\nProfile HMM processing complete.")
