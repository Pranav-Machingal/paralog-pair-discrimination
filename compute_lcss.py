import os
import pandas as pd
import numpy as np
import numba
from numba import prange
import time
import pickle
from itertools import combinations

# Setup Numba functions
@numba.njit
def compute_lcs(s1, s2):
  m = len(s1)
  n = len(s2)
  prev = np.zeros(n + 1, dtype=np.int32)
  curr = np.zeros(n + 1, dtype=np.int32)
  for i in range(1, m + 1):
    for j in range(1, n + 1):
      if s1[i - 1] == s2[j - 1]:
        curr[j] = prev[j - 1] + 1
      else:
        curr[j] = max(prev[j], curr[j - 1])
    prev[:] = curr[:]
  return curr[n]

@numba.njit(parallel=True)
def pairwise_lcss_same(seqs):
  N = len(seqs)
  total = (N * (N - 1)) // 2
  res = np.zeros(total, dtype=np.float32)
  for i in prange(N):
    s1 = seqs[i]
    len1 = len(s1)
    idx_start = i * N - (i * (i + 1)) // 2
    for j in range(i + 1, N):
      s2 = seqs[j]
      len2 = len(s2)
      lcs = compute_lcs(s1, s2)
      res[idx_start + (j - i - 1)] = lcs / max(len1, len2)
  return res

@numba.njit(parallel=True)
def pairwise_lcss_diff(seqs1, seqs2):
  N1 = len(seqs1)
  N2 = len(seqs2)
  res = np.zeros(N1 * N2, dtype=np.float32)
  for i in prange(N1):
    s1 = seqs1[i]
    len1 = len(s1)
    for j in range(N2):
      s2 = seqs2[j]
      len2 = len(s2)
      lcs = compute_lcs(s1, s2)
      res[i * N2 + j] = lcs / max(len1, len2)
  return res

@numba.njit(parallel=True)
def max_lcss_test_vs_train(test_seqs, train_seqs):
  N_test = len(test_seqs)
  N_train = len(train_seqs)
  max_scores = np.zeros(N_test, dtype=np.float32)
  for i in prange(N_test):
    s1 = test_seqs[i]
    len1 = len(s1)
    best_score = 0.0
    for j in range(N_train):
      s2 = train_seqs[j]
      len2 = len(s2)
      lcs = compute_lcs(s1, s2)
      score = lcs / max(len1, len2)
      if score > best_score:
        best_score = score
    max_scores[i] = best_score
  return max_scores

def to_byte_list(seqs):
  lst = numba.typed.List()
  for s in seqs:
    lst.append(np.frombuffer(s.encode('ascii'), dtype=np.uint8))
  return lst

def main():
  groups = {
    'lysozyme_like': ['lysozyme_c', 'alpha_lactalbumin'],
    'protease': ['trypsin', 'chymotrypsin'],
    'tubulin': ['tubulin_alpha', 'tubulin_beta'],
    'interleukin_1': ['interleukin_1_alpha', 'interleukin_1_beta'],
    'histone': ['histone_h2a', 'histone_h2b'],
    'cytochrome_p450': ['cytochrome_p450_cyp3', 'cytochrome_p450_cyp51'],
    'globins': ['myoglobin', 'hemoglobin_alpha', 'hemoglobin_beta'],
    'dehydrogenase': ['lactate_dehydrogenase', 'malate_dehydrogenase'],
    'actin': ['actin_alpha', 'actin_beta'],
    'calmodulin_like': ['calmodulin', 'troponin_c'],
    'g_alpha': ['g_alpha_s', 'g_alpha_i'],
    'cdk': ['cdk1', 'cdk2'],
    'shsp': ['alpha_crystallin', 'shsp_other']
  }
  gpcr_super = ['gpcr_rhodopsin_like', 'gpcr_glutamate_like', 'gpcr_secretin_like']
  gpcr_sub = ['gpcr_lipid', 'gpcr_peptide', 'gpcr_aminergic']
  
  all_possible_pairs = []
  for group_name, families in groups.items():
    for pair in combinations(families, 2):
      all_possible_pairs.append((f"{pair[0]}_vs_{pair[1]}", pair[0], pair[1], group_name))
  for pair in combinations(gpcr_super, 2):
    all_possible_pairs.append((f"{pair[0]}_vs_{pair[1]}", pair[0], pair[1], 'gpcrs'))
  for pair in combinations(gpcr_sub, 2):
    all_possible_pairs.append((f"{pair[0]}_vs_{pair[1]}", pair[0], pair[1], 'gpcrs'))
  
  pair_map = {p[0]: (p[1], p[2], p[3]) for p in all_possible_pairs}
  
  results_df = pd.read_csv('saved_results/results.csv')
  pairs = results_df[results_df['Feature'] == 'aac']['Pair'].unique()
  
  def load_seqs(group, family):
    train_path = f'datasets/{group}/{family}_train.csv'
    test_path = f'datasets/{group}/{family}_test.csv'
    train_seqs = []
    test_seqs = []
    if os.path.exists(train_path):
      df = pd.read_csv(train_path).dropna(subset=['Sequence'])
      train_seqs = df['Sequence'].tolist()
    if os.path.exists(test_path):
      df = pd.read_csv(test_path).dropna(subset=['Sequence'])
      test_seqs = df['Sequence'].tolist()
    return train_seqs, test_seqs

  print("Compiling Numba functions (this takes a few seconds)...")
  dummy = to_byte_list(["A", "B"])
  pairwise_lcss_same(dummy)
  pairwise_lcss_diff(dummy, dummy)
  max_lcss_test_vs_train(dummy, dummy)
  print("Compiled successfully!")
  
  os.makedirs('saved_results/lcss', exist_ok=True)
  
  max_test_train_records = []
  within_class_scores = {}
  inter_class_scores = {}
  
  for pair in pairs:
    print(f"\nProcessing {pair}...")
    fam1, fam2, group = pair_map[pair]
    
    train1, test1 = load_seqs(group, fam1)
    train2, test2 = load_seqs(group, fam2)
    
    all_fam1 = train1 + test1
    all_fam2 = train2 + test2
    all_train = train1 + train2
    
    b_fam1 = to_byte_list(all_fam1)
    b_fam2 = to_byte_list(all_fam2)
    
    if fam1 not in within_class_scores:
      print(f"  Within-class LCSS for {fam1} ({len(all_fam1)} seqs)...")
      within_class_scores[fam1] = pairwise_lcss_same(b_fam1)
    if fam2 not in within_class_scores:
      print(f"  Within-class LCSS for {fam2} ({len(all_fam2)} seqs)...")
      within_class_scores[fam2] = pairwise_lcss_same(b_fam2)
      
    if pair not in inter_class_scores:
      print(f"  Inter-class LCSS for {pair} ({len(all_fam1)} x {len(all_fam2)})...")
      inter_class_scores[pair] = pairwise_lcss_diff(b_fam1, b_fam2)
      
    print("  Max LCSS for Test vs Train...")
    b_train = to_byte_list(all_train)
    
    if len(test1) > 0:
      scores_test1 = max_lcss_test_vs_train(to_byte_list(test1), b_train)
      for s in scores_test1:
        max_test_train_records.append({'Pair': pair, 'Family': fam1, 'Max_Train_LCSS': s})
        
    if len(test2) > 0:
      scores_test2 = max_lcss_test_vs_train(to_byte_list(test2), b_train)
      for s in scores_test2:
        max_test_train_records.append({'Pair': pair, 'Family': fam2, 'Max_Train_LCSS': s})

  df_max = pd.DataFrame(max_test_train_records)
  df_max.to_csv('saved_results/lcss/max_test_vs_train.csv', index=False)
  
  with open('saved_results/lcss/within_class.pkl', 'wb') as f:
    pickle.dump(within_class_scores, f)
      
  with open('saved_results/lcss/inter_class.pkl', 'wb') as f:
    pickle.dump(inter_class_scores, f)
      
  print("\nDone! All LCSS results saved to saved_results/lcss/")

if __name__ == '__main__':
  main()
