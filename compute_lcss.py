import os
import pandas as pd
import numpy as np
import numba
from numba import prange
import time
import pickle
from itertools import combinations
from tqdm import tqdm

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
  
  # Load precomputed data structures
  if os.path.exists('saved_results/lcss/within_class.pkl'):
    with open('saved_results/lcss/within_class.pkl', 'rb') as f:
      within_class_scores = pickle.load(f)
  else:
    within_class_scores = {}
    
  if os.path.exists('saved_results/lcss/inter_class.pkl'):
    with open('saved_results/lcss/inter_class.pkl', 'rb') as f:
      inter_class_scores = pickle.load(f)
  else:
    inter_class_scores = {}
    
  csv_file = 'saved_results/lcss/max_test_vs_train.csv'
  if os.path.exists(csv_file):
    df_max = pd.read_csv(csv_file)
    max_test_train_records = df_max.to_dict('records')
    computed_max_pairs = set((r['Pair'], r['Family']) for r in max_test_train_records)
  else:
    max_test_train_records = []
    computed_max_pairs = set()
    
  # In-memory cache for max LCSS scores so we don't recalculate for families that appear in multiple pairs
  family_max_cache = {}
  
  pbar = tqdm(pairs, desc="Processing Paralog Pairs")
  for pair in pbar:
    tqdm.write(f"\nProcessing {pair}...")
    fam1, fam2, group = pair_map[pair]
    
    train1, test1 = load_seqs(group, fam1)
    train2, test2 = load_seqs(group, fam2)
    
    all_fam1 = train1 + test1
    all_fam2 = train2 + test2
    
    # 1. Within-class scores
    if fam1 not in within_class_scores:
      tqdm.write(f"  Within-class LCSS for {fam1} ({len(all_fam1)} seqs)...")
      within_class_scores[fam1] = pairwise_lcss_same(to_byte_list(all_fam1))
      with open('saved_results/lcss/within_class.pkl', 'wb') as f:
        pickle.dump(within_class_scores, f)
    else:
      tqdm.write(f"  Skipping within-class LCSS for {fam1} (already computed)")
      
    if fam2 not in within_class_scores:
      tqdm.write(f"  Within-class LCSS for {fam2} ({len(all_fam2)} seqs)...")
      within_class_scores[fam2] = pairwise_lcss_same(to_byte_list(all_fam2))
      with open('saved_results/lcss/within_class.pkl', 'wb') as f:
        pickle.dump(within_class_scores, f)
    else:
      tqdm.write(f"  Skipping within-class LCSS for {fam2} (already computed)")
      
    # 2. Inter-class scores
    if pair not in inter_class_scores:
      tqdm.write(f"  Inter-class LCSS for {pair} ({len(all_fam1)} x {len(all_fam2)})...")
      inter_class_scores[pair] = pairwise_lcss_diff(to_byte_list(all_fam1), to_byte_list(all_fam2))
      with open('saved_results/lcss/inter_class.pkl', 'wb') as f:
        pickle.dump(inter_class_scores, f)
    else:
      tqdm.write(f"  Skipping inter-class LCSS for {pair} (already computed)")
      
    # 3. Max LCSS for Test vs Train
    updated_csv = False
    
    if (pair, fam1) not in computed_max_pairs and len(test1) > 0 and len(train1) > 0:
      if fam1 not in family_max_cache:
        tqdm.write(f"  Computing Max LCSS Test vs Train for {fam1}...")
        family_max_cache[fam1] = max_lcss_test_vs_train(to_byte_list(test1), to_byte_list(train1))
      else:
        tqdm.write(f"  Using cached Max LCSS Test vs Train for {fam1}...")
        
      for s in family_max_cache[fam1]:
        max_test_train_records.append({'Pair': pair, 'Family': fam1, 'Max_Train_LCSS': s})
      computed_max_pairs.add((pair, fam1))
      updated_csv = True
    elif (pair, fam1) in computed_max_pairs:
      tqdm.write(f"  Skipping Max LCSS for {(pair, fam1)} (already computed)")
      
    if (pair, fam2) not in computed_max_pairs and len(test2) > 0 and len(train2) > 0:
      if fam2 not in family_max_cache:
        tqdm.write(f"  Computing Max LCSS Test vs Train for {fam2}...")
        family_max_cache[fam2] = max_lcss_test_vs_train(to_byte_list(test2), to_byte_list(train2))
      else:
        tqdm.write(f"  Using cached Max LCSS Test vs Train for {fam2}...")
        
      for s in family_max_cache[fam2]:
        max_test_train_records.append({'Pair': pair, 'Family': fam2, 'Max_Train_LCSS': s})
      computed_max_pairs.add((pair, fam2))
      updated_csv = True
    elif (pair, fam2) in computed_max_pairs:
      tqdm.write(f"  Skipping Max LCSS for {(pair, fam2)} (already computed)")
        
    if updated_csv:
      df_max = pd.DataFrame(max_test_train_records)
      df_max.to_csv(csv_file, index=False)
      
  print("\nDone! All LCSS results saved to saved_results/lcss/")

if __name__ == '__main__':
  main()
