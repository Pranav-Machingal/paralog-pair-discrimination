import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import argparse
import numba
import pandas as pd
import numpy as np
import time
import pickle
from itertools import combinations
from tqdm import tqdm
from src.config import DATASET_DIR as dataset_dir, RESULTS_DIR as results_dir, get_all_pairs
from src.scoring.lcss import pairwise_lcss_diff, to_byte_list, compile_numba_functions

def main():
  parser = argparse.ArgumentParser(description="Compute inter-class LCSS scores.")
  parser.add_argument('--workers', type=int, default=None, help='Number of Numba worker threads to use (default: all available)')
  parser.add_argument('--redo', action='store_true', help='Redo computations even if already computed')
  parser.add_argument('--pair', type=str, default=None, help='Specific pair to process (e.g. ldh_a_vs_ldh_b)')
  args = parser.parse_args()

  dataset_dir = 'datasets'
  results_dir = 'saved_results'

  
  if args.workers is not None:
    numba.set_num_threads(args.workers)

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
    'nsat': ['c3_nsat', 'c4_nsat'],
    'sdr': ['gale', 'rmlb']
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
  
  if args.pair:
    pairs = [args.pair] if args.pair in pair_map else []
  else:
    if os.path.exists(f'{results_dir}/results.csv'):
      results_df = pd.read_csv(f'{results_dir}/results.csv')
      pairs = results_df[results_df['Feature'] == 'aac']['Pair'].unique()
    else:
      pairs = list(pair_map.keys())
  
  def load_seqs_and_ids(group, family):
    train_path = f'{dataset_dir}/{group}/{family}_train.csv'
    test_path = f'{dataset_dir}/{group}/{family}_test.csv'
    train_seqs, test_seqs = [], []
    train_ids, test_ids = [], []
    if os.path.exists(train_path):
      df = pd.read_csv(train_path).dropna(subset=['Sequence'])
      train_seqs = df['Sequence'].tolist()
      train_ids = df['Entry'].tolist() if 'Entry' in df.columns else [f"{family}_train_{i}" for i in range(len(train_seqs))]
    if os.path.exists(test_path):
      df = pd.read_csv(test_path).dropna(subset=['Sequence'])
      test_seqs = df['Sequence'].tolist()
      test_ids = df['Entry'].tolist() if 'Entry' in df.columns else [f"{family}_test_{i}" for i in range(len(test_seqs))]
    return train_seqs, test_seqs, train_ids, test_ids

  print("Compiling Numba functions (this takes a few seconds)...")
  compile_numba_functions()
  print("Compiled successfully!")
  
  os.makedirs(f'{results_dir}/lcss', exist_ok=True)
    
  if os.path.exists(f'{results_dir}/lcss/inter_class.pkl'):
    with open(f'{results_dir}/lcss/inter_class.pkl', 'rb') as f:
      inter_class_scores = pickle.load(f)
  else:
    inter_class_scores = {}
    
  if os.path.exists(f'{results_dir}/lcss/inter_class_pairs.pkl'):
    with open(f'{results_dir}/lcss/inter_class_pairs.pkl', 'rb') as f:
      inter_class_pairs = pickle.load(f)
  else:
    inter_class_pairs = {}
    
  pbar = tqdm(pairs, desc="Processing Paralog Pairs")
  for pair in pbar:
    tqdm.write(f"\nProcessing {pair}...")
    fam1, fam2, group = pair_map[pair]
    
    train_seqs1, test_seqs1, train_ids1, test_ids1 = load_seqs_and_ids(group, fam1)
    train_seqs2, test_seqs2, train_ids2, test_ids2 = load_seqs_and_ids(group, fam2)
    
    all_fam1 = train_seqs1 + test_seqs1
    all_fam2 = train_seqs2 + test_seqs2
    all_ids1 = train_ids1 + test_ids1
    all_ids2 = train_ids2 + test_ids2
      
    # Inter-class scores
    if args.redo or pair not in inter_class_scores or pair not in inter_class_pairs:
      tqdm.write(f"  Inter-class LCSS for {pair} ({len(all_fam1)} x {len(all_fam2)})...")
      inter_class_scores[pair] = pairwise_lcss_diff(to_byte_list(all_fam1), to_byte_list(all_fam2))
      with open(f'{results_dir}/lcss/inter_class.pkl', 'wb') as f:
        pickle.dump(inter_class_scores, f)
        
      # Build and save ID pairs
      pairs_list = [(id1, id2) for id1 in all_ids1 for id2 in all_ids2]
      inter_class_pairs[pair] = pairs_list
      with open(f'{results_dir}/lcss/inter_class_pairs.pkl', 'wb') as f:
        pickle.dump(inter_class_pairs, f)
    else:
      tqdm.write(f"  Skipping inter-class LCSS for {pair} (already computed)")
      
  print("\nDone! Inter-class LCSS results saved to saved_results/lcss/")

if __name__ == '__main__':
  main()
