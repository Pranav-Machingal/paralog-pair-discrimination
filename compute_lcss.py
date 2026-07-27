import os
import argparse
import numba
import pandas as pd
import numpy as np
import time
import pickle
from itertools import combinations
from tqdm import tqdm
from lcss_utils import pairwise_lcss_diff, to_byte_list, compile_numba_functions

def main():
  parser = argparse.ArgumentParser(description="Compute inter-class LCSS scores.")
  parser.add_argument('--workers', type=int, default=None, help='Number of Numba worker threads to use (default: all available)')
  parser.add_argument('--split_mode', type=str, default='cutoff', choices=['cutoff', 'organism'], help='Mode for data splitting')
  args = parser.parse_args()

  dataset_dir = 'datasets' if args.split_mode == 'cutoff' else f'datasets_{args.split_mode}'
  results_dir = 'saved_results' if args.split_mode == 'cutoff' else f'saved_results_{args.split_mode}'

  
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
  
  results_df = pd.read_csv(f'{results_dir}/results.csv')
  pairs = results_df[results_df['Feature'] == 'aac']['Pair'].unique()
  
  def load_seqs(group, family):
    train_path = f'{dataset_dir}/{group}/{family}_train.csv'
    test_path = f'{dataset_dir}/{group}/{family}_test.csv'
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
  compile_numba_functions()
  print("Compiled successfully!")
  
  os.makedirs(f'{results_dir}/lcss', exist_ok=True)
    
  if os.path.exists(f'{results_dir}/lcss/inter_class.pkl'):
    with open(f'{results_dir}/lcss/inter_class.pkl', 'rb') as f:
      inter_class_scores = pickle.load(f)
  else:
    inter_class_scores = {}
    
  pbar = tqdm(pairs, desc="Processing Paralog Pairs")
  for pair in pbar:
    tqdm.write(f"\nProcessing {pair}...")
    fam1, fam2, group = pair_map[pair]
    
    train1, test1 = load_seqs(group, fam1)
    train2, test2 = load_seqs(group, fam2)
    
    all_fam1 = train1 + test1
    all_fam2 = train2 + test2
      
    # Inter-class scores
    if pair not in inter_class_scores:
      tqdm.write(f"  Inter-class LCSS for {pair} ({len(all_fam1)} x {len(all_fam2)})...")
      inter_class_scores[pair] = pairwise_lcss_diff(to_byte_list(all_fam1), to_byte_list(all_fam2))
      with open(f'{results_dir}/lcss/inter_class.pkl', 'wb') as f:
        pickle.dump(inter_class_scores, f)
    else:
      tqdm.write(f"  Skipping inter-class LCSS for {pair} (already computed)")
      
  print("\nDone! Inter-class LCSS results saved to saved_results/lcss/")

if __name__ == '__main__':
  main()
