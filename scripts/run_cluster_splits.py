"""
create_cluster_splits.py

This script processes protein sequence datasets across all 21 paralog pairs:
1. Reconstructs the full filtered sequence pool for each family.
2. Standardizes organism strings to extract binomial species names (Genus species).
3. Identifies co-occurring species for each paralog pair to enable matched-species evaluation.
4. Performs sequence clustering using MMseqs2 at a specified sequence identity threshold (default: 0.80)
   and coverage threshold (default: 0.80).
5. Partitions clusters into 5 balanced folds using greedy bin-packing, guaranteeing that no cluster
   is split across folds (preventing homology/orthology leakage).
6. Saves fold assignments to {family}_folds.csv, updates {family}_train.csv (folds 1-4) and
   {family}_test.csv (fold 0), and compiles cluster_split_info.csv and species_matched_info.csv.
"""

import os
import sys
import re
import argparse
import tempfile
import subprocess
import pandas as pd
import numpy as np
from itertools import combinations

# Ensure environment bin is on PATH for mmseqs
candidates = [os.path.join(sys.prefix, 'bin')]
conda_prefix = os.environ.get('CONDA_PREFIX')
if conda_prefix:
  candidates.append(os.path.join(conda_prefix, 'bin'))

for b in candidates:
  if os.path.exists(b) and b not in os.environ.get('PATH', ''):
    os.environ['PATH'] = f"{b}:{os.environ.get('PATH', '')}"

parser = argparse.ArgumentParser(description="Create cluster-aware splits and species-matched tags.")
parser.add_argument('--min-seq-id', type=float, default=0.8, help='MMseqs2 minimum sequence identity threshold (default: 0.8)')
parser.add_argument('--coverage', type=float, default=0.8, help='MMseqs2 alignment coverage threshold (default: 0.8)')
parser.add_argument('--threads', type=int, default=20, help='MMseqs2 worker threads (default: 20)')
parser.add_argument('--n-folds', type=int, default=5, help='Number of cross-validation folds (default: 5)')
args = parser.parse_args()

dataset_dir = 'datasets'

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

def extract_binomial_species(org_str):
  if pd.isna(org_str):
    return "Unknown"
  s = re.sub(r"\(.*?\)", "", str(org_str)).strip()
  parts = s.split()
  if len(parts) >= 2:
    return f"{parts[0].capitalize()} {parts[1].lower()}"
  elif len(parts) == 1:
    return parts[0].capitalize()
  return "Unknown"

# Step 1: Load and reconstruct full dataset for each family
family_dfs = {}
all_family_tuples = []
for g, fams in groups.items():
  for f in fams:
    all_family_tuples.append((g, f))
for f in gpcr_super + gpcr_sub:
  if ('gpcrs', f) not in all_family_tuples:
    all_family_tuples.append(('gpcrs', f))

print("Loading sequence datasets...")
for group, fam in all_family_tuples:
  train_p = f"{dataset_dir}/{group}/{fam}_train.csv"
  test_p = f"{dataset_dir}/{group}/{fam}_test.csv"
  if not os.path.exists(train_p) or not os.path.exists(test_p):
    print(f"Warning: {fam} missing train/test CSVs, skipping.")
    continue
  df_tr = pd.read_csv(train_p)
  df_te = pd.read_csv(test_p)
  df = pd.concat([df_tr, df_te], ignore_index=True)
  df = df.dropna(subset=['Sequence']).drop_duplicates(subset=['Sequence']).reset_index(drop=True)
  
  if 'Species' not in df.columns:
    df['Species'] = df['Organism'].apply(extract_binomial_species)
  if 'Entry' not in df.columns or df['Entry'].isna().any():
    df['Entry'] = [f"{fam}_{i}" for i in range(len(df))]
    
  family_dfs[fam] = (group, df)

# Step 2: Calculate species overlap for every pair
pair_species_overlap = []
for group, fam1, fam2 in pairs:
  if fam1 not in family_dfs or fam2 not in family_dfs:
    continue
  _, df1 = family_dfs[fam1]
  _, df2 = family_dfs[fam2]
  sp1 = set(df1['Species']) - {"Unknown"}
  sp2 = set(df2['Species']) - {"Unknown"}
  common_sp = sp1.intersection(sp2)
  
  pair_species_overlap.append({
    'Pair': f"{fam1}_vs_{fam2}",
    'Group': group,
    'Family1': fam1,
    'Family2': fam2,
    'Seqs1': len(df1),
    'Seqs2': len(df2),
    'Species1': len(sp1),
    'Species2': len(sp2),
    'Shared_Species': len(common_sp),
    'Shared_Seqs1': df1['Species'].isin(common_sp).sum(),
    'Shared_Seqs2': df2['Species'].isin(common_sp).sum()
  })

species_overlap_df = pd.DataFrame(pair_species_overlap)
species_overlap_df.to_csv(f"{dataset_dir}/species_matched_info.csv", index=False)
print("Saved datasets/species_matched_info.csv")

# Step 3: Run MMseqs2 clustering and 5-fold greedy partitioning for each family
split_summary = []
print(f"\nClustering sequences with MMseqs2 (min_seq_id={args.min_seq_id}, cov={args.coverage})...")

with tempfile.TemporaryDirectory() as tmpdir:
  for fam, (group, df) in family_dfs.items():
    print(f"Processing {fam} ({len(df)} seqs)...")
    
    # Write FASTA for MMseqs2
    fa_path = os.path.join(tmpdir, f"{fam}.fa")
    with open(fa_path, "w") as f:
      for idx, row in df.iterrows():
        seq = row['Sequence']
        f.write(f">{idx}\n{seq}\n")
        
    prefix = os.path.join(tmpdir, f"cluster_{fam}")
    cmd = [
      "mmseqs", "easy-cluster", fa_path, prefix, tmpdir,
      "--min-seq-id", str(args.min_seq_id),
      "-c", str(args.coverage),
      "--cov-mode", "0",
      "--threads", str(args.threads)
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    
    tsv_path = f"{prefix}_cluster.tsv"
    cluster_df = pd.read_csv(tsv_path, sep="\t", header=None, names=["rep", "seq"])
    
    # Map sequence indices to cluster IDs
    seq_to_cluster = {}
    for _, row in cluster_df.iterrows():
      seq_to_cluster[int(row['seq'])] = int(row['rep'])
      
    df['Cluster_ID'] = [seq_to_cluster[i] for i in range(len(df))]
    
    # Greedy bin-packing of clusters into n_folds
    cluster_sizes = df['Cluster_ID'].value_counts()
    fold_counts = [0] * args.n_folds
    cluster_to_fold = {}
    
    for cid, size in cluster_sizes.items():
      best_fold = int(np.argmin(fold_counts))
      cluster_to_fold[cid] = best_fold
      fold_counts[best_fold] += size
      
    df['Fold'] = df['Cluster_ID'].map(cluster_to_fold)
    
    # Save folds CSV
    folds_path = f"{dataset_dir}/{group}/{fam}_folds.csv"
    df.to_csv(folds_path, index=False)
    
    # Save standard train (folds 1-4) and test (fold 0)
    df_train = df[df['Fold'] != 0].drop(columns=['Cluster_ID', 'Fold'])
    df_test = df[df['Fold'] == 0].drop(columns=['Cluster_ID', 'Fold'])
    df_train.to_csv(f"{dataset_dir}/{group}/{fam}_train.csv", index=False)
    df_test.to_csv(f"{dataset_dir}/{group}/{fam}_test.csv", index=False)
    
    split_summary.append({
      'Family': fam,
      'Group': group,
      'Total_Seqs': len(df),
      'Total_Clusters': len(cluster_sizes),
      'Fold_0': fold_counts[0],
      'Fold_1': fold_counts[1],
      'Fold_2': fold_counts[2],
      'Fold_3': fold_counts[3],
      'Fold_4': fold_counts[4],
      'Train_Count_Fold0Split': len(df_train),
      'Test_Count_Fold0Split': len(df_test)
    })

summary_df = pd.DataFrame(split_summary)
summary_df.to_csv(f"{dataset_dir}/cluster_split_info.csv", index=False)
print("\nSaved datasets/cluster_split_info.csv")
print("All cluster-aware splits generated successfully!")
