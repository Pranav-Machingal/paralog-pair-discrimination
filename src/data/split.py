import os
import re
import tempfile
import subprocess
import pandas as pd
import numpy as np
from src.config import DATASET_DIR, get_all_pairs, GROUPS, GPCR_SUPER, GPCR_SUB

def clean_species(organism):
  if pd.isna(organism) or not str(organism).strip():
    return 'Unknown'
  s = re.sub(r'\(.*?\)', '', str(organism)).strip()
  parts = s.split()
  if len(parts) >= 2:
    return f"{parts[0].capitalize()} {parts[1].lower()}"
  elif len(parts) == 1:
    return parts[0].capitalize()
  return 'Unknown'

def run_mmseqs_clustering(df, tmp_dir, min_seq_id=0.8, coverage=0.8, threads=16):
  fa_path = os.path.join(tmp_dir, 'input.fa')
  with open(fa_path, 'w') as f:
    for idx, row in df.iterrows():
      f.write(f">{idx}\n{row['Sequence']}\n")
      
  out_prefix = os.path.join(tmp_dir, 'clusterRes')
  mmseqs_tmp = os.path.join(tmp_dir, 'tmp')
  os.makedirs(mmseqs_tmp, exist_ok=True)
  
  cmd = [
    'mmseqs', 'easy-cluster',
    fa_path, out_prefix, mmseqs_tmp,
    '--min-seq-id', str(min_seq_id),
    '-c', str(coverage),
    '--cov-mode', '0',
    '--threads', str(threads)
  ]
  subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
  
  cluster_tsv = f"{out_prefix}_cluster.tsv"
  clust_df = pd.read_csv(cluster_tsv, sep='\t', header=None, names=['Rep', 'Member'])
  
  rep_to_cluster = {}
  cluster_id = 0
  member_to_cluster = {}
  
  for _, row in clust_df.iterrows():
    rep = row['Rep']
    mem = int(row['Member'])
    if rep not in rep_to_cluster:
      rep_to_cluster[rep] = cluster_id
      cluster_id += 1
    member_to_cluster[mem] = rep_to_cluster[rep]
    
  return member_to_cluster, cluster_id

def assign_clusters_to_folds(cluster_sizes, n_folds=5):
  sorted_clusters = sorted(cluster_sizes.items(), key=lambda x: x[1], reverse=True)
  fold_counts = [0] * n_folds
  cluster_to_fold = {}
  for cid, size in sorted_clusters:
    min_fold = int(np.argmin(fold_counts))
    cluster_to_fold[cid] = min_fold
    fold_counts[min_fold] += size
  return cluster_to_fold

def create_species_disjoint_splits(df1, df2, n_folds=5, random_state=42):
  """
  Creates strict species-disjoint cross-validation splits for a paralog pair (df1 vs df2).
  Guarantees:
  1. No organism in test fold was seen in train fold: S_train ∩ S_test = ∅.
  2. Co-occurring species (having both paralogs) are evenly partitioned across folds.
  3. Single-paralog (orphan) species are partitioned to balance class counts across folds.

  Returns:
    (folds1, folds2, split_metrics)
  """
  sp_series1 = df1['Organism'].apply(clean_species) if 'Organism' in df1.columns else df1['Species'].apply(clean_species)
  sp_series2 = df2['Organism'].apply(clean_species) if 'Organism' in df2.columns else df2['Species'].apply(clean_species)

  sp1 = set(sp_series1) - {'Unknown'}
  sp2 = set(sp_series2) - {'Unknown'}

  shared_sp = sorted(list(sp1.intersection(sp2)))
  orphan_sp1 = sorted(list(sp1 - sp2))
  orphan_sp2 = sorted(list(sp2 - sp1))

  rng = np.random.RandomState(random_state)
  rng.shuffle(shared_sp)
  rng.shuffle(orphan_sp1)
  rng.shuffle(orphan_sp2)

  fold_counts1 = [0] * n_folds
  fold_counts2 = [0] * n_folds
  species_to_fold = {}

  # Step 1: Assign shared species greedily to balance total sequences across folds
  for sp in shared_sp:
    c1 = int((sp_series1 == sp).sum())
    c2 = int((sp_series2 == sp).sum())
    total_fold_counts = [fold_counts1[i] + fold_counts2[i] for i in range(n_folds)]
    best_fold = int(np.argmin(total_fold_counts))
    species_to_fold[sp] = best_fold
    fold_counts1[best_fold] += c1
    fold_counts2[best_fold] += c2

  # Step 2: Assign orphan species for fam1 to balance fold_counts1
  for sp in orphan_sp1:
    c1 = int((sp_series1 == sp).sum())
    best_fold = int(np.argmin(fold_counts1))
    species_to_fold[sp] = best_fold
    fold_counts1[best_fold] += c1

  # Step 3: Assign orphan species for fam2 to balance fold_counts2
  for sp in orphan_sp2:
    c2 = int((sp_series2 == sp).sum())
    best_fold = int(np.argmin(fold_counts2))
    species_to_fold[sp] = best_fold
    fold_counts2[best_fold] += c2

  folds1 = np.array([species_to_fold.get(s, int(np.argmin(fold_counts1))) for s in sp_series1], dtype=int)
  folds2 = np.array([species_to_fold.get(s, int(np.argmin(fold_counts2))) for s in sp_series2], dtype=int)

  # Assert strict zero species overlap
  for f in range(n_folds):
    tr_sp = set(sp_series1[folds1 != f]).union(set(sp_series2[folds2 != f])) - {'Unknown'}
    te_sp = set(sp_series1[folds1 == f]).union(set(sp_series2[folds2 == f])) - {'Unknown'}
    assert len(tr_sp.intersection(te_sp)) == 0, f"Species overlap detected in fold {f}!"

  metrics = {
    'shared_species': len(shared_sp),
    'orphan_species_fam1': len(orphan_sp1),
    'orphan_species_fam2': len(orphan_sp2),
    'fold_counts_fam1': fold_counts1,
    'fold_counts_fam2': fold_counts2,
    'total_seqs': len(df1) + len(df2)
  }
  return folds1, folds2, metrics

def create_joint_cluster_splits(df1, df2, tmp_dir, min_seq_id=0.5, coverage=0.8, n_folds=5, threads=16):
  """
  Creates joint cross-family MMseqs2 cluster splits (Protocol B).
  Pools df1 and df2 sequences together and clusters at min_seq_id (default: 0.50).
  Guarantees zero sequence identity leakage >= min_seq_id between train and test folds.
  """
  n1 = len(df1)
  n2 = len(df2)
  fa_path = os.path.join(tmp_dir, 'joint_input.fa')
  with open(fa_path, 'w') as f:
    for idx, row in df1.iterrows():
      f.write(f">fam1_{idx}\n{row['Sequence']}\n")
    for idx, row in df2.iterrows():
      f.write(f">fam2_{idx}\n{row['Sequence']}\n")

  out_prefix = os.path.join(tmp_dir, 'jointClusterRes')
  mmseqs_tmp = os.path.join(tmp_dir, 'tmp')
  os.makedirs(mmseqs_tmp, exist_ok=True)

  cmd = [
    'mmseqs', 'easy-cluster',
    fa_path, out_prefix, mmseqs_tmp,
    '--min-seq-id', str(min_seq_id),
    '-c', str(coverage),
    '--cov-mode', '0',
    '--threads', str(threads)
  ]
  subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

  cluster_tsv = f"{out_prefix}_cluster.tsv"
  clust_df = pd.read_csv(cluster_tsv, sep='\t', header=None, names=['Rep', 'Member'])

  rep_to_cluster = {}
  cluster_id = 0
  seq_to_cluster = {}

  for _, row in clust_df.iterrows():
    rep = row['Rep']
    mem = row['Member']
    if rep not in rep_to_cluster:
      rep_to_cluster[rep] = cluster_id
      cluster_id += 1
    seq_to_cluster[mem] = rep_to_cluster[rep]

  # Size of each cluster
  cluster_sizes = {}
  for mem, cid in seq_to_cluster.items():
    cluster_sizes[cid] = cluster_sizes.get(cid, 0) + 1

  cluster_to_fold = assign_clusters_to_folds(cluster_sizes, n_folds=n_folds)

  folds1 = np.array([cluster_to_fold[seq_to_cluster[f"fam1_{i}"]] for i in range(n1)], dtype=int)
  folds2 = np.array([cluster_to_fold[seq_to_cluster[f"fam2_{i}"]] for i in range(n2)], dtype=int)

  return folds1, folds2
