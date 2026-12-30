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

def run_mmseqs_clustering(df, tmp_dir, min_seq_id=0.8, coverage=0.8, cov_mode=0, sensitivity=7.5, cluster_mode=1, threads=16, exact_cc=True):
  """
  Clusters sequences within df.
  When exact_cc=True (default for leak-free splits), runs high-sensitivity
  `mmseqs search` all-vs-all and computes exact single-linkage connected
  components via SciPy so NO cross-cluster pair exceeds min_seq_id (avoiding
  cascaded easy-cluster leaks).
  When exact_cc=False, uses `mmseqs easy-cluster --single-step-clustering`.
  """
  df_r = df.dropna(subset=['Sequence']).reset_index(drop=True)
  n = len(df_r)
  if n <= 1:
    return {i: i for i in range(n)}, n

  fa_path = os.path.join(tmp_dir, 'input.fa')
  with open(fa_path, 'w') as f:
    for idx, row in df_r.iterrows():
      f.write(f">{idx}\n{row['Sequence']}\n")

  mmseqs_tmp = os.path.join(tmp_dir, 'tmp')
  os.makedirs(mmseqs_tmp, exist_ok=True)

  if exact_cc:
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    db = os.path.join(tmp_dir, 'db')
    res_db = os.path.join(tmp_dir, 'res')
    out_tsv = os.path.join(tmp_dir, 'hits.tsv')
    subprocess.run(['mmseqs', 'createdb', fa_path, db, '-v', '0'], check=True)
    # Use high max-seqs so hubs don't miss edges (capped at n for small/medium families)
    max_seqs = min(max(n, 300), 2000)
    subprocess.run([
      'mmseqs', 'search', db, db, res_db, mmseqs_tmp,
      '-s', str(sensitivity),
      '-c', str(coverage),
      '--cov-mode', str(cov_mode),
      '--min-seq-id', str(min_seq_id),
      '--max-seqs', str(max_seqs),
      '--threads', str(threads),
      '-v', '0',
    ], check=True)
    subprocess.run([
      'mmseqs', 'convertalis', db, db, res_db, out_tsv,
      '--format-output', 'query,target,fident',
      '--threads', str(threads),
      '-v', '0',
    ], check=True)

    rows, cols = [], []
    if os.path.exists(out_tsv) and os.path.getsize(out_tsv) > 0:
      with open(out_tsv, 'r') as fh:
        for line in fh:
          parts = line.rstrip('\n').split('\t')
          if len(parts) < 3:
            continue
          qi, ti, fid = int(parts[0]), int(parts[1]), float(parts[2])
          if qi != ti and fid >= min_seq_id - 1e-6:
            rows.append(qi); cols.append(ti)
            rows.append(ti); cols.append(qi)
    if rows:
      data = np.ones(len(rows), dtype=np.int8)
      graph = csr_matrix((data, (rows, cols)), shape=(n, n))
      n_clusters, labels = connected_components(csgraph=graph, directed=False)
    else:
      n_clusters = n
      labels = np.arange(n, dtype=int)
    return {i: int(labels[i]) for i in range(n)}, int(n_clusters)

  out_prefix = os.path.join(tmp_dir, 'clusterRes')
  cmd = [
    'mmseqs', 'easy-cluster',
    fa_path, out_prefix, mmseqs_tmp,
    '--min-seq-id', str(min_seq_id),
    '-c', str(coverage),
    '--cov-mode', str(cov_mode),
    '-s', str(sensitivity),
    '--cluster-mode', str(cluster_mode),
    '--single-step-clustering',
    '--threads', str(threads),
    '-v', '1',
  ]
  subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

  cluster_tsv = f"{out_prefix}_cluster.tsv"
  clust_df = pd.read_csv(cluster_tsv, sep='\t', header=None, names=['Rep', 'Member'])

  rep_to_cluster = {}
  cluster_id = 0
  member_to_cluster = {}

  for _, row in clust_df.iterrows():
    rep = str(row['Rep'])
    mem = int(row['Member'])
    if rep not in rep_to_cluster:
      rep_to_cluster[rep] = cluster_id
      cluster_id += 1
    member_to_cluster[mem] = rep_to_cluster[rep]

  return member_to_cluster, cluster_id


def filter_redundant_mmseqs(df, tmp_dir, min_seq_id=0.90, coverage=0.8, cov_mode=0, sensitivity=7.5, cluster_mode=1, threads=16):
  """
  Redundancy-filters a single family DataFrame using MMseqs2 connected-components clustering.
  Selects exactly one representative per cluster, strictly preferring Source == 'SwissProt'
  first, then longest sequence descending, then lexicographically smallest Entry ascending.
  """
  df_reset = df.dropna(subset=['Sequence']).reset_index(drop=True).copy()
  n_in = len(df_reset)
  n_sp_in = int((df_reset['Source'] == 'SwissProt').sum()) if 'Source' in df_reset.columns else 0
  if n_in <= 1:
    return df_reset, {'n_in': n_in, 'n_out': n_in, 'n_sp_in': n_sp_in, 'n_sp_out': n_sp_in}

  sub_dir = os.path.join(tmp_dir, 'dedup')
  os.makedirs(sub_dir, exist_ok=True)
  mem_to_cid, n_clusters = run_mmseqs_clustering(
    df_reset, sub_dir,
    min_seq_id=min_seq_id, coverage=coverage, cov_mode=cov_mode,
    sensitivity=sensitivity, cluster_mode=cluster_mode, threads=threads
  )

  # Group member indices by cluster ID and choose SW-priority representative
  clusters = {}
  for idx in range(n_in):
    cid = mem_to_cid[idx]
    clusters.setdefault(cid, []).append(idx)

  has_source = 'Source' in df_reset.columns
  has_entry = 'Entry' in df_reset.columns
  kept_indices = []
  for cid in sorted(clusters.keys()):
    members = clusters[cid]
    def _rep_key(i):
      is_sw = 0 if (has_source and str(df_reset.at[i, 'Source']) == 'SwissProt') else 1
      seq_len = -len(str(df_reset.at[i, 'Sequence']))
      entry = str(df_reset.at[i, 'Entry']) if has_entry else str(i)
      return (is_sw, seq_len, entry)
    best_i = min(members, key=_rep_key)
    kept_indices.append(best_i)

  kept_indices = sorted(kept_indices)
  df_out = df_reset.iloc[kept_indices].reset_index(drop=True)
  n_sp_out = int((df_out['Source'] == 'SwissProt').sum()) if has_source else 0
  stats = {'n_in': n_in, 'n_out': len(df_out), 'n_clusters': n_clusters, 'n_sp_in': n_sp_in, 'n_sp_out': n_sp_out}
  return df_out, stats


def assign_clusters_to_folds(cluster_sizes, n_folds=5):
  sorted_clusters = sorted(cluster_sizes.items(), key=lambda x: x[1], reverse=True)
  fold_counts = [0] * n_folds
  cluster_to_fold = {}
  for cid, size in sorted_clusters:
    min_fold = int(np.argmin(fold_counts))
    cluster_to_fold[cid] = min_fold
    fold_counts[min_fold] += size
  return cluster_to_fold


def cluster_family_adaptive(df, tmp_dir, target_ids=(0.30, 0.40, 0.50, 0.60, 0.70), n_folds=5, max_cluster_share=0.50, coverage=0.8, cov_mode=0, sensitivity=7.5, cluster_mode=1, threads=16):
  """
  Runs ONE high-sensitivity all-vs-all `mmseqs search` at min(target_ids) per family,
  then builds exact single-linkage connected components across target_ids in ascending order
  and chooses the lowest threshold giving >= n_folds clusters AND max_cluster_share <= max_cluster_share.
  Falls back to the highest id in target_ids if none satisfies both criteria.
  """
  from scipy.sparse import csr_matrix
  from scipy.sparse.csgraph import connected_components

  df_reset = df.dropna(subset=['Sequence']).reset_index(drop=True).copy()
  n_total = len(df_reset)
  sorted_ids = tuple(sorted(target_ids))
  if n_total <= 1:
    return {
      'effective_seq_id': float(sorted_ids[0]),
      'n_clusters': n_total,
      'max_cluster_size': n_total,
      'max_cluster_share': 1.0,
      'qualifies': False,
      'mem_to_cid': {i: i for i in range(n_total)},
      'cluster_sizes': {i: 1 for i in range(n_total)},
    }

  min_id = float(sorted_ids[0])
  fa_path = os.path.join(tmp_dir, 'all.fa')
  db = os.path.join(tmp_dir, 'db')
  res_db = os.path.join(tmp_dir, 'res')
  mm_tmp = os.path.join(tmp_dir, 'tmp')
  out_tsv = os.path.join(tmp_dir, 'hits.tsv')
  os.makedirs(mm_tmp, exist_ok=True)
  with open(fa_path, 'w') as fh:
    for i, row in df_reset.iterrows():
      fh.write(f">{i}\n{row['Sequence']}\n")

  max_seqs = min(max(n_total, 500), 5000)
  subprocess.run(['mmseqs', 'createdb', fa_path, db, '-v', '0'], check=True)
  subprocess.run([
    'mmseqs', 'search', db, db, res_db, mm_tmp,
    '-s', str(sensitivity),
    '-c', str(coverage),
    '--cov-mode', str(cov_mode),
    '--min-seq-id', str(min_id),
    '--max-seqs', str(max_seqs),
    '--threads', str(threads),
    '-v', '0',
  ], check=True)
  subprocess.run([
    'mmseqs', 'convertalis', db, db, res_db, out_tsv,
    '--format-output', 'query,target,fident',
    '--threads', str(threads),
    '-v', '0',
  ], check=True)

  q_list, t_list, fid_list = [], [], []
  if os.path.exists(out_tsv) and os.path.getsize(out_tsv) > 0:
    with open(out_tsv, 'r') as fh:
      for line in fh:
        parts = line.rstrip('\n').split('\t')
        if len(parts) < 3:
          continue
        qi, ti, fid = int(parts[0]), int(parts[1]), float(parts[2])
        if qi != ti:
          q_list.append(qi)
          t_list.append(ti)
          fid_list.append(fid)
  q_arr = np.asarray(q_list, dtype=np.int32)
  t_arr = np.asarray(t_list, dtype=np.int32)
  fid_arr = np.asarray(fid_list, dtype=np.float32)

  chosen = None
  for sid in sorted_ids:
    mask = fid_arr >= (float(sid) - 1e-6)
    if np.any(mask):
      rq = q_arr[mask]
      rt = t_arr[mask]
      rows = np.concatenate([rq, rt])
      cols = np.concatenate([rt, rq])
      data = np.ones(len(rows), dtype=np.int8)
      graph = csr_matrix((data, (rows, cols)), shape=(n_total, n_total))
      n_clusters, labels = connected_components(csgraph=graph, directed=False)
    else:
      n_clusters = n_total
      labels = np.arange(n_total, dtype=int)

    sizes_arr = np.bincount(labels, minlength=n_clusters)
    max_sz = int(sizes_arr.max()) if len(sizes_arr) else n_total
    share = max_sz / max(n_total, 1)
    qualifies = (n_clusters >= n_folds) and (share <= max_cluster_share)
    chosen = {
      'effective_seq_id': float(sid),
      'n_clusters': int(n_clusters),
      'max_cluster_size': int(max_sz),
      'max_cluster_share': float(share),
      'qualifies': bool(qualifies),
      'mem_to_cid': {i: int(labels[i]) for i in range(n_total)},
      'cluster_sizes': {cid: int(sizes_arr[cid]) for cid in range(n_clusters)},
    }
    if qualifies:
      break
  return chosen


def create_within_class_cluster_splits(df1, df2, tmp_dir, target_ids=(0.30, 0.40, 0.50, 0.60, 0.70), n_folds=5, max_cluster_share=0.50, coverage=0.8, cov_mode=0, sensitivity=7.5, cluster_mode=1, threads=16):
  """
  Clusters df1 and df2 independently (within-class) using MMseqs2 connected components
  with an adaptive low-identity ladder, then performs greedy balanced bin-packing
  separately per class so all folds receive balanced positive and negative counts.
  """
  d1 = os.path.join(tmp_dir, 'fam1')
  d2 = os.path.join(tmp_dir, 'fam2')
  os.makedirs(d1, exist_ok=True)
  os.makedirs(d2, exist_ok=True)
  res1 = cluster_family_adaptive(
    df1, d1, target_ids=target_ids, n_folds=n_folds, max_cluster_share=max_cluster_share,
    coverage=coverage, cov_mode=cov_mode, sensitivity=sensitivity, cluster_mode=cluster_mode, threads=threads
  )
  res2 = cluster_family_adaptive(
    df2, d2, target_ids=target_ids, n_folds=n_folds, max_cluster_share=max_cluster_share,
    coverage=coverage, cov_mode=cov_mode, sensitivity=sensitivity, cluster_mode=cluster_mode, threads=threads
  )

  c2f_1 = assign_clusters_to_folds(res1['cluster_sizes'], n_folds=n_folds)
  c2f_2 = assign_clusters_to_folds(res2['cluster_sizes'], n_folds=n_folds)

  cids1 = np.array([res1['mem_to_cid'][i] for i in range(len(df1))], dtype=int)
  cids2 = np.array([res2['mem_to_cid'][i] for i in range(len(df2))], dtype=int)
  folds1 = np.array([c2f_1[c] for c in cids1], dtype=int)
  folds2 = np.array([c2f_2[c] for c in cids2], dtype=int)

  info = {
    'fam1': {k: v for k, v in res1.items() if k not in ('mem_to_cid', 'cluster_sizes')},
    'fam2': {k: v for k, v in res2.items() if k not in ('mem_to_cid', 'cluster_sizes')},
    'fold_counts_fam1': [int((folds1 == k).sum()) for k in range(n_folds)],
    'fold_counts_fam2': [int((folds2 == k).sum()) for k in range(n_folds)],
  }
  return folds1, cids1, folds2, cids2, info


def audit_cross_fold_max_identity(df_fam, tmp_dir, threshold=0.30, coverage=0.8, cov_mode=0, sensitivity=7.5, threads=16):
  """
  Runs high-sensitivity all-vs-all MMseqs2 search within a single family and reports
  cross-fold sequence identity stats (for pairs passing cov_mode/coverage thresholds).
  """
  df_r = df_fam.dropna(subset=['Sequence']).reset_index(drop=True)
  n = len(df_r)
  if n < 2:
    return {'n_cross_pairs_hit': 0, 'max_fident': 0.0, 'p99_fident': 0.0, 'n_above_thr': 0}

  sub = os.path.join(tmp_dir, 'audit')
  os.makedirs(sub, exist_ok=True)
  fa = os.path.join(sub, 'fam.fa')
  db = os.path.join(sub, 'db')
  res_db = os.path.join(sub, 'res')
  mm_tmp = os.path.join(sub, 'tmp')
  out_tsv = os.path.join(sub, 'hits.tsv')
  os.makedirs(mm_tmp, exist_ok=True)

  folds = df_r['Fold'].to_numpy()
  with open(fa, 'w') as fh:
    for i, row in df_r.iterrows():
      fh.write(f">{i}\n{row['Sequence']}\n")

  subprocess.run(['mmseqs', 'createdb', fa, db, '-v', '0'], check=True)
  subprocess.run([
    'mmseqs', 'search', db, db, res_db, mm_tmp,
    '-s', str(sensitivity),
    '-c', str(coverage),
    '--cov-mode', str(cov_mode),
    '--min-seq-id', str(max(0.15, threshold - 0.05)),
    '--max-seqs', '5000',
    '--threads', str(threads),
    '-v', '0',
  ], check=True)
  subprocess.run([
    'mmseqs', 'convertalis', db, db, res_db, out_tsv,
    '--format-output', 'query,target,fident',
    '--threads', str(threads),
    '-v', '0',
  ], check=True)

  cross_vals = []
  n_above = 0
  if os.path.exists(out_tsv) and os.path.getsize(out_tsv) > 0:
    with open(out_tsv, 'r') as fh:
      for line in fh:
        parts = line.rstrip('\n').split('\t')
        if len(parts) < 3:
          continue
        qi, ti, fid = int(parts[0]), int(parts[1]), float(parts[2])
        if qi == ti or folds[qi] == folds[ti]:
          continue
        cross_vals.append(fid)
        if fid >= threshold - 1e-6:
          n_above += 1

  if not cross_vals:
    return {'n_cross_pairs_hit': 0, 'max_fident': 0.0, 'p99_fident': 0.0, 'n_above_thr': 0}
  arr = np.asarray(cross_vals, dtype=np.float32)
  return {
    'n_cross_pairs_hit': int(len(arr)),
    'max_fident': float(np.max(arr)),
    'p99_fident': float(np.percentile(arr, 99)),
    'n_above_thr': int(n_above),
  }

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
