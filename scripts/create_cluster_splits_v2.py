"""
create_cluster_splits_v2.py

Builds verified, within-class low-identity MMseqs2 cluster-disjoint 5-fold splits
across all 24 paralog pairs (39 families) from datasets_v2/filtered/.

Modes:
  --audit-only : Evaluates cluster counts & largest-cluster shares across
                 target_ids (default: 0.30, 0.40, 0.50, 0.60, 0.70) for all 39 families.
  (default)    : Generates balanced per-class cluster-disjoint 5-fold CSVs,
                 summary CSV, and high-sensitivity cross-fold leakage audit CSV.
"""

import argparse
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pandas as pd

from src.config import get_all_pairs
from src.data.split import (
  audit_cross_fold_max_identity,
  clean_species,
  cluster_family_adaptive,
  create_within_class_cluster_splits,
  run_mmseqs_clustering,
)

# Ensure active conda environment bin is on PATH for mmseqs
for b in [os.path.join(sys.prefix, 'bin'), os.path.join(os.environ.get('CONDA_PREFIX', ''), 'bin')]:
  if b and os.path.exists(b) and b not in os.environ.get('PATH', ''):
    os.environ['PATH'] = f"{b}:{os.environ.get('PATH', '')}"


def load_filtered_family(data_dir, group, fam):
  p_new = os.path.join(data_dir, 'filtered', group, f'{fam}.csv')
  if os.path.exists(p_new):
    df = pd.read_csv(p_new)
  else:
    tr = pd.read_csv(os.path.join(data_dir, group, f'{fam}_train.csv'))
    te = pd.read_csv(os.path.join(data_dir, group, f'{fam}_test.csv'))
    df = pd.concat([tr, te], ignore_index=True)

  df = df.dropna(subset=['Sequence']).drop_duplicates(subset=['Sequence']).reset_index(drop=True)
  if 'Organism' in df.columns:
    df['Species'] = df['Organism'].apply(clean_species)
  elif 'Species' in df.columns:
    df['Species'] = df['Species'].apply(clean_species)
  else:
    df['Species'] = 'Unknown'
  if 'Entry' not in df.columns or df['Entry'].isna().any():
    raise ValueError(f"Missing Entry IDs in family {fam}")
  if df['Entry'].duplicated().any():
    df = df.drop_duplicates(subset=['Entry'], keep='first').reset_index(drop=True)
  return df


def main():
  parser = argparse.ArgumentParser(description='Create verified within-class MMseqs2 cluster-disjoint 5-fold splits (v2)')
  parser.add_argument('--data-dir', type=str, default='datasets_v2')
  parser.add_argument('--out-dir', type=str, default=None, help='Default: {data_dir}/cluster_splits')
  parser.add_argument('--target-ids', type=float, nargs='+', default=[0.30, 0.40, 0.50, 0.60, 0.70])
  parser.add_argument('--n-folds', type=int, default=5)
  parser.add_argument('--max-cluster-share', type=float, default=0.50)
  parser.add_argument('--coverage', type=float, default=0.80)
  parser.add_argument('--cov-mode', type=int, default=0)
  parser.add_argument('--sensitivity', type=float, default=7.5)
  parser.add_argument('--cluster-mode', type=int, default=1)
  parser.add_argument('--threads', type=int, default=24)
  parser.add_argument('--pair', type=str, default=None)
  parser.add_argument('--audit-only', action='store_true')
  parser.add_argument('--skip-leakage-search', action='store_true')
  args = parser.parse_args()

  out_dir = args.out_dir if args.out_dir else os.path.join(args.data_dir, 'cluster_splits')
  os.makedirs(out_dir, exist_ok=True)
  target_ids = tuple(sorted(args.target_ids))

  pairs = get_all_pairs()
  if args.pair:
    pairs = [p for p in pairs if f"{p[1]}_vs_{p[2]}" == args.pair]

  # Unique (group, fam) list preserving deterministic order
  fam_list = []
  seen_f = set()
  for g, f1, f2 in pairs:
    for f in (f1, f2):
      if f not in seen_f:
        seen_f.add(f)
        fam_list.append((g, f))

  if args.audit_only:
    print(f"Running cluster-count feasibility audit across {len(fam_list)} families, target_ids={target_ids}...", flush=True)
    rows = []
    with tempfile.TemporaryDirectory(prefix='mmseqs_audit_') as tmpdir:
      for idx, (g, fam) in enumerate(fam_list, 1):
        df = load_filtered_family(args.data_dir, g, fam)
        n = len(df)
        n_sp = int((df['Source'] == 'SwissProt').sum()) if 'Source' in df.columns else 0
        rec = {'Family': fam, 'Group': g, 'N': n, 'N_SP': n_sp}
        eff_id = target_ids[-1]
        picked = False
        for sid in target_ids:
          sub = os.path.join(tmpdir, f'{fam}_{int(round(sid * 100))}')
          os.makedirs(sub, exist_ok=True)
          m2c, n_cl = run_mmseqs_clustering(
            df, sub, min_seq_id=sid, coverage=args.coverage, cov_mode=args.cov_mode,
            sensitivity=args.sensitivity, cluster_mode=args.cluster_mode, threads=args.threads
          )
          sizes = {}
          for i in range(n):
            cid = m2c[i]
            sizes[cid] = sizes.get(cid, 0) + 1
          share = max(sizes.values()) / max(n, 1) if sizes else 1.0
          tag = int(round(sid * 100))
          rec[f'C_{tag}'] = int(n_cl)
          rec[f'MaxShare_{tag}'] = round(float(share), 3)
          if not picked and n_cl >= args.n_folds and share <= args.max_cluster_share:
            eff_id = sid
            picked = True
        rec['Effective_Seq_ID'] = eff_id
        rec['Qualified'] = picked
        rows.append(rec)
        print(f"[{idx:2d}/{len(fam_list)}] {fam:<24} N={n:5d} SP={n_sp:4d} -> eff_id={eff_id:.2f} (qual={picked}) "
              + ' '.join(f"{int(round(s*100))}:{rec[f'C_{int(round(s*100))}']}({rec[f'MaxShare_{int(round(s*100))}']:.2f})" for s in target_ids),
              flush=True)
    out_csv = os.path.join(args.data_dir, 'cluster_feasibility_audit.csv')
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\nSaved feasibility audit -> {out_csv}", flush=True)
    return

  # Build mode: cluster each unique family once, reuse across pairs containing that family!
  print(f"Building within-class cluster-disjoint {args.n_folds}-fold splits for {len(pairs)} pairs ({len(fam_list)} unique families)...", flush=True)
  print(f"  target_ids={target_ids}, cov={args.coverage}, cov_mode={args.cov_mode}, s={args.sensitivity}, cluster_mode={args.cluster_mode}, max_share={args.max_cluster_share}", flush=True)

  fam_cache = {}
  leak_rows = []
  t0_all = time.time()

  with tempfile.TemporaryDirectory(prefix='mmseqs_v2_splits_') as tmpdir:
    for idx, (g, fam) in enumerate(fam_list, 1):
      df = load_filtered_family(args.data_dir, g, fam)
      fdir = os.path.join(tmpdir, fam)
      os.makedirs(fdir, exist_ok=True)
      res = cluster_family_adaptive(
        df, fdir, target_ids=target_ids, n_folds=args.n_folds,
        max_cluster_share=args.max_cluster_share, coverage=args.coverage,
        cov_mode=args.cov_mode, sensitivity=args.sensitivity,
        cluster_mode=args.cluster_mode, threads=args.threads
      )
      cids = np.array([res['mem_to_cid'][i] for i in range(len(df))], dtype=int)
      # Per-class balanced greedy bin-packing of clusters into folds
      sorted_cl = sorted(res['cluster_sizes'].items(), key=lambda x: x[1], reverse=True)
      fold_counts = [0] * args.n_folds
      c2f = {}
      for cid, sz in sorted_cl:
        mf = int(np.argmin(fold_counts))
        c2f[cid] = mf
        fold_counts[mf] += sz
      folds = np.array([c2f[c] for c in cids], dtype=int)

      df_out = df.copy()
      df_out['Cluster_ID'] = [f"{fam}_c{c}" for c in cids]
      df_out['Effective_Seq_ID'] = res['effective_seq_id']
      df_out['Fold'] = folds
      df_out['Family'] = fam

      # Strict invariants per family
      for k in range(args.n_folds):
        tr_c = set(df_out.loc[df_out['Fold'] != k, 'Cluster_ID'])
        te_c = set(df_out.loc[df_out['Fold'] == k, 'Cluster_ID'])
        assert len(tr_c & te_c) == 0, f"Cluster overlap in {fam} fold {k}"
        tr_s = set(df_out.loc[df_out['Fold'] != k, 'Sequence'])
        te_s = set(df_out.loc[df_out['Fold'] == k, 'Sequence'])
        assert len(tr_s & te_s) == 0, f"Sequence overlap in {fam} fold {k}"
        assert (df_out['Fold'] == k).sum() > 0, f"Empty fold {k} in {fam}"

      leak = {'n_cross_pairs_hit': 0, 'max_fident': np.nan, 'p99_fident': np.nan, 'n_above_thr': 0}
      if not args.skip_leakage_search:
        leak = audit_cross_fold_max_identity(
          df_out, fdir, threshold=res['effective_seq_id'],
          coverage=args.coverage, cov_mode=args.cov_mode,
          sensitivity=args.sensitivity, threads=args.threads
        )

      fam_cache[fam] = (df_out, res, fold_counts, leak)
      leak_rows.append({
        'Family': fam,
        'Group': g,
        'N': len(df_out),
        'Effective_Seq_ID': res['effective_seq_id'],
        'N_Clusters': res['n_clusters'],
        'Max_Cluster_Share': round(res['max_cluster_share'], 4),
        'Qualified': res['qualifies'],
        'Fold_Counts': str(fold_counts),
        'CrossFold_Hits': leak['n_cross_pairs_hit'],
        'CrossFold_Max_Fident': round(leak['max_fident'], 4) if pd.notna(leak['max_fident']) else np.nan,
        'CrossFold_P99_Fident': round(leak['p99_fident'], 4) if pd.notna(leak['p99_fident']) else np.nan,
        'CrossFold_Above_EffID': leak['n_above_thr'],
      })
      print(f"[{idx:2d}/{len(fam_list)}] {fam:<24} N={len(df_out):5d} id={res['effective_seq_id']:.2f} "
            f"cl={res['n_clusters']:5d} max_sh={res['max_cluster_share']:.2f} folds={fold_counts} "
            f"| audit max={leak['max_fident']:.3f} above={leak['n_above_thr']}", flush=True)

  # Write pair-level *_folds.csv and pair summary
  summary_rows = []
  for g, f1, f2 in pairs:
    pair_name = f"{f1}_vs_{f2}"
    d1, r1, fc1, l1 = fam_cache[f1]
    d2, r2, fc2, l2 = fam_cache[f2]
    # Remove any ambiguous cross-class Entry or Sequence overlaps from BOTH classes
    dup_entries = set(d1['Entry']) & set(d2['Entry'])
    dup_seqs = set(d1['Sequence']) & set(d2['Sequence'])
    if dup_entries or dup_seqs:
      print(f"  [CLEAN] {pair_name}: removing {len(dup_entries)} shared Entry IDs and {len(dup_seqs)} shared sequences from both classes", flush=True)
      d1 = d1[~d1['Entry'].isin(dup_entries) & ~d1['Sequence'].isin(dup_seqs)].reset_index(drop=True)
      d2 = d2[~d2['Entry'].isin(dup_entries) & ~d2['Sequence'].isin(dup_seqs)].reset_index(drop=True)
    comb = pd.concat([d1, d2], ignore_index=True)

    # Pair-level safety assertions
    assert not comb['Entry'].duplicated().any(), f"Duplicate Entry across classes in {pair_name}"
    assert not (set(d1['Sequence']) & set(d2['Sequence'])), f"Duplicate Sequence across classes in {pair_name}"
    for k in range(args.n_folds):
      assert ((comb['Fold'] == k) & (comb['Family'] == f1)).sum() > 0, f"Empty {f1} in fold {k} of {pair_name}"
      assert ((comb['Fold'] == k) & (comb['Family'] == f2)).sum() > 0, f"Empty {f2} in fold {k} of {pair_name}"
      tr_e = set(comb.loc[comb['Fold'] != k, 'Entry'])
      te_e = set(comb.loc[comb['Fold'] == k, 'Entry'])
      assert len(tr_e & te_e) == 0, f"Entry overlap in {pair_name} fold {k}"

    out_csv = os.path.join(out_dir, f"{pair_name}_folds.csv")
    comb.to_csv(out_csv, index=False)

    n_sp1 = int((d1['Source'] == 'SwissProt').sum()) if 'Source' in d1.columns else 0
    n_sp2 = int((d2['Source'] == 'SwissProt').sum()) if 'Source' in d2.columns else 0
    summary_rows.append({
      'Pair': pair_name,
      'Group': g,
      'N_Total': len(comb),
      'N_Fam1': len(d1),
      'N_Fam2': len(d2),
      'N_SP1': n_sp1,
      'N_SP2': n_sp2,
      'EffID_Fam1': r1['effective_seq_id'],
      'EffID_Fam2': r2['effective_seq_id'],
      'Clusters_Fam1': r1['n_clusters'],
      'Clusters_Fam2': r2['n_clusters'],
      'MaxShare_Fam1': round(r1['max_cluster_share'], 4),
      'MaxShare_Fam2': round(r2['max_cluster_share'], 4),
      'Folds_Fam1': str(fc1),
      'Folds_Fam2': str(fc2),
    })

  sum_path = os.path.join(out_dir, 'cluster_split_summary.csv')
  leak_path = os.path.join(out_dir, 'cross_fold_leakage_audit.csv')
  pd.DataFrame(summary_rows).to_csv(sum_path, index=False)
  pd.DataFrame(leak_rows).to_csv(leak_path, index=False)
  print(f"\nDone in {time.time() - t0_all:.1f}s -> {out_dir}")
  print(f"Summary: {sum_path}")
  print(f"Leakage audit: {leak_path}")


if __name__ == '__main__':
  main()