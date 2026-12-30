"""Compute exhaustive MMseqs2 within-class and inter-class pairwise sequence identity."""

import argparse
import os
import pickle
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pandas as pd

from src.config import DATASET_DIR, RESULTS_DIR, SWISSPROT_SPLITS_DIR, get_all_pairs
from src.scoring.identity import compute_mmseqs_pairwise_identity, subsample_sequences


def _load_pair_sequences(group, fam1, fam2, dataset_mode, splits_dir=None):
  """Loads deduplicated per-family sequences for Full or Swiss-Prot datasets."""
  pair_name = f"{fam1}_vs_{fam2}"
  if splits_dir is not None:
    split_csv = os.path.join(splits_dir, f"{pair_name}_folds.csv")
    df = pd.read_csv(split_csv).dropna(subset=['Sequence'])
    s1 = df[df['Family'] == fam1]['Sequence'].tolist()
    s2 = df[df['Family'] == fam2]['Sequence'].tolist()
    return s1, s2
  if dataset_mode == 'swissprot':
    split_csv = os.path.join(SWISSPROT_SPLITS_DIR, f"{pair_name}_folds.csv")
    df = pd.read_csv(split_csv).dropna(subset=['Sequence'])
    s1 = df[df['Family'] == fam1]['Sequence'].tolist()
    s2 = df[df['Family'] == fam2]['Sequence'].tolist()
    return s1, s2

  split_csv = os.path.join(DATASET_DIR, 'species_splits', f"{pair_name}_folds.csv")
  if os.path.exists(split_csv):
    df = pd.read_csv(split_csv).dropna(subset=['Sequence'])
    s1 = df[df['Family'] == fam1]['Sequence'].tolist()
    s2 = df[df['Family'] == fam2]['Sequence'].tolist()
    return s1, s2

  def _load_legacy(fam):
    frames = []
    for suffix in ('train', 'test'):
      p = os.path.join(DATASET_DIR, group, f"{fam}_{suffix}.csv")
      if os.path.exists(p):
        frames.append(pd.read_csv(p))
    combined = pd.concat(frames, ignore_index=True).dropna(subset=['Sequence'])
    return combined['Sequence'].drop_duplicates().tolist()

  return _load_legacy(fam1), _load_legacy(fam2)


def _summarize(pair_name, group, fam1, fam2, n1_raw, n2_raw, n1_sub, n2_sub, w1, inter, w2):
  rows = []
  for label, arr in [('Within_Fam1', w1), ('Inter_Class', inter), ('Within_Fam2', w2)]:
    if len(arr) == 0:
      continue
    rows.append({
      'Pair': pair_name,
      'Group': group,
      'Fam1': fam1,
      'Fam2': fam2,
      'Comparison': label,
      'Fam1_Total_Seqs': n1_raw,
      'Fam2_Total_Seqs': n2_raw,
      'Fam1_Sampled_Seqs': n1_sub,
      'Fam2_Sampled_Seqs': n2_sub,
      'Num_Pairs': int(len(arr)),
      'Median': float(np.median(arr)),
      'Q25': float(np.percentile(arr, 25)),
      'Q75': float(np.percentile(arr, 75)),
      'Mean': float(np.mean(arr)),
      'Std': float(np.std(arr)),
      'Min': float(np.min(arr)),
      'Max': float(np.max(arr)),
    })
  return rows


def main():
  parser = argparse.ArgumentParser(description="Compute MMseqs2 pairwise within-class and inter-class sequence identities.")
  parser.add_argument('--dataset-mode', type=str, choices=['full', 'swissprot'], default='full',
                      help='Dataset partition to evaluate (default: full)')
  parser.add_argument('--max-seqs', type=int, default=500,
                      help='Deterministic sequence subsample cap per family (default: 500; 0 disables)')
  parser.add_argument('--seq-id-mode', type=int, choices=[0, 1, 2], default=2,
                      help='MMseqs2 identity denominator: 0=alnlen, 1=shorter, 2=longer (default: 2)')
  parser.add_argument('--seed', type=int, default=42, help='Random seed for subsampling (default: 42)')
  parser.add_argument('--threads', type=int, default=16, help='MMseqs2 CPU threads (default: 16)')
  parser.add_argument('--pair', type=str, default=None, help='Specific pair to compute (e.g. cdk1_vs_cdk2)')
  parser.add_argument('--splits-dir', type=str, default=None, help='Optional override directory containing {pair}_folds.csv')
  parser.add_argument('--out-dir', type=str, default=None, help='Optional override output directory for identity pkls/csv')
  parser.add_argument('--redo', action='store_true', help='Recompute even if already cached')
  args = parser.parse_args()

  max_seqs = None if args.max_seqs <= 0 else args.max_seqs
  out_dir = args.out_dir if args.out_dir is not None else os.path.join(RESULTS_DIR, 'identity')
  os.makedirs(out_dir, exist_ok=True)

  within_path = os.path.join(out_dir, f'within_class_{args.dataset_mode}.pkl')
  inter_path = os.path.join(out_dir, f'inter_class_{args.dataset_mode}.pkl')
  summary_path = os.path.join(out_dir, f'identity_summary_{args.dataset_mode}.csv')

  within_scores = {}
  if not args.redo and os.path.exists(within_path):
    with open(within_path, 'rb') as fh:
      within_scores = pickle.load(fh)

  inter_scores = {}
  if not args.redo and os.path.exists(inter_path):
    with open(inter_path, 'rb') as fh:
      inter_scores = pickle.load(fh)

  pairs = get_all_pairs()
  if args.pair:
    pairs = [p for p in pairs if f"{p[1]}_vs_{p[2]}" == args.pair]

  # Purge any stale dropped pairs when running full suite
  active_pair_names = {f"{p[1]}_vs_{p[2]}" for p in get_all_pairs()}
  active_fam_names = {f for p in get_all_pairs() for f in (p[1], p[2])}
  if not args.pair:
    within_scores = {k: v for k, v in within_scores.items() if k in active_fam_names}
    inter_scores = {k: v for k, v in inter_scores.items() if k in active_pair_names}

  summary_rows = []

  for idx, (group, fam1, fam2) in enumerate(pairs, 1):
    pair_name = f"{fam1}_vs_{fam2}"
    raw_s1, raw_s2 = _load_pair_sequences(group, fam1, fam2, args.dataset_mode, splits_dir=args.splits_dir)
    s1 = subsample_sequences(raw_s1, max_seqs=max_seqs, seed=args.seed)
    s2 = subsample_sequences(raw_s2, max_seqs=max_seqs, seed=args.seed)

    if args.redo or fam1 not in within_scores:
      print(f"[{idx}/{len(pairs)}] Within-class {fam1} ({len(s1)}/{len(raw_s1)} seqs)...")
      within_scores[fam1] = compute_mmseqs_pairwise_identity(
        s1, seqs2=None, seq_id_mode=args.seq_id_mode, threads=args.threads
      )
    if args.redo or fam2 not in within_scores:
      print(f"[{idx}/{len(pairs)}] Within-class {fam2} ({len(s2)}/{len(raw_s2)} seqs)...")
      within_scores[fam2] = compute_mmseqs_pairwise_identity(
        s2, seqs2=None, seq_id_mode=args.seq_id_mode, threads=args.threads
      )
    if args.redo or pair_name not in inter_scores:
      print(f"[{idx}/{len(pairs)}] Inter-class {pair_name} ({len(s1)} x {len(s2)})...")
      inter_scores[pair_name] = compute_mmseqs_pairwise_identity(
        s1, seqs2=s2, seq_id_mode=args.seq_id_mode, threads=args.threads
      )

    w1 = within_scores[fam1]
    w2 = within_scores[fam2]
    inter = inter_scores[pair_name]
    summary_rows.extend(_summarize(
      pair_name, group, fam1, fam2,
      len(raw_s1), len(raw_s2), len(s1), len(s2),
      w1, inter, w2
    ))
    print(
      f"  {pair_name} [{args.dataset_mode}]: "
      f"{fam1} med={np.median(w1):.3f} | inter med={np.median(inter):.3f} | {fam2} med={np.median(w2):.3f}"
    )

  with open(within_path, 'wb') as fh:
    pickle.dump(within_scores, fh)
  with open(inter_path, 'wb') as fh:
    pickle.dump(inter_scores, fh)

  df_sum = pd.DataFrame(summary_rows)
  if args.pair and os.path.exists(summary_path):
    df_old = pd.read_csv(summary_path)
    df_old = df_old[df_old['Pair'] != args.pair]
    df_sum = pd.concat([df_old, df_sum], ignore_index=True)
  df_sum.to_csv(summary_path, index=False)
  print(f"\nSaved MMseqs2 identity outputs ({args.dataset_mode}) to {out_dir}")


if __name__ == '__main__':
  main()
