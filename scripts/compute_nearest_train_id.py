"""
compute_nearest_train_id.py

For every sequence x in each held-out fold of datasets_v2/species_splits/, computes
the maximum sequence identity s_max(x) to same-class training sequences (Fold != fold(x))
using high-sensitivity MMseqs2 search (-s 7.5), plus an identity-stratified evaluator
for any saved out-of-fold test prediction CSVs.
"""

import argparse
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pandas as pd

from src.config import get_all_pairs

for b in [os.path.join(sys.prefix, 'bin'), os.path.join(os.environ.get('CONDA_PREFIX', ''), 'bin')]:
  if b and os.path.exists(b) and b not in os.environ.get('PATH', ''):
    os.environ['PATH'] = f"{b}:{os.environ.get('PATH', '')}"


def compute_family_nearest_train(df_fam, tmp_dir, sensitivity=7.5, coverage=0.80, cov_mode=0, threads=24):
  """
  Runs ONE all-vs-all `mmseqs search -s 7.5` within a family and extracts for each
  sequence i the maximum fident to any sequence j in a DIFFERENT fold (Fold[j] != Fold[i]).
  """
  df_r = df_fam.dropna(subset=['Sequence']).reset_index(drop=True)
  n = len(df_r)
  max_id = np.zeros(n, dtype=np.float32)
  if n < 2:
    return df_r['Entry'].tolist(), df_r['Fold'].tolist(), max_id

  fa = os.path.join(tmp_dir, 'fam.fa')
  db = os.path.join(tmp_dir, 'db')
  res_db = os.path.join(tmp_dir, 'res')
  mm_tmp = os.path.join(tmp_dir, 'tmp')
  out_tsv = os.path.join(tmp_dir, 'hits.tsv')
  os.makedirs(mm_tmp, exist_ok=True)

  with open(fa, 'w') as fh:
    for i, row in df_r.iterrows():
      fh.write(f">{i}\n{row['Sequence']}\n")

  folds = df_r['Fold'].to_numpy()
  subprocess.run(['mmseqs', 'createdb', fa, db, '-v', '0'], check=True)
  subprocess.run([
    'mmseqs', 'search', db, db, res_db, mm_tmp,
    '-s', str(sensitivity),
    '-c', str(coverage),
    '--cov-mode', str(cov_mode),
    '--min-seq-id', '0.15',
    '--max-seqs', str(min(max(n, 300), 2000)),
    '--threads', str(threads),
    '-v', '0',
  ], check=True)
  subprocess.run([
    'mmseqs', 'convertalis', db, db, res_db, out_tsv,
    '--format-output', 'query,target,fident',
    '--threads', str(threads),
    '-v', '0',
  ], check=True)

  if os.path.exists(out_tsv) and os.path.getsize(out_tsv) > 0:
    with open(out_tsv, 'r') as fh:
      for line in fh:
        parts = line.rstrip('\n').split('\t')
        if len(parts) < 3:
          continue
        qi, ti, fid = int(parts[0]), int(parts[1]), float(parts[2])
        if qi == ti or folds[qi] == folds[ti]:
          continue
        if fid > max_id[qi]:
          max_id[qi] = fid
        if fid > max_id[ti]:
          max_id[ti] = fid

  return df_r['Entry'].tolist(), df_r['Fold'].tolist(), max_id


def main():
  parser = argparse.ArgumentParser(description='Compute nearest same-class training identity per test sequence')
  parser.add_argument('--splits-dir', type=str, default='datasets_v2/species_splits')
  parser.add_argument('--out-csv', type=str, default='datasets_v2/species_splits/test_nearest_train_id.csv')
  parser.add_argument('--sensitivity', type=float, default=7.5)
  parser.add_argument('--coverage', type=float, default=0.80)
  parser.add_argument('--cov-mode', type=int, default=0)
  parser.add_argument('--threads', type=int, default=24)
  args = parser.parse_args()

  rows = []
  pairs = get_all_pairs()
  with tempfile.TemporaryDirectory(prefix='nn_id_') as tmp:
    for idx, (g, f1, f2) in enumerate(pairs, 1):
      pair_name = f'{f1}_vs_{f2}'
      df = pd.read_csv(os.path.join(args.splits_dir, f'{pair_name}_folds.csv')).dropna(subset=['Sequence']).reset_index(drop=True)
      for fam in (f1, f2):
        sub = df[df['Family'] == fam].reset_index(drop=True)
        fdir = os.path.join(tmp, f'{pair_name}__{fam}')
        os.makedirs(fdir, exist_ok=True)
        entries, folds, mids = compute_family_nearest_train(
          sub, fdir, sensitivity=args.sensitivity, coverage=args.coverage,
          cov_mode=args.cov_mode, threads=args.threads
        )
        for e, fo, mv in zip(entries, folds, mids):
          rows.append({
            'Pair': pair_name,
            'Family': fam,
            'Entry': e,
            'Fold': int(fo),
            'Nearest_Train_ID': round(float(mv), 4),
          })
      sub_p = [r['Nearest_Train_ID'] for r in rows if r['Pair'] == pair_name]
      print(f'[{idx:2d}/{len(pairs)}] {pair_name:<45} n={len(sub_p):5d} | '
            f'med={np.median(sub_p):.3f} | <0.40: {sum(x < 0.40 for x in sub_p):4d} | '
            f'0.40-0.60: {sum(0.40 <= x < 0.60 for x in sub_p):4d} | '
            f'0.60-0.80: {sum(0.60 <= x < 0.80 for x in sub_p):4d} | '
            f'>=0.80: {sum(x >= 0.80 for x in sub_p):4d}', flush=True)

  out_df = pd.DataFrame(rows)
  os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
  out_df.to_csv(args.out_csv, index=False)
  print(f'\nSaved {len(out_df)} rows -> {args.out_csv}', flush=True)


if __name__ == '__main__':
  main()
