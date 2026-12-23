import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import argparse
import pandas as pd
import numpy as np

from src.config import DATASET_DIR, SWISSPROT_SPLITS_DIR, get_all_pairs
from src.data.split import create_species_disjoint_splits

parser = argparse.ArgumentParser(description="Create 5-fold strict species-disjoint splits using only Swiss-Prot data (Protocol A)")
parser.add_argument('--n-folds', type=int, default=5, help='Number of cross-validation folds (default: 5)')
parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility (default: 42)')
parser.add_argument('--pair', type=str, default=None, help='Specific pair to process (e.g. c3_nsat_vs_c4_nsat)')
args = parser.parse_args()

os.makedirs(SWISSPROT_SPLITS_DIR, exist_ok=True)

pairs = get_all_pairs()
if args.pair:
  pairs = [p for p in pairs if f"{p[1]}_vs_{p[2]}" == args.pair]

summary_records = []

print(f"Creating {args.n_folds}-fold strict species-disjoint cross-validation splits on Swiss-Prot data...")

for group, fam1, fam2 in pairs:
  pair_name = f"{fam1}_vs_{fam2}"
  species_csv = f"{DATASET_DIR}/species_splits/{pair_name}_folds.csv"

  if not os.path.exists(species_csv):
    print(f"  Warning: {species_csv} not found, skipping {pair_name}")
    continue

  df = pd.read_csv(species_csv)
  sp_df = df[df['Source'] == 'SwissProt'].copy().reset_index(drop=True)

  df1 = sp_df[sp_df['Family'] == fam1].reset_index(drop=True)
  df2 = sp_df[sp_df['Family'] == fam2].reset_index(drop=True)

  n1 = len(df1)
  n2 = len(df2)
  if n1 == 0 or n2 == 0:
    print(f"  Error: {pair_name} has insufficient Swiss-Prot entries ({fam1}={n1}, {fam2}={n2})")
    continue

  folds1, folds2, metrics = create_species_disjoint_splits(
    df1, df2, n_folds=args.n_folds, random_state=args.seed
  )

  df1_out = df1.copy()
  df1_out['Fold'] = folds1
  df1_out['Family'] = fam1

  df2_out = df2.copy()
  df2_out['Fold'] = folds2
  df2_out['Family'] = fam2

  combined_df = pd.concat([df1_out, df2_out], ignore_index=True)
  out_csv = f"{SWISSPROT_SPLITS_DIR}/{pair_name}_folds.csv"
  combined_df.to_csv(out_csv, index=False)

  # Verify zero species leakage across all folds
  for k in range(args.n_folds):
    tr_sp = set(combined_df.loc[combined_df['Fold'] != k, 'Species']) - {'Unknown'}
    te_sp = set(combined_df.loc[combined_df['Fold'] == k, 'Species']) - {'Unknown'}
    leakage = tr_sp.intersection(te_sp)
    assert len(leakage) == 0, f"Species leakage detected in {pair_name} fold {k}: {leakage}"

  f1_counts = metrics['fold_counts_fam1']
  f2_counts = metrics['fold_counts_fam2']

  print(f"  {pair_name}: Total SP={len(combined_df)} ({fam1}={n1}, {fam2}={n2}), {metrics['shared_species']} shared species -> {out_csv}")

  summary_records.append({
    'Pair': pair_name,
    'Group': group,
    'Family_1': fam1,
    'Family_1_SP_Seqs': n1,
    'Family_2': fam2,
    'Family_2_SP_Seqs': n2,
    'Total_SP_Seqs': len(combined_df),
    'Shared_Species': metrics['shared_species'],
    'Fold_0_Seqs': f1_counts[0] + f2_counts[0],
    'Fold_1_Seqs': f1_counts[1] + f2_counts[1],
    'Fold_2_Seqs': f1_counts[2] + f2_counts[2],
    'Fold_3_Seqs': f1_counts[3] + f2_counts[3],
    'Fold_4_Seqs': f1_counts[4] + f2_counts[4],
  })

summary_csv = f"{SWISSPROT_SPLITS_DIR}/swissprot_species_split_summary.csv"
if args.pair and os.path.exists(summary_csv):
  try:
    df_existing = pd.read_csv(summary_csv)
    df_existing = df_existing[df_existing['Pair'] != args.pair]
    summary_df = pd.concat([df_existing, pd.DataFrame(summary_records)], ignore_index=True)
  except Exception:
    summary_df = pd.DataFrame(summary_records)
else:
  summary_df = pd.DataFrame(summary_records)

summary_df.to_csv(summary_csv, index=False)

print(f"\nAll Swiss-Prot species-disjoint splits created successfully.")
print(f"Splits saved in: {SWISSPROT_SPLITS_DIR}/")
print(f"Summary saved in: {summary_csv}")
