import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import argparse
import pandas as pd
import numpy as np
from src.config import DATASET_DIR, get_all_pairs, GROUPS, GPCR_SUPER, GPCR_SUB
from src.data.split import clean_species, create_species_disjoint_splits


def main():
  parser = argparse.ArgumentParser(description="Generate strict species-disjoint cross-validation splits (Protocol A).")
  parser.add_argument('--n-folds', type=int, default=5, help='Number of cross-validation folds (default: 5)')
  parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
  parser.add_argument('--pair', type=str, default=None, help='Specific pair to generate')
  args = parser.parse_args()

  out_dir = os.path.join(DATASET_DIR, 'species_splits')
  os.makedirs(out_dir, exist_ok=True)

  pairs = get_all_pairs()
  if args.pair:
    pairs = [p for p in pairs if f"{p[1]}_vs_{p[2]}" == args.pair]

  def load_family(group, family):
    folds_p = f'{DATASET_DIR}/{group}/{family}_folds.csv'
    tr_p = f'{DATASET_DIR}/{group}/{family}_train.csv'
    te_p = f'{DATASET_DIR}/{group}/{family}_test.csv'
    if os.path.exists(folds_p):
      df = pd.read_csv(folds_p)
    else:
      tr = pd.read_csv(tr_p)
      te = pd.read_csv(te_p)
      df = pd.concat([tr, te], ignore_index=True)

    df = df.dropna(subset=['Sequence']).drop_duplicates(subset=['Sequence']).reset_index(drop=True)
    if 'Organism' in df.columns:
      df['Species'] = df['Organism'].apply(clean_species)
    elif 'Species' in df.columns:
      df['Species'] = df['Species'].apply(clean_species)
    else:
      df['Species'] = 'Unknown'

    if 'Entry' not in df.columns:
      df['Entry'] = [f"{family}_{i}" for i in range(len(df))]
    return df

  summary_records = []

  print(f"Generating strict species-disjoint splits for {len(pairs)} paralog pairs...")
  for group, fam1, fam2 in pairs:
    pair_name = f"{fam1}_vs_{fam2}"
    df1 = load_family(group, fam1)
    df2 = load_family(group, fam2)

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
    pair_csv = os.path.join(out_dir, f"{pair_name}_folds.csv")
    combined_df.to_csv(pair_csv, index=False)

    f1_counts = metrics['fold_counts_fam1']
    f2_counts = metrics['fold_counts_fam2']

    summary_records.append({
      'Pair': pair_name,
      'Group': group,
      'Total_Seqs': len(combined_df),
      'Shared_Species': metrics['shared_species'],
      'Orphan_Species_Fam1': metrics['orphan_species_fam1'],
      'Orphan_Species_Fam2': metrics['orphan_species_fam2'],
      'Fold_0_Total': f1_counts[0] + f2_counts[0],
      'Fold_1_Total': f1_counts[1] + f2_counts[1],
      'Fold_2_Total': f1_counts[2] + f2_counts[2],
      'Fold_3_Total': f1_counts[3] + f2_counts[3],
      'Fold_4_Total': f1_counts[4] + f2_counts[4],
    })

    print(f"  {pair_name}: {metrics['shared_species']} shared species, {len(combined_df)} seqs across {args.n_folds} folds -> {pair_csv}")

  summary_csv = os.path.join(out_dir, "species_split_summary.csv")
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
  print(f"\nAll species-disjoint splits generated! Summary saved to {summary_csv}")


if __name__ == '__main__':
  main()
