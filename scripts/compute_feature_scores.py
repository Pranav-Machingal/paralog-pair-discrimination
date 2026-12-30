import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import argparse
import pandas as pd
import numpy as np

from src.config import DATASET_DIR, RESULTS_DIR, SWISSPROT_SPLITS_DIR, get_all_pairs
from src.features import FEATURE_FUNCS
from src.features.composition import STANDARD_AMINO_ACIDS
from src.scoring import compute_scores, compute_aa_scores

parser = argparse.ArgumentParser(description="Compute MCI and SV scores using JAX (GPU) or Gurobi (CPU)")
parser.add_argument('--features', nargs='+', default=['aac', '2oaac', 'dpc'], help='Features to compute scores for (e.g. aac 2oaac dpc)')
parser.add_argument('--split-type', type=str, choices=['species', 'cluster'], default='species', help='Split strategy: species (default Protocol A) or cluster (legacy MMseqs2 80%%)')
parser.add_argument('--dataset-mode', type=str, choices=['full', 'swissprot'], default='full', help='Dataset mode: full (SwissProt+TrEMBL) or swissprot (Swiss-Prot only)')
parser.add_argument('--splits-dir', type=str, default=None, help='Optional override directory containing {pair}_folds.csv')
parser.add_argument('--out-file', type=str, default=None, help='Optional override path for feature importance output CSV')
parser.add_argument('--per-fold', action='store_true', help='Compute scores per fold (Fold!=k for k=0..4) with decoupled fold columns + Mean/Std (default True for swissprot mode)')
parser.add_argument('--n-folds', type=int, default=5, help='Number of cross-validation folds when --per-fold is active (default: 5)')
parser.add_argument('--backend', type=str, choices=['jax', 'gurobi'], default='jax', help='Optimization backend (default: jax)')
parser.add_argument('--permutations', type=int, default=500, help='Number of permutations for SVEA (default: 500)')
parser.add_argument('--alpha', type=float, default=0.5, help='Class loss weight alpha (default: 0.5)')
parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
parser.add_argument('--workers', type=int, default=10, help='Workers for Gurobi backend')
parser.add_argument('--redo', action='store_true', help='Recompute even if already in results')
parser.add_argument('--pair', type=str, default=None, help='Specific pair to process (e.g. c3_nsat_vs_c4_nsat)')
args = parser.parse_args()

np.random.seed(args.seed)
os.makedirs(RESULTS_DIR, exist_ok=True)

is_per_fold = bool(args.per_fold or args.dataset_mode == 'swissprot')
if args.out_file is not None:
  out_file = args.out_file
elif args.dataset_mode == 'swissprot':
  out_file = f'{RESULTS_DIR}/feature_importance_scores_swissprot_only.csv'
else:
  out_file = f'{RESULTS_DIR}/feature_importance_scores.csv'
os.makedirs(os.path.dirname(os.path.abspath(out_file)), exist_ok=True)

existing_results = []
computed_tasks = set()
if os.path.exists(out_file):
  try:
    df_ex = pd.read_csv(out_file)
    existing_results = df_ex.to_dict('records')
    check_col = f'MCI_Score_Fold{args.n_folds - 1}' if is_per_fold else 'MCI_Argmax'
    for r in existing_results:
      val = r.get(check_col)
      if pd.notna(val) and str(val).strip() != '':
        computed_tasks.add((r['Pair'], r['Feature_Group']))
  except pd.errors.EmptyDataError:
    pass

for f in args.features:
  if f not in FEATURE_FUNCS:
    print(f"Error: Feature '{f}' not recognized. Available: {list(FEATURE_FUNCS.keys())}")
    sys.exit(1)

pairs = get_all_pairs()
if args.pair:
  pairs = [p for p in pairs if f"{p[1]}_vs_{p[2]}" == args.pair]


AA_GROUPED_FEATURES = ('2oaac', 'dpc', '3oaac', 'tpc')


def load_cluster_data(group, family, active_features):
  """Loads legacy MMseqs2 cluster-split training data and extracts requested features."""
  folds_p = f'{DATASET_DIR}/{group}/{family}_folds.csv'
  if os.path.exists(folds_p):
    df = pd.read_csv(folds_p)
    df = df[df['Fold'] != 0].reset_index(drop=True)
  else:
    df = pd.read_csv(f'{DATASET_DIR}/{group}/{family}_train.csv')
  df = df.dropna(subset=['Sequence']).reset_index(drop=True)
  features = {
    feat_name: np.array([FEATURE_FUNCS[feat_name](s) for s in df['Sequence']])
    for feat_name in active_features
  }
  return df, features


def run_feature_scorer(X, y, feat_name):
  """Dispatches MCI & Shapley scoring to AA-grouped or direct feature scorer."""
  scorer = compute_aa_scores if feat_name in AA_GROUPED_FEATURES else compute_scores
  return scorer(
    X, y,
    num_permutations=args.permutations,
    alpha=args.alpha,
    random_seed=args.seed,
    backend=args.backend,
    num_workers=args.workers,
    return_argmax=True
  )


def format_argmax(arg_idx, is_aa_feature):
  """Formats argmax index tuple into readable amino acid list or index list string."""
  if is_aa_feature:
    return str([STANDARD_AMINO_ACIDS[i] for i in arg_idx])
  return str(list(arg_idx))


for group, fam1, fam2 in pairs:
  pair_name = f"{fam1}_vs_{fam2}"
  pending_features = [
    f for f in args.features if args.redo or (pair_name, f) not in computed_tasks
  ]
  if not pending_features:
    print(f"\nSkipping {pair_name}: all requested features already computed")
    continue

  mode_tag = f"{args.dataset_mode.upper()}, Split={args.split_type}, PerFold={is_per_fold}"
  print(f"\nProcessing feature importance for {pair_name} [{args.backend.upper()}, {mode_tag}]...")

  if args.splits_dir is not None:
    pair_csv = os.path.join(args.splits_dir, f'{pair_name}_folds.csv')
    if not os.path.exists(pair_csv):
      print(f"  Error: {pair_csv} not found.")
      continue
    combined_df = pd.read_csv(pair_csv).dropna(subset=['Sequence']).reset_index(drop=True)
    feat_all = {
      f: np.array([FEATURE_FUNCS[f](s) for s in combined_df['Sequence']], dtype=np.float32)
      for f in pending_features
    }
    folds_arr = combined_df['Fold'].to_numpy()
    fam_arr = combined_df['Family'].to_numpy()
  elif args.dataset_mode == 'swissprot':
    pair_csv = f'{SWISSPROT_SPLITS_DIR}/{pair_name}_folds.csv'
    if not os.path.exists(pair_csv):
      print(f"  Error: {pair_csv} not found. Run scripts/create_swissprot_splits.py first.")
      continue
    combined_df = pd.read_csv(pair_csv).dropna(subset=['Sequence']).reset_index(drop=True)
    feat_all = {
      f: np.array([FEATURE_FUNCS[f](s) for s in combined_df['Sequence']], dtype=np.float32)
      for f in pending_features
    }
    folds_arr = combined_df['Fold'].to_numpy()
    fam_arr = combined_df['Family'].to_numpy()
  elif args.split_type == 'species':
    pair_csv = f'{DATASET_DIR}/species_splits/{pair_name}_folds.csv'
    if not os.path.exists(pair_csv):
      print(f"  Error: {pair_csv} not found. Run scripts/create_species_splits.py first.")
      continue
    combined_df = pd.read_csv(pair_csv).dropna(subset=['Sequence']).reset_index(drop=True)
    feat_all = {
      f: np.array([FEATURE_FUNCS[f](s) for s in combined_df['Sequence']], dtype=np.float32)
      for f in pending_features
    }
    folds_arr = combined_df['Fold'].to_numpy()
    fam_arr = combined_df['Family'].to_numpy()
  else:
    df1, feat1 = load_cluster_data(group, fam1, pending_features)
    df2, feat2 = load_cluster_data(group, fam2, pending_features)
    combined_df = None

  for feat_name in pending_features:
    print(f"  Computing MCI & SV for {feat_name} ({args.permutations} perms, alpha={args.alpha})...")
    existing_results = [
      r for r in existing_results
      if not (r['Pair'] == pair_name and r['Feature_Group'] == feat_name)
    ]

    if is_per_fold and combined_df is not None:
      sh_folds, mci_folds, argmax_folds = [], [], []
      for k in range(args.n_folds):
        tr_mask1 = (folds_arr != k) & (fam_arr == fam1)
        tr_mask2 = (folds_arr != k) & (fam_arr == fam2)
        X1 = feat_all[feat_name][tr_mask1]
        X2 = feat_all[feat_name][tr_mask2]
        X_k = np.vstack([X1, X2])
        y_k = np.concatenate([np.zeros(len(X1)), np.ones(len(X2))])
        sh_k, mci_k, argmax_k = run_feature_scorer(X_k, y_k, feat_name)
        sh_folds.append(sh_k)
        mci_folds.append(mci_k)
        argmax_folds.append(argmax_k)

      n_dims = len(mci_folds[0])
      for idx in range(n_dims):
        is_aa_feature = (feat_name in ('aac',) + AA_GROUPED_FEATURES and idx < len(STANDARD_AMINO_ACIDS))
        aa_label = STANDARD_AMINO_ACIDS[idx] if is_aa_feature else str(idx)
        mci_vals = [float(mci_folds[k][idx]) for k in range(args.n_folds)]
        sh_vals = [float(sh_folds[k][idx]) for k in range(args.n_folds)]

        rec = {
          'Pair': pair_name,
          'Feature_Group': feat_name,
          'Feature_Idx': idx,
          'Amino_Acid': aa_label,
          'MCI_Score': float(np.mean(mci_vals)),
          'MCI_Score_Std': float(np.std(mci_vals)),
          'Shapley_Score': float(np.mean(sh_vals)),
          'Shapley_Score_Std': float(np.std(sh_vals)),
        }
        for k in range(args.n_folds):
          arg_k = argmax_folds[k][idx]
          rec[f'MCI_Score_Fold{k}'] = mci_vals[k]
          rec[f'Shapley_Score_Fold{k}'] = sh_vals[k]
          rec[f'MCI_Argmax_Fold{k}'] = format_argmax(arg_k, is_aa_feature)
          rec[f'MCI_Argmax_Size_Fold{k}'] = len(arg_k)

        existing_results.append(rec)
    else:
      if combined_df is not None:
        tr_mask1 = (folds_arr != 0) & (fam_arr == fam1)
        tr_mask2 = (folds_arr != 0) & (fam_arr == fam2)
        X1 = feat_all[feat_name][tr_mask1]
        X2 = feat_all[feat_name][tr_mask2]
      else:
        X1 = feat1[feat_name]
        X2 = feat2[feat_name]

      X = np.vstack([X1, X2])
      y = np.concatenate([np.zeros(len(X1)), np.ones(len(X2))])
      shapley_scores, mci_scores, mci_argmax = run_feature_scorer(X, y, feat_name)

      for idx, (mci_s, sh_s, arg_idx) in enumerate(zip(mci_scores, shapley_scores, mci_argmax)):
        is_aa_feature = (feat_name in ('aac',) + AA_GROUPED_FEATURES and idx < len(STANDARD_AMINO_ACIDS))
        aa_label = STANDARD_AMINO_ACIDS[idx] if is_aa_feature else str(idx)
        existing_results.append({
          'Pair': pair_name,
          'Feature_Group': feat_name,
          'Feature_Idx': idx,
          'MCI_Score': mci_s,
          'Shapley_Score': sh_s,
          'Amino_Acid': aa_label,
          'MCI_Argmax': format_argmax(arg_idx, is_aa_feature),
          'MCI_Argmax_Size': len(arg_idx)
        })

    pd.DataFrame(existing_results).to_csv(out_file, index=False)

print(f"\nFeature scoring finished. Results saved in {out_file}")
