import os
import argparse
import pandas as pd
import numpy as np
from itertools import combinations
import feature_utils
from feature_scoring_utils import compute_feature_scores, compute_aa_scores
import warnings

# Suppress minor linprog warnings if any
warnings.filterwarnings('ignore')

parser = argparse.ArgumentParser(description="Compute MCI and SV scores for paralog pairs")
parser.add_argument('--features', nargs='+', default=['aac'], help='Features to compute scores for (e.g. aac, 4group)')
parser.add_argument('--redo', action='store_true', help='Recompute even if already in results')
parser.add_argument('--permutations', type=int, default=500, help='Number of permutations for SVEA (default: 500)')
parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
parser.add_argument('--workers', type=int, default=10, help='Number of parallel workers for Gurobi (default: 10)')
parser.add_argument('--pair', type=str, default=None, help='Specific pair to process (e.g. ldh_a_vs_ldh_b)')
args = parser.parse_args()

dataset_dir = 'datasets'
results_dir = 'saved_results'


np.random.seed(args.seed)

os.makedirs('saved_results', exist_ok=True)
out_file = f'{results_dir}/feature_importance_scores.csv'

existing_results = []
computed_tasks = set()
if os.path.exists(out_file):
  try:
    df_ex = pd.read_csv(out_file)
    existing_results = df_ex.to_dict('records')
    for r in existing_results:
      computed_tasks.add((r['Pair'], r['Feature_Group']))
  except pd.errors.EmptyDataError:
    pass

feature_funcs = {
  'aac': feature_utils.get_aac_features,
  '4group': feature_utils.get_4group_composition,
  '6group': feature_utils.get_6group_composition,
  'dayhoff': feature_utils.get_dayhoff_composition,
  'conjoint_triad': feature_utils.get_conjoint_triad_composition,
  'taylor': feature_utils.get_taylor_composition,
  'multilabel': feature_utils.get_multilabel_property_composition,
  '2oaac': lambda seq: feature_utils.get_oaac_features(seq, k=2)
}

# Validate selected features
for f in args.features:
  if f not in feature_funcs:
    print(f"Error: Feature '{f}' not recognized. Available: {list(feature_funcs.keys())}")
    exit(1)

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

if args.pair:
  pairs = [p for p in pairs if f"{p[1]}_vs_{p[2]}" == args.pair]

def load_and_extract(group, family, db):
  path = f'{dataset_dir}/{group}/{family}_{db}.csv'
  if not os.path.exists(path):
    return None
  df = pd.read_csv(path)
  df = df.dropna(subset=['Sequence'])
  
  features = {k: [] for k in args.features}
  for seq in df['Sequence']:
    for name in args.features:
      features[name].append(feature_funcs[name](seq))
      
  for name in args.features:
    features[name] = np.array(features[name])
    
  return features

print("Pre-computing features for all families...")
family_data = {}
for group, fam1, fam2 in pairs:
  for fam in [fam1, fam2]:
    if fam not in family_data:
      train_feat = load_and_extract(group, fam, 'train')
      test_feat = load_and_extract(group, fam, 'test')
      if train_feat is not None and test_feat is not None:
        family_data[fam] = {'train': train_feat, 'test': test_feat}

for group, fam1, fam2 in pairs:
  if fam1 not in family_data or fam2 not in family_data:
    continue
    
  # Check test sample size >= 5
  feat_key = args.features[0]
  if len(family_data[fam1]['test'][feat_key]) < 5 or len(family_data[fam2]['test'][feat_key]) < 5:
    print(f"Skipping {fam1}_vs_{fam2} (less than 5 test samples)")
    continue
    
  pair_name = f'{fam1}_vs_{fam2}'
  print(f"Processing scores for {pair_name}...")
  
  for feat_name in args.features:
    if not args.redo and (pair_name, feat_name) in computed_tasks:
      print(f"  Skipping {feat_name} (already computed)")
      continue
      
    print(f"  Computing SV/MCI for {feat_name}...")
    X_train_1 = family_data[fam1]['train'][feat_name]
    X_train_2 = family_data[fam2]['train'][feat_name]
    
    if len(X_train_1) == 0 or len(X_train_2) == 0:
      print(f"  Warning: Insufficient training data for {pair_name}, skipping.")
      continue
      
    X_train = np.vstack([X_train_1, X_train_2])
    y_train = np.concatenate([np.zeros(len(X_train_1)), np.ones(len(X_train_2))])
    
    # Compute scores! 
    if feat_name == '2oaac':
      shapley_scores, mci_scores = compute_aa_scores(
        X_train, y_train, 
        num_permutations=args.permutations, 
        random_seed=args.seed,
        num_workers=args.workers
      )
    else:
      shapley_scores, mci_scores = compute_feature_scores(
        X_train, y_train, 
        num_permutations=args.permutations, 
        random_seed=args.seed,
        num_workers=args.workers
      )
    
    # Update results
    existing_results = [r for r in existing_results if not (r['Pair'] == pair_name and r['Feature_Group'] == feat_name)]
    
    for i in range(len(shapley_scores)):
      # Resolve Feature_Name for amino-acid wise features
      feature_name = None
      if feat_name == 'aac' or feat_name == '2oaac':
        feature_name = feature_utils.STANDARD_AMINO_ACIDS[i]
        
      existing_results.append({
        'Pair': pair_name,
        'Feature_Group': feat_name,
        'Feature_Idx': i,
        'Feature_Name': feature_name,
        'Shapley_Score': shapley_scores[i],
        'MCI_Score': mci_scores[i]
      })
      
    # Save incrementally to prevent data loss on interruption
    res_df = pd.DataFrame(existing_results)
    res_df.to_csv(out_file, index=False)
    
print(f"\nAll computations complete. Results saved to {out_file}")
