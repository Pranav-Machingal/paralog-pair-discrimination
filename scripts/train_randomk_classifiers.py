import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import argparse
import pandas as pd
import numpy as np
import joblib
import warnings
from itertools import combinations
from sklearn.svm import LinearSVC
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score
from sklearn.exceptions import ConvergenceWarning
from src.features import FEATURE_FUNCS as feature_funcs
from src.config import DATASET_DIR as dataset_dir, RESULTS_DIR as results_dir
os.makedirs(results_dir, exist_ok=True)

parser = argparse.ArgumentParser(description="Train baseline random-k classifiers for ablation")
parser.add_argument('--features', nargs='+', default=['aac'], help='Features to train on')
parser.add_argument('--split-type', type=str, choices=['species', 'cluster'], default='species', help='Split strategy: species (default Protocol A) or cluster (legacy MMseqs2 80%%)')
parser.add_argument('--k', type=int, default=10, help='Number of random features/AAs to select')
parser.add_argument('--samples', type=int, default=100, help='Number of random subsets to sample')
parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
parser.add_argument('--pair', type=str, default=None, help='Specific pair to process')
parser.add_argument('--redo', action='store_true', help='Redo training even if already computed')
args = parser.parse_args()

np.random.seed(args.seed)

results_file = f'{results_dir}/randomk_results.csv' if args.split_type == 'species' else f'{results_dir}/randomk_results_cluster_legacy.csv'

existing_results = []
computed_tasks = set()
if os.path.exists(results_file):
  try:
    df_ex = pd.read_csv(results_file)
    existing_results = df_ex.to_dict('records')
    for row in existing_results:
      computed_tasks.add((row['Pair'], row['Feature'], row['K'], row['Samples']))
  except pd.errors.EmptyDataError:
    pass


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
  'nsat': ['c3_nsat', 'c4_nsat'],
  'sdr': ['gale', 'rmlb']
}

gpcr_super = ['gpcr_rhodopsin_like', 'gpcr_glutamate_like', 'gpcr_secretin_like']
gpcr_sub = ['gpcr_lipid', 'gpcr_peptide', 'gpcr_aminergic']

all_possible_pairs = []
for group_name, families in groups.items():
  for pair in combinations(families, 2):
    all_possible_pairs.append((f"{pair[0]}_vs_{pair[1]}", pair[0], pair[1], group_name))
for pair in combinations(gpcr_super, 2):
  all_possible_pairs.append((f"{pair[0]}_vs_{pair[1]}", pair[0], pair[1], 'gpcrs'))
for pair in combinations(gpcr_sub, 2):
  all_possible_pairs.append((f"{pair[0]}_vs_{pair[1]}", pair[0], pair[1], 'gpcrs'))

if args.pair:
  all_possible_pairs = [p for p in all_possible_pairs if p[0] == args.pair]

pair_map = {p[0]: (p[1], p[2], p[3]) for p in all_possible_pairs}

def load_and_extract(group, family, db, feat_name):
  path = f'{dataset_dir}/{group}/{family}_{db}.csv'
  if not os.path.exists(path):
    return None
  df = pd.read_csv(path)
  df = df.dropna(subset=['Sequence'])
  
  features = []
  func = feature_funcs[feat_name]
  for seq in df['Sequence']:
    features.append(func(seq))
      
  return np.array(features)

for feat_name in args.features:
  if feat_name not in feature_funcs:
    print(f"Warning: Feature '{feat_name}' not recognized, skipping.")
    continue
    
  for pair_name in pair_map.keys():
    if (pair_name, feat_name, args.k, args.samples) in computed_tasks and not args.redo:
      print(f"Skipping {pair_name} for {feat_name} random-{args.k} (already computed)")
      continue
      
    fam1, fam2, group_name = pair_map[pair_name]
    
    if args.split_type == 'species':
      pair_csv = f'{dataset_dir}/species_splits/{pair_name}_folds.csv'
      if not os.path.exists(pair_csv):
        print(f"Missing species split for {pair_name}, skipping.")
        continue
      combined_df = pd.read_csv(pair_csv)
      df1 = combined_df[combined_df['Family'] == fam1].reset_index(drop=True)
      df2 = combined_df[combined_df['Family'] == fam2].reset_index(drop=True)
      func = feature_funcs[feat_name]
      feat1 = np.array([func(s) for s in df1['Sequence']])
      feat2 = np.array([func(s) for s in df2['Sequence']])
      
      X_train_1 = feat1[df1['Fold'] != 0]
      X_train_2 = feat2[df2['Fold'] != 0]
      X_test_1 = feat1[df1['Fold'] == 0]
      X_test_2 = feat2[df2['Fold'] == 0]
    else:
      X_train_1 = load_and_extract(group_name, fam1, 'train', feat_name)
      X_train_2 = load_and_extract(group_name, fam2, 'train', feat_name)
      X_test_1 = load_and_extract(group_name, fam1, 'test', feat_name)
      X_test_2 = load_and_extract(group_name, fam2, 'test', feat_name)
    
    if X_train_1 is None or X_train_2 is None or X_test_1 is None or X_test_2 is None:
      print(f"Missing data for {pair_name}, skipping.")
      continue
      
    if len(X_test_1) < 5 or len(X_test_2) < 5:
      print(f"Skipping {pair_name} due to <5 test samples")
      continue

    print(f"Training random-{args.k} {feat_name} for {pair_name} ({args.samples} samples)...")
    
    test_bal_acc_list = []
    
    for sample_idx in range(args.samples):
      # Determine total number of "amino acids" or base features to sample from
      total_features = X_train_1.shape[1]
      total_aa = 20 if feat_name in ('2oaac', 'dpc') else total_features
        
      k_actual = min(args.k, total_aa)
      
      # Randomly select k amino acids without replacement
      random_aa_idx = np.random.choice(total_aa, k_actual, replace=False)
      
      if feat_name in ('2oaac', 'dpc'):
        topk_idx = [int(i) * 20 + int(j) for i in random_aa_idx for j in random_aa_idx]
      else:
        topk_idx = random_aa_idx
        
      X_train_1_sub = X_train_1[:, topk_idx]
      X_train_2_sub = X_train_2[:, topk_idx]
      X_test_1_sub = X_test_1[:, topk_idx]
      X_test_2_sub = X_test_2[:, topk_idx]
      
      X_train = np.vstack([X_train_1_sub, X_train_2_sub])
      y_train = np.concatenate([np.zeros(len(X_train_1_sub)), np.ones(len(X_train_2_sub))])
      
      X_test = np.vstack([X_test_1_sub, X_test_2_sub])
      y_test = np.concatenate([np.zeros(len(X_test_1_sub)), np.ones(len(X_test_2_sub))])
      
      # Using fit_intercept=True because a subset of features breaks the constant-row-sum constraint
      clf = make_pipeline(
        StandardScaler(),
        LinearSVC(loss='hinge', class_weight='balanced', max_iter=50000, random_state=args.seed, fit_intercept=True)
      )
      
      inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
      coarse_grid = {'linearsvc__C': np.logspace(-3, 3, 7)}
      grid_coarse = GridSearchCV(clf, coarse_grid, cv=inner_cv, scoring='balanced_accuracy', n_jobs=-1)
      grid_coarse.fit(X_train, y_train)
      best_coarse_C = grid_coarse.best_params_['linearsvc__C']
      
      fine_grid = {'linearsvc__C': np.logspace(np.log10(best_coarse_C) - 1, np.log10(best_coarse_C) + 1, 11)}
      grid_fine = GridSearchCV(clf, fine_grid, cv=inner_cv, scoring='balanced_accuracy', n_jobs=-1)
      grid_fine.fit(X_train, y_train)
      
      best_clf = grid_fine.best_estimator_
      y_test_pred = best_clf.predict(X_test)
      
      test_bal_acc = balanced_accuracy_score(y_test, y_test_pred)
      test_bal_acc_list.append(test_bal_acc)
      
    mean_score = np.mean(test_bal_acc_list)
    std_score = np.std(test_bal_acc_list)
    
    # Remove older entry if it exists to overwrite
    existing_results = [r for r in existing_results if not (r['Pair'] == pair_name and r['Feature'] == feat_name and r['K'] == args.k and r['Samples'] == args.samples)]
    
    existing_results.append({
      'Pair': pair_name,
      'Feature': feat_name,
      'K': args.k,
      'Samples': args.samples,
      'Mean_Test_Balanced_Accuracy': mean_score,
      'Std_Test_Balanced_Accuracy': std_score
    })
    
    res_df = pd.DataFrame(existing_results)
    res_df.to_csv(results_file, index=False)

print(f"\nFinished random-k training! Results saved in {results_file}")
