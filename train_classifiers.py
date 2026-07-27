import os
import argparse
import pandas as pd
import numpy as np
import joblib
import warnings
from itertools import combinations
from sklearn.svm import LinearSVC
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score
from sklearn.exceptions import ConvergenceWarning
import feature_utils

warnings.filterwarnings("ignore", category=ConvergenceWarning)

parser = argparse.ArgumentParser(description="Train SVM classifiers for paralog pairs")
parser.add_argument('--redo', action='store_true', help='Redo all training even if already computed')
parser.add_argument('--split_mode', type=str, default='cutoff', choices=['cutoff', 'organism'], help='Mode for data splitting')
  args = parser.parse_args()

  dataset_dir = 'datasets' if args.split_mode == 'cutoff' else f'datasets_{args.split_mode}'
  results_dir = 'saved_results' if args.split_mode == 'cutoff' else f'saved_results_{args.split_mode}'


# Create output dirs
os.makedirs('saved_classifiers', exist_ok=True)
os.makedirs('saved_results', exist_ok=True)

results_file = f'{results_dir}/results.csv'
existing_results = []
computed_tasks = set()

if os.path.exists(results_file) and not args.redo:
  try:
    df_existing = pd.read_csv(results_file)
    existing_results = df_existing.to_dict('records')
    for row in existing_results:
      computed_tasks.add((row['Pair'], row['Feature']))
  except pd.errors.EmptyDataError:
    pass

feature_funcs = {
  'aac': feature_utils.get_aac_features,
  '4group': feature_utils.get_4group_composition,
  '6group': feature_utils.get_6group_composition,
  'dayhoff': feature_utils.get_dayhoff_composition,
  'conjoint_triad': feature_utils.get_conjoint_triad_composition,
  'taylor': feature_utils.get_taylor_composition,
  'multilabel': feature_utils.get_multilabel_property_composition
}

groups = {
  'lysozyme_like': ['lysozyme_c', 'alpha_lactalbumin'],
  'protease': ['trypsin', 'chymotrypsin'],
  'tubulin': ['tubulin_alpha', 'tubulin_beta'],
  'interleukin_1': ['interleukin_1_alpha', 'interleukin_1_beta'],
  'histone': ['histone_h2a', 'histone_h2b'],
  'cytochrome_p450': ['cytochrome_p450_cyp3', 'cytochrome_p450_cyp51'],
  'globins': ['myoglobin', 'hemoglobin_alpha', 'hemoglobin_beta'],
  'dehydrogenase': ['lactate_dehydrogenase', 'malate_dehydrogenase'],
  'actin': ['actin_alpha', 'actin_beta'],
  'calmodulin_like': ['calmodulin', 'troponin_c'],
  'g_alpha': ['g_alpha_s', 'g_alpha_i'],
  'cdk': ['cdk1', 'cdk2'],
  'shsp': ['alpha_crystallin', 'shsp_other']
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

def load_and_extract(group, family, db):
  path = f'{dataset_dir}/{group}/{family}_{db}.csv'
  if not os.path.exists(path):
    print(f"Warning: {path} not found.")
    return None
  df = pd.read_csv(path)
  df = df.dropna(subset=['Sequence'])
  
  features = {k: [] for k in feature_funcs.keys()}
  for seq in df['Sequence']:
    for name, func in feature_funcs.items():
      features[name].append(func(seq))
      
  for name in feature_funcs.keys():
    features[name] = np.array(features[name])
    
  return features

print("Pre-computing features for all families...")
family_data = {}
for group, fam1, fam2 in pairs:
  for fam in [fam1, fam2]:
    if fam not in family_data:
      print(f"  Extracting features for {fam}...")
      train_feat = load_and_extract(group, fam, 'train')
      test_feat = load_and_extract(group, fam, 'test')
      if train_feat is not None and test_feat is not None:
        family_data[fam] = {'train': train_feat, 'test': test_feat}

for group, fam1, fam2 in pairs:
  if fam1 not in family_data or fam2 not in family_data:
    print(f"Skipping {fam1} vs {fam2} due to missing data")
    continue
    
  feat_key = list(feature_funcs.keys())[0]
  if len(family_data[fam1]['test'][feat_key]) < 15 or len(family_data[fam2]['test'][feat_key]) < 15:
    print(f"Skipping {fam1} vs {fam2} due to insufficient test samples (< 15)")
    continue
    
  pair_name = f'{fam1}_vs_{fam2}'
  pair_dir = f'saved_classifiers/{pair_name}'
  os.makedirs(pair_dir, exist_ok=True)
  
  print(f"Processing models for {pair_name}...")
  
  for feat_name in feature_funcs.keys():
    model_path = f'{pair_dir}/{feat_name}.pkl'
    
    if not args.redo and (pair_name, feat_name) in computed_tasks and os.path.exists(model_path):
      print(f"  Skipping {feat_name} (already trained)")
      continue
      
    print(f"  Training {feat_name}...")
    
    X_train_1 = family_data[fam1]['train'][feat_name]
    X_train_2 = family_data[fam2]['train'][feat_name]
    y_train_1 = np.zeros(len(X_train_1))
    y_train_2 = np.ones(len(X_train_2))
    
    X_train = np.vstack([X_train_1, X_train_2])
    y_train = np.concatenate([y_train_1, y_train_2])
    
    X_test_1 = family_data[fam1]['test'][feat_name]
    X_test_2 = family_data[fam2]['test'][feat_name]
    y_test_1 = np.zeros(len(X_test_1))
    y_test_2 = np.ones(len(X_test_2))
    
    X_test = np.vstack([X_test_1, X_test_2])
    y_test = np.concatenate([y_test_1, y_test_2])
    
    # 2-Stage Coarse-to-Fine Grid Search for C
    clf = make_pipeline(
        StandardScaler(),
        LinearSVC(loss='hinge', class_weight='balanced', max_iter=50000, random_state=42, fit_intercept=True)
    )
    
    # Stage 1: Coarse search
    coarse_grid = {'linearsvc__C': np.logspace(-3, 3, 7)}
    grid_coarse = GridSearchCV(clf, coarse_grid, cv=5, scoring='balanced_accuracy')
    grid_coarse.fit(X_train, y_train)
    best_coarse_C = grid_coarse.best_params_['linearsvc__C']
    
    # Stage 2: Fine search
    fine_grid = {'linearsvc__C': np.logspace(np.log10(best_coarse_C) - 1, np.log10(best_coarse_C) + 1, 11)}
    grid_fine = GridSearchCV(clf, fine_grid, cv=5, scoring='balanced_accuracy')
    grid_fine.fit(X_train, y_train)
    
    best_clf = grid_fine.best_estimator_
    best_C = grid_fine.best_params_['linearsvc__C']
    val_acc = grid_fine.best_score_
    
    y_train_pred = best_clf.predict(X_train)
    y_test_pred = best_clf.predict(X_test)
    
    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    test_f1 = f1_score(y_test, y_test_pred, average='macro')
    test_bal_acc = balanced_accuracy_score(y_test, y_test_pred)
    
    # Save model
    joblib.dump(best_clf, model_path)
    
    # Update results
    existing_results = [r for r in existing_results if not (r['Pair'] == pair_name and r['Feature'] == feat_name)]
    
    existing_results.append({
      'Pair': pair_name,
      'Feature': feat_name,
      'Best_C': best_C,
      'Train_Accuracy': train_acc,
      'Val_Balanced_Accuracy': val_acc,
      'Test_Accuracy': test_acc,
      'Test_Macro_F1': test_f1,
      'Test_Balanced_Accuracy': test_bal_acc
    })
    
    # Save results incrementally
    res_df = pd.DataFrame(existing_results)
    res_df.to_csv(results_file, index=False)

print(f"Finished training and evaluation. Results saved in {results_file}")
