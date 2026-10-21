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

parser = argparse.ArgumentParser(description="Train SVM classifiers using Top-K MCI/SV features")
parser.add_argument('--features', nargs='+', default=['aac'], help='Features to train on (e.g. aac)')
parser.add_argument('--k', type=int, default=10, help='Number of top features to use')
parser.add_argument('--metric', type=str, choices=['mci', 'sv'], default='mci', help='Which metric to rank features by')
parser.add_argument('--redo', action='store_true', help='Redo all training even if already computed')
parser.add_argument('--pair', type=str, default=None, help='Specific pair to process (e.g. ldh_a_vs_ldh_b)')
args = parser.parse_args()

dataset_dir = 'datasets'
results_dir = 'saved_results'


os.makedirs('saved_classifiers_topk', exist_ok=True)
os.makedirs('saved_results', exist_ok=True)

results_file = f'{results_dir}/topk_{args.metric}_results.csv'
scores_file = f'{results_dir}/feature_importance_scores.csv'

if not os.path.exists(scores_file):
  print(f"Error: {scores_file} not found. Please run compute_mci_sv.py first.")
  exit(1)

scores_df = pd.read_csv(scores_file)

existing_results = []
computed_tasks = set()
if os.path.exists(results_file):
  try:
    df_ex = pd.read_csv(results_file)
    existing_results = df_ex.to_dict('records')
    for row in existing_results:
      computed_tasks.add((row['Pair'], row['Feature'], row['K']))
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
    
  feat_scores = scores_df[scores_df['Feature_Group'] == feat_name]
  if feat_scores.empty:
    print(f"No MCI scores found for {feat_name}, skipping.")
    continue
    
  for pair_name in feat_scores['Pair'].unique():
    if (pair_name, feat_name, args.k) in computed_tasks and not args.redo:
      print(f"Skipping {pair_name} for {feat_name} top-{args.k} (already computed)")
      continue
      
    if pair_name not in pair_map:
      print(f"Unknown pair {pair_name}, skipping.")
      continue
      
    fam1, fam2, group_name = pair_map[pair_name]
    
    pair_feat_scores = feat_scores[feat_scores['Pair'] == pair_name]
    
    # If the feature has fewer dimensions than k, use all available
    k_actual = min(args.k, len(pair_feat_scores))
    sort_col = 'MCI_Score' if args.metric == 'mci' else 'Shapley_Score'
    top_aa_idx = pair_feat_scores.nlargest(k_actual, sort_col)['Feature_Idx'].values
    
    if feat_name == '2oaac':
      topk_idx = []
      for i in top_aa_idx:
        for j in top_aa_idx:
          topk_idx.append(int(i) * 20 + int(j))
    else:
      topk_idx = top_aa_idx
    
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
      
    X_train_1 = X_train_1[:, topk_idx]
    X_train_2 = X_train_2[:, topk_idx]
    X_test_1 = X_test_1[:, topk_idx]
    X_test_2 = X_test_2[:, topk_idx]
    
    X_train = np.vstack([X_train_1, X_train_2])
    y_train = np.concatenate([np.zeros(len(X_train_1)), np.ones(len(X_train_2))])
    
    X_test = np.vstack([X_test_1, X_test_2])
    y_test = np.concatenate([np.zeros(len(X_test_1)), np.ones(len(X_test_2))])
    
    print(f"Training top-{k_actual} {args.metric.upper()} {feat_name} for {pair_name}...")
    
    clf = make_pipeline(
      LinearSVC(loss='hinge', class_weight='balanced', max_iter=50000, random_state=42, fit_intercept=True)
    )
    
    coarse_grid = {'linearsvc__C': np.logspace(-3, 3, 7)}
    grid_coarse = GridSearchCV(clf, coarse_grid, cv=10, scoring='balanced_accuracy', n_jobs=-1)
    grid_coarse.fit(X_train, y_train)
    best_coarse_C = grid_coarse.best_params_['linearsvc__C']
    
    fine_grid = {'linearsvc__C': np.logspace(np.log10(best_coarse_C) - 1, np.log10(best_coarse_C) + 1, 11)}
    grid_fine = GridSearchCV(clf, fine_grid, cv=10, scoring='balanced_accuracy', n_jobs=-1)
    grid_fine.fit(X_train, y_train)
    
    best_clf = grid_fine.best_estimator_
    best_C = grid_fine.best_params_['linearsvc__C']
    val_acc = grid_fine.best_score_
    
    y_train_pred = best_clf.predict(X_train)
    y_test_pred = best_clf.predict(X_test)
    
    train_acc = accuracy_score(y_train, y_train_pred)
    train_bal_acc = balanced_accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    test_f1 = f1_score(y_test, y_test_pred, average='macro')
    test_bal_acc = balanced_accuracy_score(y_test, y_test_pred)
    
    pair_dir = f'saved_classifiers_topk/{pair_name}'
    os.makedirs(pair_dir, exist_ok=True)
    model_path = f'{pair_dir}/{feat_name}_{args.metric}_top{k_actual}.pkl'
    joblib.dump(best_clf, model_path)
    
    existing_results = [r for r in existing_results if not (r['Pair'] == pair_name and r['Feature'] == feat_name and r['K'] == args.k)]
    
    existing_results.append({
      'Pair': pair_name,
      'Feature': feat_name,
      'K': args.k,
      'Best_C': best_C,
      'Train_Accuracy': train_acc,
      'Train_Balanced_Accuracy': train_bal_acc,
      'Val_Balanced_Accuracy': val_acc,
      'Test_Accuracy': test_acc,
      'Test_Macro_F1': test_f1,
      'Test_Balanced_Accuracy': test_bal_acc
    })
    
    res_df = pd.DataFrame(existing_results)
    res_df.to_csv(results_file, index=False)

print(f"\nFinished top-k training! Results saved in {results_file}")
