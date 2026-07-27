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

parser = argparse.ArgumentParser(description="Train SVM classifiers using Top-K AA MCI/SV for 2-OAAC")
parser.add_argument('--k', type=int, default=10, help='Number of top amino acids to use')
parser.add_argument('--metric', type=str, choices=['mci', 'sv'], default='mci', help='Which metric to rank AAs by')
parser.add_argument('--redo', action='store_true', help='Redo all training even if already computed')
parser.add_argument('--split_mode', type=str, default='cutoff', choices=['cutoff', 'organism'], help='Mode for data splitting')
  args = parser.parse_args()

  dataset_dir = 'datasets' if args.split_mode == 'cutoff' else f'datasets_{args.split_mode}'
  results_dir = 'saved_results' if args.split_mode == 'cutoff' else f'saved_results_{args.split_mode}'


os.makedirs('saved_classifiers_topk', exist_ok=True)
os.makedirs('saved_results', exist_ok=True)

results_file = f'{results_dir}/topk_{args.metric}_results.csv'
scores_file = f'{results_dir}/aa_feature_importance_scores.csv'

if not os.path.exists(scores_file):
  print(f"Error: {scores_file} not found.")
  exit(1)

scores_df = pd.read_csv(scores_file)
scores_df = scores_df[scores_df['Feature_Group'] == '2oaac']

existing_results = []
computed_tasks = set()
if os.path.exists(results_file) and not args.redo:
  try:
    df_ex = pd.read_csv(results_file)
    existing_results = df_ex.to_dict('records')
    for row in existing_results:
      computed_tasks.add((row['Pair'], row['Feature'], row['K']))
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
  'actin': ['actin_alpha', 'actin_beta'],
  'calmodulin_like': ['calmodulin', 'troponin_c'],
  'g_alpha': ['g_alpha_s', 'g_alpha_i'],
  'cdk': ['cdk1', 'cdk2'],
  'shsp': ['alpha_crystallin', 'shsp_other']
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

pair_map = {p[0]: (p[1], p[2], p[3]) for p in all_possible_pairs}

def load_and_extract(group, family, db):
  path = f'{dataset_dir}/{group}/{family}_{db}.csv'
  if not os.path.exists(path):
    return None
  df = pd.read_csv(path)
  df = df.dropna(subset=['Sequence'])
  
  features = []
  for seq in df['Sequence']:
    features.append(feature_utils.get_oaac_features(seq, k=2))
      
  return np.array(features)

for pair_name in scores_df['Pair'].unique():
  if (pair_name, '2oaac', args.k) in computed_tasks and not args.redo:
    print(f"Skipping {pair_name} for 2oaac top-{args.k} (already computed)")
    continue
    
  if pair_name not in pair_map:
    print(f"Unknown pair {pair_name}, skipping.")
    continue
    
  fam1, fam2, group_name = pair_map[pair_name]
  pair_feat_scores = scores_df[scores_df['Pair'] == pair_name]
  
  k_actual = min(args.k, len(pair_feat_scores))
  sort_col = 'MCI_Score' if args.metric == 'mci' else 'Shapley_Score'
  top_aa_idx = pair_feat_scores.nlargest(k_actual, sort_col)['AA_Idx'].values
  
  # Construct 2-OAAC feature indices corresponding to these top AAs
  topk_features_idx = []
  for i in top_aa_idx:
    for j in top_aa_idx:
      topk_features_idx.append(i * 20 + j)
      
  X_train_1 = load_and_extract(group_name, fam1, 'train')
  X_train_2 = load_and_extract(group_name, fam2, 'train')
  X_test_1 = load_and_extract(group_name, fam1, 'test')
  X_test_2 = load_and_extract(group_name, fam2, 'test')
  
  if X_train_1 is None or X_train_2 is None or X_test_1 is None or X_test_2 is None:
    print(f"Missing data for {pair_name}, skipping.")
    continue
    
  if len(X_test_1) < 15 or len(X_test_2) < 15:
    print(f"Skipping {pair_name} due to <15 test samples")
    continue
    
  X_train_1 = X_train_1[:, topk_features_idx]
  X_train_2 = X_train_2[:, topk_features_idx]
  X_test_1 = X_test_1[:, topk_features_idx]
  X_test_2 = X_test_2[:, topk_features_idx]
  
  X_train = np.vstack([X_train_1, X_train_2])
  y_train = np.concatenate([np.zeros(len(X_train_1)), np.ones(len(X_train_2))])
  
  X_test = np.vstack([X_test_1, X_test_2])
  y_test = np.concatenate([np.zeros(len(X_test_1)), np.ones(len(X_test_2))])
  
  print(f"Training top-{k_actual} AAs {args.metric.upper()} 2oaac for {pair_name}...")
  
  clf = make_pipeline(
    StandardScaler(),
    LinearSVC(loss='hinge', class_weight='balanced', max_iter=50000, random_state=42, fit_intercept=True)
  )
  
  coarse_grid = {'linearsvc__C': np.logspace(-3, 3, 7)}
  grid_coarse = GridSearchCV(clf, coarse_grid, cv=5, scoring='balanced_accuracy', n_jobs=-1)
  grid_coarse.fit(X_train, y_train)
  best_coarse_C = grid_coarse.best_params_['linearsvc__C']
  
  fine_grid = {'linearsvc__C': np.logspace(np.log10(best_coarse_C) - 1, np.log10(best_coarse_C) + 1, 11)}
  grid_fine = GridSearchCV(clf, fine_grid, cv=5, scoring='balanced_accuracy', n_jobs=-1)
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
  
  pair_dir = f'saved_classifiers_topk/{pair_name}'
  os.makedirs(pair_dir, exist_ok=True)
  model_path = f'{pair_dir}/2oaac_{args.metric}_top{k_actual}.pkl'
  joblib.dump(best_clf, model_path)
  
  existing_results = [r for r in existing_results if not (r['Pair'] == pair_name and r['Feature'] == '2oaac' and r['K'] == args.k)]
  
  existing_results.append({
    'Pair': pair_name,
    'Feature': '2oaac',
    'K': args.k,
    'Best_C': best_C,
    'Train_Accuracy': train_acc,
    'Val_Balanced_Accuracy': val_acc,
    'Test_Accuracy': test_acc,
    'Test_Macro_F1': test_f1,
    'Test_Balanced_Accuracy': test_bal_acc
  })
  
  res_df = pd.DataFrame(existing_results)
  res_df.to_csv(results_file, index=False)

print(f"\nFinished top-k training! Results saved in {results_file}")
