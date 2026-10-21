import os
import argparse
import pandas as pd
import numpy as np
import joblib
import warnings
from itertools import combinations
from sklearn.svm import LinearSVC
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.exceptions import ConvergenceWarning
import feature_utils

warnings.filterwarnings("ignore", category=ConvergenceWarning)

parser = argparse.ArgumentParser(description="Train SVM classifiers for paralog pairs with cluster CV")
parser.add_argument('--redo', action='store_true', help='Redo all training even if already computed')
parser.add_argument('--pair', type=str, default=None, help='Specific pair to process (e.g. ldh_a_vs_ldh_b)')
parser.add_argument('--features', nargs='+', default=None, help='Features to train on (e.g. aac 2oaac)')
parser.add_argument('--n-jobs', type=int, default=-1, help='Number of jobs to run in parallel for GridSearchCV')
parser.add_argument('--cv', action='store_true', help='Run 5-fold cluster cross-validation')
args = parser.parse_args()

dataset_dir = 'datasets'
results_dir = 'saved_results'

os.makedirs('saved_classifiers', exist_ok=True)
os.makedirs('saved_results', exist_ok=True)

results_file = f'{results_dir}/results.csv'
existing_results = []
computed_tasks = set()

if os.path.exists(results_file):
  try:
    df_existing = pd.read_csv(results_file)
    existing_results = df_existing.to_dict('records')
    for row in existing_results:
      if args.cv:
        if pd.notna(row.get('Test_Balanced_Accuracy_Std')):
          computed_tasks.add((row['Pair'], row['Feature']))
      else:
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
  'multilabel': feature_utils.get_multilabel_property_composition,
  '2oaac': lambda seq: feature_utils.get_oaac_features(seq, k=2),
  '3oaac': lambda seq: feature_utils.get_oaac_features(seq, k=3)
}

if args.features:
  feature_funcs = {k: v for k, v in feature_funcs.items() if k in args.features}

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

def load_family_data(group, family):
  folds_path = f'{dataset_dir}/{group}/{family}_folds.csv'
  if os.path.exists(folds_path):
    df = pd.read_csv(folds_path)
  else:
    tr = pd.read_csv(f'{dataset_dir}/{group}/{family}_train.csv')
    te = pd.read_csv(f'{dataset_dir}/{group}/{family}_test.csv')
    tr['Fold'] = 1
    te['Fold'] = 0
    df = pd.concat([tr, te], ignore_index=True)
    
  df = df.dropna(subset=['Sequence']).reset_index(drop=True)
  if 'Species' not in df.columns:
    df['Species'] = 'Unknown'
  if 'Fold' not in df.columns:
    df['Fold'] = 0
    
  features = {k: [] for k in feature_funcs.keys()}
  for seq in df['Sequence']:
    for name, func in feature_funcs.items():
      features[name].append(func(seq))
  for name in feature_funcs.keys():
    features[name] = np.array(features[name])
    
  return df, features

for group, fam1, fam2 in pairs:
  pair_name = f'{fam1}_vs_{fam2}'
  pair_dir = f'saved_classifiers/{pair_name}'
  os.makedirs(pair_dir, exist_ok=True)
  
  print(f"\nProcessing models for {pair_name} (CV={args.cv})...")
  df1, feat1 = load_family_data(group, fam1)
  df2, feat2 = load_family_data(group, fam2)
  
  # Identify shared species between the two families
  sp1 = set(df1['Species']) - {'Unknown'}
  sp2 = set(df2['Species']) - {'Unknown'}
  shared_species = sp1.intersection(sp2)
  sp_mask1 = df1['Species'].isin(shared_species).to_numpy()
  sp_mask2 = df2['Species'].isin(shared_species).to_numpy()
  print(f"  Shared species between {fam1} and {fam2}: {len(shared_species)} ({sp_mask1.sum()} vs {sp_mask2.sum()} seqs)")
  
  folds_to_eval = [0, 1, 2, 3, 4] if args.cv else [0]
  
  for feat_name in feature_funcs.keys():
    model_path = f'{pair_dir}/{feat_name}.pkl'
    
    if not args.redo and (pair_name, feat_name) in computed_tasks and os.path.exists(model_path):
      print(f"  Skipping {feat_name} (already trained)")
      continue
      
    print(f"  Training {feat_name}...")
    
    fold_train_bal_acc = []
    fold_test_bal_acc = []
    fold_test_f1 = []
    fold_sp_bal_acc = []
    fold_sp_f1 = []
    best_c_fold0 = None
    best_clf_fold0 = None
    val_acc_fold0 = None
    
    for k in folds_to_eval:
      # If cv, train on folds != k, test on fold k
      # If not cv, train on folds != 0, test on fold 0
      train_idx1 = np.where(df1['Fold'] != k)[0]
      train_idx2 = np.where(df2['Fold'] != k)[0]
      test_idx1 = np.where(df1['Fold'] == k)[0]
      test_idx2 = np.where(df2['Fold'] == k)[0]
      
      if len(test_idx1) == 0 or len(test_idx2) == 0:
        continue
        
      X_train_1 = feat1[feat_name][train_idx1]
      X_train_2 = feat2[feat_name][train_idx2]
      X_train = np.vstack([X_train_1, X_train_2])
      y_train = np.concatenate([np.zeros(len(X_train_1)), np.ones(len(X_train_2))])
      
      X_test_1 = feat1[feat_name][test_idx1]
      X_test_2 = feat2[feat_name][test_idx2]
      X_test = np.vstack([X_test_1, X_test_2])
      y_test = np.concatenate([np.zeros(len(X_test_1)), np.ones(len(X_test_2))])
      
      # Species-matched test mask
      sp_test_idx1 = np.where((df1['Fold'] == k) & sp_mask1)[0]
      sp_test_idx2 = np.where((df2['Fold'] == k) & sp_mask2)[0]
      has_sp_test = (len(sp_test_idx1) > 0 and len(sp_test_idx2) > 0)
      
      sample_sums = np.sum(X_train, axis=1)
      use_intercept = not np.allclose(sample_sums, sample_sums[0], atol=1e-5)
      
      # Memory throttle: 3oaac is 8000 dimensions. High parallelism with loky causes memory spikes.
      if feat_name in ['3oaac', 'conjoint_triad'] or len(X_train) > 5000:
        effective_n_jobs = min(args.n_jobs if args.n_jobs > 0 else 4, 4)
      else:
        effective_n_jobs = min(args.n_jobs if args.n_jobs > 0 else 8, 8)
      
      clf = make_pipeline(
        LinearSVC(loss='hinge', class_weight='balanced', max_iter=50000, random_state=42, fit_intercept=use_intercept)
      )
      
      # 2-Stage Grid Search for C
      coarse_grid = {'linearsvc__C': np.logspace(-3, 3, 7)}
      grid_coarse = GridSearchCV(clf, coarse_grid, cv=5, scoring='balanced_accuracy', n_jobs=effective_n_jobs)
      grid_coarse.fit(X_train, y_train)
      best_coarse_C = grid_coarse.best_params_['linearsvc__C']
      
      fine_grid = {'linearsvc__C': np.logspace(np.log10(best_coarse_C) - 1, np.log10(best_coarse_C) + 1, 11)}
      grid_fine = GridSearchCV(clf, fine_grid, cv=5, scoring='balanced_accuracy', n_jobs=effective_n_jobs)
      grid_fine.fit(X_train, y_train)
      
      best_clf = grid_fine.best_estimator_
      best_C = grid_fine.best_params_['linearsvc__C']
      val_acc = grid_fine.best_score_
      
      y_train_pred = best_clf.predict(X_train)
      y_test_pred = best_clf.predict(X_test)
      
      tr_bal = balanced_accuracy_score(y_train, y_train_pred)
      te_bal = balanced_accuracy_score(y_test, y_test_pred)
      te_f1 = f1_score(y_test, y_test_pred, average='macro')
      
      fold_train_bal_acc.append(tr_bal)
      fold_test_bal_acc.append(te_bal)
      fold_test_f1.append(te_f1)
      
      if has_sp_test:
        X_sp_test_1 = feat1[feat_name][sp_test_idx1]
        X_sp_test_2 = feat2[feat_name][sp_test_idx2]
        X_sp_test = np.vstack([X_sp_test_1, X_sp_test_2])
        y_sp_test = np.concatenate([np.zeros(len(X_sp_test_1)), np.ones(len(X_sp_test_2))])
        y_sp_pred = best_clf.predict(X_sp_test)
        sp_bal = balanced_accuracy_score(y_sp_test, y_sp_pred)
        sp_f1 = f1_score(y_sp_test, y_sp_pred, average='macro')
        fold_sp_bal_acc.append(sp_bal)
        fold_sp_f1.append(sp_f1)
        
      if k == 0:
        best_c_fold0 = best_C
        best_clf_fold0 = best_clf
        val_acc_fold0 = val_acc
        
    # Save Fold 0 model
    if best_clf_fold0 is not None:
      joblib.dump(best_clf_fold0, model_path)
      
    mean_tr_bal = np.mean(fold_train_bal_acc)
    mean_te_bal = np.mean(fold_test_bal_acc)
    std_te_bal = np.std(fold_test_bal_acc) if len(fold_test_bal_acc) > 1 else 0.0
    mean_te_f1 = np.mean(fold_test_f1)
    std_te_f1 = np.std(fold_test_f1) if len(fold_test_f1) > 1 else 0.0
    
    mean_sp_bal = np.mean(fold_sp_bal_acc) if len(fold_sp_bal_acc) > 0 else np.nan
    std_sp_bal = np.std(fold_sp_bal_acc) if len(fold_sp_bal_acc) > 1 else 0.0
    mean_sp_f1 = np.mean(fold_sp_f1) if len(fold_sp_f1) > 0 else np.nan
    std_sp_f1 = np.std(fold_sp_f1) if len(fold_sp_f1) > 1 else 0.0
    
    print(f"    Test AM: {mean_te_bal:.4f} ± {std_te_bal:.4f} | Species-Matched AM: {mean_sp_bal:.4f} ± {std_sp_bal:.4f}")
    
    # Update results
    existing_results = [r for r in existing_results if not (r['Pair'] == pair_name and r['Feature'] == feat_name)]
    
    existing_results.append({
      'Pair': pair_name,
      'Feature': feat_name,
      'Best_C': best_c_fold0,
      'Train_Balanced_Accuracy': mean_tr_bal,
      'Val_Balanced_Accuracy': val_acc_fold0,
      'Test_Balanced_Accuracy': mean_te_bal,
      'Test_Balanced_Accuracy_Std': std_te_bal,
      'Test_Macro_F1': mean_te_f1,
      'Test_Macro_F1_Std': std_te_f1,
      'Species_Matched_Test_Balanced_Accuracy': mean_sp_bal,
      'Species_Matched_Test_Balanced_Accuracy_Std': std_sp_bal,
      'Species_Matched_Test_Macro_F1': mean_sp_f1,
      'Species_Matched_Test_Macro_F1_Std': std_sp_f1
    })
    
    res_df = pd.DataFrame(existing_results)
    res_df.to_csv(results_file, index=False)

print(f"\nFinished training and evaluation. Results saved in {results_file}")
