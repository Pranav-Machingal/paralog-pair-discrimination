import pandas as pd
import numpy as np
import joblib
import os
import gc
from sklearn.metrics import balanced_accuracy_score
import feature_utils

dataset_dir = 'datasets'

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

from itertools import combinations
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
  if not os.path.exists(path): return None
  df = pd.read_csv(path).dropna(subset=['Sequence'])
  features = {k: [] for k in feature_funcs.keys()}
  for seq in df['Sequence']:
    for name, func in feature_funcs.items():
      features[name].append(func(seq))
  for name in feature_funcs.keys():
    features[name] = np.array(features[name])
  return features

dfs_to_process = []
if os.path.exists('saved_results/results.csv'):
    df = pd.read_csv('saved_results/results.csv')
    if 'Train_Balanced_Accuracy' not in df.columns:
        df['Train_Balanced_Accuracy'] = np.nan
    dfs_to_process.append(('saved_results/results.csv', df, 'regular'))

if os.path.exists('saved_results/feature_importance_scores.csv'):
    scores_df = pd.read_csv('saved_results/feature_importance_scores.csv')
else:
    scores_df = None

for metric in ['mci', 'sv']:
    filename = f'saved_results/topk_{metric}_results.csv'
    if os.path.exists(filename):
        df = pd.read_csv(filename)
        if 'Train_Balanced_Accuracy' not in df.columns:
            df['Train_Balanced_Accuracy'] = np.nan
        dfs_to_process.append((filename, df, metric))

for pair in pair_map.keys():
    fam1, fam2, group = pair_map[pair]
    
    needs_processing = False
    for filename, df, typ in dfs_to_process:
        if df[(df['Pair'] == pair) & (df['Train_Balanced_Accuracy'].isna())].shape[0] > 0:
            needs_processing = True
            break
            
    if not needs_processing:
        continue
        
    print(f"Loading data for {pair}...")
    train_feat_1 = load_and_extract(group, fam1, 'train')
    train_feat_2 = load_and_extract(group, fam2, 'train')
    
    if train_feat_1 is None or train_feat_2 is None:
        continue
        
    for filename, df, typ in dfs_to_process:
        rows_to_update = df[(df['Pair'] == pair) & (df['Train_Balanced_Accuracy'].isna())]
        for idx, row in rows_to_update.iterrows():
            feat = row['Feature']
            if feat not in feature_funcs:
                continue
            
            if typ == 'regular':
                model_path = f'saved_classifiers/{pair}/{feat}.pkl'
                if os.path.exists(model_path):
                    model = joblib.load(model_path)
                    X1 = train_feat_1[feat]
                    X2 = train_feat_2[feat]
                    X_train = np.vstack([X1, X2])
                    y_train = np.concatenate([np.zeros(len(X1)), np.ones(len(X2))])
                    preds = model.predict(X_train)
                    df.at[idx, 'Train_Balanced_Accuracy'] = balanced_accuracy_score(y_train, preds)
            else:
                k = row['K']
                metric = typ
                pair_scores = scores_df[(scores_df['Pair'] == pair) & (scores_df['Feature_Group'] == feat)]
                if pair_scores.empty: continue
                score_col = 'MCI_Score' if metric == 'mci' else 'Shapley_Score'
                k_actual = min(k, len(pair_scores))
                top_aa_idx = pair_scores.nlargest(k_actual, score_col)['Feature_Idx'].values
                
                if feat == '2oaac':
                    topk_indices = []
                    for i in top_aa_idx:
                        for j in top_aa_idx:
                            topk_indices.append(int(i) * 20 + int(j))
                else:
                    topk_indices = top_aa_idx
                    
                model_path = f'saved_classifiers_topk/{pair}/{feat}_{metric}_top{k_actual}.pkl'
                if os.path.exists(model_path):
                    model = joblib.load(model_path)
                    X1 = train_feat_1[feat][:, topk_indices]
                    X2 = train_feat_2[feat][:, topk_indices]
                    X_train = np.vstack([X1, X2])
                    y_train = np.concatenate([np.zeros(len(X1)), np.ones(len(X2))])
                    preds = model.predict(X_train)
                    df.at[idx, 'Train_Balanced_Accuracy'] = balanced_accuracy_score(y_train, preds)
                    
    # Save progressively
    for filename, df, typ in dfs_to_process:
        df.to_csv(filename, index=False)
        
    del train_feat_1
    del train_feat_2
    gc.collect()

print("All done patching!")
