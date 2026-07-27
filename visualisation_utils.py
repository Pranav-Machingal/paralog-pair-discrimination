import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import math
import matplotlib.lines as mlines
import os
import pickle
from lcss_utils import get_max_within_group

def plot_classification_results(results_df, metric_suffix='Balanced_Accuracy'):
  """
  Creates subplots for each paralog pair to visualize classification results.
  X-axis shows the features, Y-axis shows the specified metric scores.
  Different base colors represent different features.
  Train/Val/Test are shown with different markers (o, s, ^) and increasing color shade.
  
  Parameters:
  results_df (pd.DataFrame): DataFrame containing the classification results.
  metric_suffix (str): The metric to plot. Will look for Train_{metric}, 
                       Val_{metric}, and Test_{metric} columns.
  """
  # Get unique pairs and features
  pairs = results_df['Pair'].unique()
  features = results_df['Feature'].unique()
  
  # Prettier names for the features to improve xtick labels
  feature_names = {
    'aac': 'AAC',
    '4group': '4-Group',
    '6group': '6-Group',
    'dayhoff': 'Dayhoff',
    'conjoint_triad': 'Conjoint Triad',
    'taylor': 'Taylor',
    'multilabel': 'Multi-label',
    '2oaac': '2-OAAC'
  }
  
  # Set up base colors for each feature and generate 3 shades (Train, Val, Test)
  base_colors = sns.color_palette("husl", len(features))
  feature_shades = {}
  for i, feat in enumerate(features):
    # sns.light_palette returns a list of RGB tuples from light to dark
    feature_shades[feat] = sns.light_palette(base_colors[i], n_colors=4)[1:]
    
  # Markers for Train, Val, Test
  split_markers = ['o', 's', '^']
  split_names = ['Train', 'Val', 'Test']
  
  # Determine grid size
  n_pairs = len(pairs)
  if n_pairs == 0:
    print("No data to plot.")
    return None
    
  cols = min(3, n_pairs)
  rows = math.ceil(n_pairs / cols)
  
  fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows), squeeze=False)
  axes = axes.flatten()
  
  for i, pair in enumerate(pairs):
    ax = axes[i]
    pair_df = results_df[results_df['Pair'] == pair]
    
    # Plot data for each feature
    for f_idx, feat in enumerate(features):
      feat_df = pair_df[pair_df['Feature'] == feat]
      if feat_df.empty:
        continue
        
      row = feat_df.iloc[0]
      train_col = f'Train_{metric_suffix}'
      val_col = f'Val_{metric_suffix}'
      test_col = f'Test_{metric_suffix}'
      
      scores = [
        row.get(train_col, row.get('Train_Accuracy', np.nan)), 
        row.get(val_col, row.get('Val_Balanced_Accuracy', np.nan)), 
        row.get(test_col, np.nan)
      ]
      
      c_vals = feature_shades[feat]
      x_center = f_idx
      
      # Slightly offset Train/Val/Test on the x-axis so they don't perfectly overlap
      x_vals = [x_center - 0.15, x_center, x_center + 0.15]
      
      # Draw line connecting train/val/test
      ax.plot(x_vals, scores, color=c_vals[1], linestyle='-', alpha=0.5, zorder=2)
      
      # Plot points
      for x, y, c, m in zip(x_vals, scores, c_vals, split_markers):
        if not pd.isna(y):
          ax.scatter(x, y, color=c, marker=m, s=80, edgecolor='k', linewidth=0.5, zorder=3)
             
    # Improve the title
    title_str = pair.replace('_vs_', ' vs. ').replace('_', ' ').title()
    title_str = title_str.replace(' Vs. ', ' vs. ')
    
    # Factor out common prefix or suffix for cleaner titles
    parts = title_str.split(' vs. ')
    if len(parts) == 2:
      words1 = parts[0].split()
      words2 = parts[1].split()
      
      # Find common prefix
      common_prefix = []
      for w1, w2 in zip(words1, words2):
        if w1 == w2:
          common_prefix.append(w1)
        else:
          break
          
      if common_prefix and len(common_prefix) < len(words1) and len(common_prefix) < len(words2):
        prefix_str = " ".join(common_prefix)
        if not prefix_str.endswith('s') and not prefix_str[-1].isdigit():
          prefix_str += 's'
        rem1 = " ".join(words1[len(common_prefix):])
        rem2 = " ".join(words2[len(common_prefix):])
        title_str = f"{prefix_str}: {rem1} vs. {rem2}"
      else:
        # Find common suffix if no prefix
        common_suffix = []
        for w1, w2 in zip(reversed(words1), reversed(words2)):
          if w1 == w2:
            common_suffix.insert(0, w1)
          else:
            break
        if common_suffix and len(common_suffix) < len(words1) and len(common_suffix) < len(words2):
          suffix_str = " ".join(common_suffix)
          if not suffix_str.endswith('s') and not suffix_str[-1].isdigit():
            suffix_str += 's'
          rem1 = " ".join(words1[:-len(common_suffix)])
          rem2 = " ".join(words2[:-len(common_suffix)])
          title_str = f"{suffix_str}: {rem1} vs. {rem2}"
          
    title_str = title_str.replace('Gpcr', 'GPCR')
    title_str = title_str.replace('Cdk', 'CDK')
    title_str = title_str.replace('Shsp', 'sHSP')
    title_str = title_str.replace('Alpha', r'$\alpha$')
    title_str = title_str.replace('Beta', r'$\beta$')
    title_str = title_str.replace('Gamma', r'$\gamma$')
    
    # Override for Guanine nucleotide-binding proteins for standard biological nomenclature
    if pair == 'g_alpha_s_vs_g_alpha_i':
      title_str = r'G Proteins: G(s) $\alpha$ vs. G(i) $\alpha$'
      
    ax.set_title(title_str, fontsize=14, pad=10, fontweight='bold')
    
    ax.set_ylim(0.2, 1.05)
    ax.set_xlim(-0.5, len(features) - 0.5)
    ax.set_ylabel(f'{metric_suffix.replace("_", " ")}', fontsize=13)
    
    # Improve xtick labels
    ax.set_xticks(range(len(features)))
    ax.set_xticklabels([feature_names.get(f, f) for f in features], rotation=45, ha='center', fontsize=12)
    ax.tick_params(axis='y', labelsize=12)
    ax.grid(True, linestyle='--', alpha=0.6, zorder=1)
    
    # Add legend for Train/Val/Test in the bottom right corner of each subplot
    split_handles = [
      mlines.Line2D([], [], color='gray', marker=split_markers[k], linestyle='None', 
                    markersize=7, label=split_names[k])
      for k in range(3)
    ]
    ax.legend(handles=split_handles, loc='lower right', fontsize=11)
    
  # Hide unused subplots
  for j in range(i + 1, len(axes)):
    fig.delaxes(axes[j])
    
  plt.tight_layout()
  return fig

def plot_max_lcss_test_vs_train(lcss_df):
  """
  Creates a figure with a boxplot overlaid with a stripplot 
  showing the maximum test vs train LCSS scores for each family.
  
  Parameters:
  lcss_df (pd.DataFrame): DataFrame containing 'Pair', 'Family', and 'Max_Train_LCSS'
  """
  def clean_family_name(family):
    title_str = family.replace('_', ' ').title()
    title_str = title_str.replace('Gpcr', 'GPCR')
    title_str = title_str.replace('Cdk', 'CDK')
    title_str = title_str.replace('Shsp', 'sHSP')
    title_str = title_str.replace('Alpha', r'$\alpha$')
    title_str = title_str.replace('Beta', r'$\beta$')
    title_str = title_str.replace('Gamma', r'$\gamma$')
    if family == 'g_alpha_s':
      title_str = r'G(s) $\alpha$'
    elif family == 'g_alpha_i':
      title_str = r'G(i) $\alpha$'
    return title_str
    
  lcss_df = lcss_df.copy()
  
  # A family might appear multiple times if it is part of multiple pairs.
  # We only want to plot its test sequences once, so we filter to keep only
  # the first pair it appears in.
  first_pairs = lcss_df.groupby('Family')['Pair'].first().reset_index()
  lcss_df = pd.merge(lcss_df, first_pairs, on=['Family', 'Pair'])
  
  lcss_df['Clean_Family'] = lcss_df['Family'].apply(clean_family_name)
  
  # Sort alphabetically for a clean vertical axis
  lcss_df = lcss_df.sort_values('Clean_Family')
  
  # Calculate an appropriate figure height based on the number of families
  n_families = lcss_df['Clean_Family'].nunique()
  fig_height = max(8, n_families * 0.35)
  
  plt.figure(figsize=(10, fig_height))
  
  sns.boxplot(
    data=lcss_df, 
    x='Max_Train_LCSS', 
    y='Clean_Family', 
    color='lightgray',
    showfliers=False
  )
  
  sns.stripplot(
    data=lcss_df, 
    x='Max_Train_LCSS', 
    y='Clean_Family', 
    hue='Clean_Family',
    alpha=0.6,
    jitter=True,
    size=4,
    legend=False
  )
  
  plt.xlabel('Max Test vs Train LCSS', fontsize=12)
  plt.ylabel('')
  plt.title('Max Test vs Train LCSS Scores per Family', fontsize=14, pad=15, fontweight='bold')
  
  plt.grid(True, axis='x', linestyle='--', alpha=0.7)
  plt.tight_layout()
  
  return plt.gcf()

def plot_within_class_lcss_distributions(dataset_info_path='datasets/dataset_info.csv',
                                         within_class_path='saved_results/lcss/within_class.pkl',
                                         within_class_pairs_path='saved_results/lcss/within_class_pairs.pkl',
                                         results_path='saved_results/results.csv'):
  """
  Plots a scatter-plot overlaid with boxplot for the within-class LCSS of Train and Test sets for each family.
  """
  if not os.path.exists(within_class_path) or not os.path.exists(within_class_pairs_path):
    print("LCSS data files not found.")
    return None
    
  with open(within_class_path, 'rb') as f:
    within_class_scores = pickle.load(f)
  with open(within_class_pairs_path, 'rb') as f:
    within_class_pairs = pickle.load(f)
    
  if not os.path.exists(dataset_info_path):
    print("dataset_info.csv not found.")
    return None
    
  dataset_info = pd.read_csv(dataset_info_path)
  plot_data = []
  
  trained_families = set()
  if os.path.exists(results_path):
    results_df = pd.read_csv(results_path)
    if 'Pair' in results_df.columns:
      for pair_str in results_df['Pair'].unique():
        if '_vs_' in pair_str:
          f1, f2 = pair_str.split('_vs_')
          trained_families.add(f1)
          trained_families.add(f2)
          
  family_cutoffs = {}
  
  for _, row in dataset_info.iterrows():
    family = row['Family']
    group = row['Group']
    
    if 'Split_LCSS_Cutoff' in row:
      family_cutoffs[family] = row['Split_LCSS_Cutoff']
      
    if trained_families and family not in trained_families:
      continue
    
    if family not in within_class_scores or family not in within_class_pairs:
      continue
      
    scores = within_class_scores[family]
    pairs = within_class_pairs[family]
    
    train_path = f'datasets/{group}/{family}_train.csv'
    test_path = f'datasets/{group}/{family}_test.csv'
    
    if not os.path.exists(train_path) or not os.path.exists(test_path):
      continue
      
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    if 'Entry' not in train_df.columns:
      continue
        
    train_ids = set(train_df['Entry'].tolist())
    test_ids = set(test_df['Entry'].tolist())
        
    L = len(pairs)
    if L == 0:
      continue
      
    N = int((1 + math.sqrt(1 + 8 * L)) / 2)
    all_ids = [pairs[0][0]] + [pairs[i][1] for i in range(N - 1)]
    
    is_train = np.array([uid in train_ids for uid in all_ids], dtype=np.bool_)
    is_test = np.array([uid in test_ids for uid in all_ids], dtype=np.bool_)
    
    train_max = get_max_within_group(scores, N, is_train)
    test_max = get_max_within_group(scores, N, is_test)
    
    for i in range(N):
      if is_train[i] and train_max[i] != -1.0:
        plot_data.append({'Group': group, 'Family': family, 'Split': 'Train', 'Max LCSS': train_max[i]})
      elif is_test[i] and test_max[i] != -1.0:
        plot_data.append({'Group': group, 'Family': family, 'Split': 'Test', 'Max LCSS': test_max[i]})
        
  if not plot_data:
    print("No valid data to plot.")
    return None
    
  df_plot = pd.DataFrame(plot_data)
  
  def clean_family_name(family):
    title_str = family.replace('_', ' ').title()
    title_str = title_str.replace('Gpcr', 'GPCR')
    title_str = title_str.replace('Cdk', 'CDK')
    title_str = title_str.replace('Shsp', 'sHSP')
    title_str = title_str.replace('Alpha', r'$\alpha$')
    title_str = title_str.replace('Beta', r'$\beta$')
    title_str = title_str.replace('Gamma', r'$\gamma$')
    if family == 'g_alpha_s':
      title_str = r'G(s) $\alpha$'
    elif family == 'g_alpha_i':
      title_str = r'G(i) $\alpha$'
      
    if family in family_cutoffs:
      title_str += f' (Cutoff: {family_cutoffs[family]:.2f})'
      
    return title_str

  def clean_group_name(group):
    g = group.replace('_', ' ').title()
    g = g.replace('Gpcrs', 'GPCRs')
    g = g.replace('Cdk', 'CDK')
    g = g.replace('Shsp', 'sHSP')
    g = g.replace('G Alpha', r'G $\alpha$')
    return g

  df_plot['Clean_Group'] = df_plot['Group'].apply(clean_group_name)
  df_plot['Clean_Family'] = df_plot['Family'].apply(clean_family_name)
  df_plot['Display_Name'] = df_plot['Clean_Group'] + ' - ' + df_plot['Clean_Family']
  
  df_plot = df_plot.sort_values(['Clean_Group', 'Clean_Family', 'Split'])
  
  groups = df_plot['Clean_Group'].unique()
  n_groups = len(groups)
  family_counts = [df_plot[df_plot['Clean_Group'] == g]['Clean_Family'].nunique() for g in groups]
  
  fig, axes = plt.subplots(n_groups, 1, figsize=(12, sum(family_counts) * 0.8 + n_groups * 1.5), 
                           gridspec_kw={'height_ratios': family_counts})
  if n_groups == 1:
    axes = [axes]
      
  for i, group_name in enumerate(groups):
    ax = axes[i]
    group_df = df_plot[df_plot['Clean_Group'] == group_name]
    family_order = group_df['Clean_Family'].drop_duplicates().tolist()
    
    sns.boxplot(
      data=group_df,
      x='Max LCSS',
      y='Clean_Family',
      hue='Split',
      order=family_order,
      showfliers=False,
      palette='pastel',
      boxprops={'alpha': 0.5},
      ax=ax
    )
    
    sns.stripplot(
      data=group_df,
      x='Max LCSS',
      y='Clean_Family',
      hue='Split',
      order=family_order,
      dodge=True,
      alpha=0.6,
      jitter=True,
      size=3,
      palette='deep',
      ax=ax
    )
    
    import re
    # Add a red dashed line marking the exact Split Cutoff for each family
    for idx, clean_f in enumerate(family_order):
      match = re.search(r'\(Cutoff: ([\d\.]+)\)', clean_f)
      if match:
        cutoff_val = float(match.group(1))
        # Draw a vertical marker spanning exactly this family's row
        ax.vlines(x=cutoff_val, ymin=idx - 0.4, ymax=idx + 0.4, color='red', linestyle='--', linewidth=1.5, alpha=0.7, zorder=5)
        
    ax.set_title(group_name, fontsize=12, fontweight='bold', pad=10)
    if i == n_groups - 1:
      ax.set_xlabel('Maximum Within-Class LCSS Score', fontsize=11)
    else:
      ax.set_xlabel('')
        
    ax.set_ylabel('')
    ax.grid(True, axis='x', linestyle='--', alpha=0.7)
    
    handles, labels = ax.get_legend_handles_labels()
    if i == 0 and len(handles) >= 2:
      import matplotlib.lines as mlines
      cutoff_line = mlines.Line2D([], [], color='red', linestyle='--', linewidth=1.5, label='Split Cutoff')
      handles = handles[:2] + [cutoff_line]
      labels = labels[:2] + ['Split Cutoff']
      ax.legend(handles, labels, title='Legend', bbox_to_anchor=(1.05, 1), loc='upper left')
    else:
      if ax.get_legend() is not None:
        ax.get_legend().remove()
          
  plt.suptitle('Max Within-Class LCSS Distributions: Train vs Test Sets', fontsize=16, y=1.01, fontweight='bold')
  plt.tight_layout()
  
  return fig
