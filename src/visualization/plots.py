import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import math
import matplotlib.lines as mlines
import os
import pickle
import joblib
from src.config import BASE_DIR, DATASET_DIR, RESULTS_DIR, get_all_pairs
from src.scoring.lcss import get_max_within_group


def _resolve_repo_path(path):
  """Resolves paths cleanly whether invoked from repo root or a subdirectory like notebooks/."""
  if path is None or os.path.isabs(path) or os.path.exists(path):
    return path
  return os.path.join(BASE_DIR, path)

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
  # Get unique pairs
  pairs = results_df['Pair'].unique()
  
  # Prettier names for the features to improve xtick labels
  feature_names = {
    'aac': 'AAC',
    '4group': '4-Group',
    '6group': '6-Group',
    'dayhoff': 'Dayhoff',
    'conjoint_triad': 'Conjoint Triad',
    'taylor': 'Taylor',
    'multilabel': 'Multi-label',
    '2oaac': '2-OAAC',
    '3oaac': '3-OAAC',
    'dpc': 'DPC',
    'tpc': 'TPC',
    'dpc_2oaac': 'DPC + 2-OAAC',
    'profile_hmm': 'Profile HMM'
  }
  
  # Only plot for the features that are in feature_names
  features = [f for f in results_df['Feature'].unique() if f in feature_names]
  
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
    
  cols = min(4, n_pairs)
  rows = math.ceil(n_pairs / cols)
  
  fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 2.8 * rows), squeeze=False, sharey=True, sharex=True)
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
        row.get(train_col, np.nan), 
        row.get(val_col, np.nan), 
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
    title_str = title_str.replace('Shsp', 'sHSP').replace('Ldh', 'LDH').replace(' Like', '')
    title_str = title_str.replace('Alpha', r'$\alpha$')
    title_str = title_str.replace('Beta', r'$\beta$')
    title_str = title_str.replace('Gamma', r'$\gamma$')
    
    # Override for Guanine nucleotide-binding proteins for standard biological nomenclature
    if pair == 'g_alpha_s_vs_g_alpha_i':
      title_str = r'G Proteins: G(s) $\alpha$ vs. G(i) $\alpha$'
      
    ax.set_title(title_str, fontsize=14, pad=10, fontweight='bold')
    
    ax.set_ylim(0.2, 1.05)
    ax.set_xlim(-0.5, len(features) - 0.5)
    ax.set_ylabel('')
    
    ax.set_xticks(range(len(features)))
    # Keep xtick labels only for the bottom-most subplots in each column
    if i + cols >= len(pairs):
      ax.set_xticklabels([feature_names.get(f, f) for f in features], rotation=60, ha='right', fontsize=12)
      ax.tick_params(axis='x', labelbottom=True)
    else:
      ax.set_xticklabels([])
      ax.tick_params(axis='x', labelbottom=False)
    ax.tick_params(axis='y', labelsize=12)
    ax.set_yticks(np.arange(0.2, 1.1, 0.2))
    ax.set_yticks(np.arange(0.3, 1.1, 0.2), minor=True)
    ax.grid(True, which='major', linestyle='--', alpha=0.6, zorder=1)
    ax.grid(True, axis='y', which='minor', linestyle=':', alpha=0.4, zorder=1)
    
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
    
  import matplotlib.patches as mpatches
  feature_handles = [
      mpatches.Patch(color=base_colors[idx], label=feature_names.get(f, f))
      for idx, f in enumerate(features)
  ]
  fig.legend(handles=feature_handles, loc='upper center', bbox_to_anchor=(0.5, 1.02), ncol=len(features), fontsize=12, frameon=False)
    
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
    title_str = title_str.replace('Shsp', 'sHSP').replace('Ldh', 'LDH').replace(' Like', '')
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
    title_str = title_str.replace('Shsp', 'sHSP').replace('Ldh', 'LDH').replace(' Like', '')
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

_SHORT_FAMILY_NAMES = {
  'lysozyme_c': 'Lyz-C',
  'alpha_lactalbumin': r'$\alpha$-Lact',
  'histone_h2a': 'H2A',
  'histone_h2b': 'H2B',
  'hemoglobin_alpha': r'$\alpha$',
  'hemoglobin_beta': r'$\beta$',
  'tubulin_alpha': r'$\alpha$',
  'tubulin_beta': r'$\beta$',
  'cytochrome_p450_cyp3': 'CYP3',
  'cytochrome_p450_cyp51': 'CYP51',
  'interleukin_1_alpha': r'IL-1$\alpha$',
  'interleukin_1_beta': r'IL-1$\beta$',
  'lactate_dehydrogenase': 'LDH',
  'malate_dehydrogenase': 'MDH',
  'ldh_a': 'LDH-A',
  'ldh_b': 'LDH-B',
  'g_alpha_s': r'G(s) $\alpha$',
  'g_alpha_i': r'G(i) $\alpha$',
  'cdk1': 'CDK1',
  'cdk2': 'CDK2',
  'alpha_crystallin': r'$\alpha$-Crys',
  'shsp_other': 'sHSP',
  'trypsin': 'Tryp',
  'chymotrypsin': 'Chymo',
  'myoglobin': 'Myo',
  'gpcr_rhodopsin_like': 'Rh',
  'gpcr_glutamate_like': 'Glu',
  'gpcr_secretin_like': 'Sec',
  'gpcr_lipid': 'Lip',
  'gpcr_peptide': 'Pep',
  'gpcr_aminergic': 'Ami',
  'c3_nsat': 'C3-NSAT',
  'c4_nsat': 'C4-NSAT',
  'gale': 'GalE',
  'rmlb': 'RmlB',
  'adenylate_cyclase': 'AC',
  'guanylate_cyclase': 'GC',
  'alpha_amylase': 'Amy',
  'alpha_glucosidase': 'Gluc',
}


def _clean_similarity_name(name):
  title = name.replace('_', ' ').title()
  title = (title
           .replace('Gpcr', 'GPCR')
           .replace('Cdk', 'CDK')
           .replace('Shsp', 'sHSP')
           .replace('Ldh', 'LDH')
           .replace('Cyp', 'CYP')
           .replace(' Like', '')
           .replace('Nsat', 'NSAT')
           .replace('Gale', 'GalE')
           .replace('Rmlb', 'RmlB')
           .replace('Alpha', r'$\alpha$')
           .replace('Beta', r'$\beta$')
           .replace('Gamma', r'$\gamma$'))
  if name == 'g_alpha_s':
    title = r'G(s) $\alpha$'
  elif name == 'g_alpha_i':
    title = r'G(i) $\alpha$'
  elif name == 'c3_nsat':
    title = 'C3 NSAT'
  elif name == 'c4_nsat':
    title = 'C4 NSAT'
  return title


def _format_pair_title(pair):
  if pair == 'g_alpha_s_vs_g_alpha_i':
    return r'G Proteins: G(s) $\alpha$ vs. G(i) $\alpha$'
  if pair == 'c3_nsat_vs_c4_nsat':
    return 'NSATs: C3 vs. C4'
  if pair == 'adenylate_cyclase_vs_guanylate_cyclase':
    return 'Cyclases: Adenylate vs. Guanylate'
  if pair == 'alpha_amylase_vs_alpha_glucosidase':
    return r'GH13: $\alpha$-Amylase vs. $\alpha$-Glucosidase'

  title_str = _clean_similarity_name(pair).replace(' Vs ', ' vs. ')
  parts = title_str.split(' vs. ')
  if len(parts) == 2:
    words1, words2 = parts[0].split(), parts[1].split()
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
      rem1, rem2 = " ".join(words1[len(common_prefix):]), " ".join(words2[len(common_prefix):])
      return f"{prefix_str}: {rem1} vs. {rem2}"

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
      rem1, rem2 = " ".join(words1[:-len(common_suffix)]), " ".join(words2[:-len(common_suffix)])
      return f"{suffix_str}: {rem1} vs. {rem2}"
  return title_str


def _plot_pair_similarity_grid(within_scores, inter_scores, pairs, ylabel, scale=1.0, ylim=None):
  """Shared grid plotter for within-class vs. inter-class similarity boxplots."""
  n_pairs = len(pairs)
  if n_pairs == 0:
    return None

  cols = min(5, n_pairs)
  rows = math.ceil(n_pairs / cols)
  fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 3.2 * rows), squeeze=False, sharey=True)
  axes_flat = axes.flatten()

  last_plotted = -1
  for i, pair in enumerate(pairs):
    ax = axes_flat[i]
    if '_vs_' not in pair:
      continue
    fam1, fam2 = pair.split('_vs_')
    if fam1 not in within_scores or fam2 not in within_scores or pair not in inter_scores:
      continue

    w1 = np.asarray(within_scores[fam1], dtype=np.float32).flatten() * scale
    w2 = np.asarray(within_scores[fam2], dtype=np.float32).flatten() * scale
    inter = np.asarray(inter_scores[pair], dtype=np.float32).flatten() * scale

    data, labels, colors = [], [], []
    if len(w2) > 0:
      data.append(w2)
      labels.append(_SHORT_FAMILY_NAMES.get(fam2, _clean_similarity_name(fam2)))
      colors.append('magenta')
    if len(inter) > 0:
      data.append(inter)
      labels.append('Inter-class')
      colors.append('cyan')
    if len(w1) > 0:
      data.append(w1)
      labels.append(_SHORT_FAMILY_NAMES.get(fam1, _clean_similarity_name(fam1)))
      colors.append('blue')

    if not data:
      continue

    bplot = ax.boxplot(data, vert=True, patch_artist=True, labels=labels, showfliers=False)
    for patch, color in zip(bplot['boxes'], colors):
      patch.set_facecolor(color)
      patch.set_alpha(0.6)

    ax.set_title(_format_pair_title(pair), fontsize=14.5, fontweight='bold', pad=10)
    ax.tick_params(axis='both', which='major', labelsize=14)
    for tick in ax.get_xticklabels():
      tick.set_rotation(0)
      tick.set_horizontalalignment('center')
    if ylim is not None:
      ax.set_ylim(*ylim)
    ax.grid(True, axis='y', linestyle='--', alpha=0.7)
    last_plotted = i

  for row_idx in range(rows):
    axes[row_idx, 0].set_ylabel(ylabel, fontsize=16)

  for j in range(last_plotted + 1, len(axes_flat)):
    fig.delaxes(axes_flat[j])

  plt.tight_layout()
  return fig


def plot_lcss_pair_distributions(results_path='saved_results/results.csv',
                                 within_class_path='saved_results/lcss/within_class.pkl',
                                 inter_class_path='saved_results/lcss/inter_class.pkl'):
  """
  Plots box-plots of within-class and inter-class LCSS distributions for each paralog pair.
  """
  within_class_path = _resolve_repo_path(within_class_path)
  inter_class_path = _resolve_repo_path(inter_class_path)
  results_path = _resolve_repo_path(results_path)

  if not os.path.exists(within_class_path) or not os.path.exists(inter_class_path):
    print("LCSS data files not found.")
    return None

  with open(within_class_path, 'rb') as f:
    within_class_scores = pickle.load(f)
  with open(inter_class_path, 'rb') as f:
    inter_class_scores = pickle.load(f)

  if not os.path.exists(results_path):
    print("results.csv not found.")
    return None

  results_df = pd.read_csv(results_path)
  if 'Pair' not in results_df.columns:
    return None

  return _plot_pair_similarity_grid(
    within_class_scores, inter_class_scores, results_df['Pair'].unique(), ylabel='LCSS Score'
  )


def plot_identity_pair_distributions(dataset_mode='full',
                                     within_class_path=None,
                                     inter_class_path=None,
                                     pairs=None,
                                     as_percent=True,
                                     save_path=None):
  """
  Plots box-plots of exhaustive MMseqs2 within-class and inter-class pairwise
  sequence identity distributions across all canonical paralog pairs.
  """
  id_dir = os.path.join(RESULTS_DIR, 'identity')
  within_path = _resolve_repo_path(within_class_path or os.path.join(id_dir, f'within_class_{dataset_mode}.pkl'))
  inter_path = _resolve_repo_path(inter_class_path or os.path.join(id_dir, f'inter_class_{dataset_mode}.pkl'))

  if not os.path.exists(within_path) or not os.path.exists(inter_path):
    print(f"MMseqs2 identity data files not found ({within_path}, {inter_path}).")
    return None

  with open(within_path, 'rb') as f:
    within_scores = pickle.load(f)
  with open(inter_path, 'rb') as f:
    inter_scores = pickle.load(f)

  if pairs is None:
    pairs = [f"{p[1]}_vs_{p[2]}" for p in get_all_pairs()]

  scale = 100.0 if as_percent else 1.0
  ylabel = 'Sequence Identity (%)' if as_percent else 'Sequence Identity'
  ylim = (-3, 105) if as_percent else (-0.03, 1.05)

  fig = _plot_pair_similarity_grid(
    within_scores, inter_scores, pairs, ylabel=ylabel, scale=scale, ylim=ylim
  )
  if fig is not None and save_path is not None:
    resolved_save = _resolve_repo_path(save_path)
    os.makedirs(os.path.dirname(resolved_save), exist_ok=True)
    fig.savefig(resolved_save, dpi=300, bbox_inches='tight')
  return fig

def plot_aa_feature_importance(score_type='mci', feat_group='aac',
                               scores_path='saved_results/feature_importance_scores.csv',
                               models_dir='saved_classifiers'):
  """
  Plots AA-wise feature importance scores for each paralog pair.
  Colors x-ticks and bars based on the sign of the corresponding SVM coefficient.
  """
  if not os.path.exists(scores_path):
    print(f"Scores file not found: {scores_path}")
    return None
    
  score_col = 'MCI_Score' if score_type.lower() == 'mci' else 'Shapley_Score'
    
  df = pd.read_csv(scores_path)
  if feat_group is not None and 'Feature_Group' in df.columns:
    df = df[df['Feature_Group'] == feat_group]
    
  pairs = df['Pair'].unique()
  n_pairs = len(pairs)
  if n_pairs == 0:
    return None
    
  cols = min(5, n_pairs)
  rows = math.ceil(n_pairs / cols)
  
  fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.5 * rows), squeeze=False, sharey=True)
  axes = axes.flatten()
  
  def clean_name(name):
    title = name.replace('_', ' ').title()
    title = title.replace('Gpcr', 'GPCR').replace('Cdk', 'CDK').replace('Shsp', 'sHSP').replace('Ldh', 'LDH').replace(' Like', '')
    title = title.replace('Alpha', r'$\alpha$').replace('Beta', r'$\beta$').replace('Gamma', r'$\gamma$')
    if name == 'g_alpha_s': title = r'G(s) $\alpha$'
    elif name == 'g_alpha_i': title = r'G(i) $\alpha$'
    return title

  import matplotlib.patches as mpatches

  for i, pair in enumerate(pairs):
    ax = axes[i]
    pair_df = df[df['Pair'] == pair].copy()
    
    # Sort by feature score and keep top 10
    pair_df = pair_df.sort_values(by=score_col).tail(10)
    
    # Get coefficients from model
    model_path = os.path.join(models_dir, pair, f'{feat_group}.pkl')
    coef_signs = {}
    if os.path.exists(model_path):
      clf = joblib.load(model_path)
      # clf is a pipeline: StandardScaler -> LinearSVC
      coefs = clf.named_steps['linearsvc'].coef_[0]
      for idx, char in zip(pair_df['Feature_Idx'], pair_df['Feature_Name']):
        if feat_group == '2oaac':
          aa_idx = int(idx)
          associated_indices = set([aa_idx * 20 + j for j in range(20)] + [i * 20 + aa_idx for i in range(20)])
          votes = [np.sign(coefs[k]) for k in associated_indices]
          coef_signs[char] = 1 if sum(votes) >= 0 else -1
        else:
          # Feature_Idx is the index in the feature vector
          coef_signs[char] = np.sign(coefs[int(idx)])
    else:
      # Default to positive if model not found
      coef_signs = {char: 1 for char in pair_df['Feature_Name']}
      
    x_labels = pair_df['Feature_Name'].tolist()
    y_scores = pair_df[score_col].tolist()
    
    bars = ax.bar(x_labels, y_scores, color='lightgray')
    
    if '_vs_' in pair:
      fam1, fam2 = pair.split('_vs_')
      pos_class_name = clean_name(fam2)
      neg_class_name = clean_name(fam1)
    else:
      pos_class_name = "Class 1"
      neg_class_name = "Class 0"
      
    # Color xticks and bars
    ax.set_xticks(range(len(x_labels)))
    ax.set_xticklabels(x_labels, fontsize=14)
    ax.tick_params(axis='y', labelsize=14)
    for idx, (tick_label, char) in enumerate(zip(ax.get_xticklabels(), x_labels)):
      sign = coef_signs.get(char, 1)
      if sign > 0:
        tick_label.set_color('green')
        bars[idx].set_color('green')
      else:
        tick_label.set_color('red')
        bars[idx].set_color('red')
        
    # Set legend
    pos_patch = mpatches.Patch(color='green', label=f'{pos_class_name}')
    neg_patch = mpatches.Patch(color='red', label=f'{neg_class_name}')
    ax.legend(handles=[pos_patch, neg_patch], fontsize=14, loc='upper left')
    
    # Format title
    title_str = clean_name(pair).replace(' Vs ', ' vs. ')
    parts = title_str.split(' vs. ')
    if len(parts) == 2:
      words1, words2 = parts[0].split(), parts[1].split()
      common_prefix = []
      for w1, w2 in zip(words1, words2):
        if w1 == w2: common_prefix.append(w1)
        else: break
      if common_prefix and len(common_prefix) < len(words1) and len(common_prefix) < len(words2):
        prefix_str = " ".join(common_prefix)
        if not prefix_str.endswith('s') and not prefix_str[-1].isdigit(): prefix_str += 's'
        rem1, rem2 = " ".join(words1[len(common_prefix):]), " ".join(words2[len(common_prefix):])
        title_str = f"{prefix_str}: {rem1} vs. {rem2}"
      else:
        common_suffix = []
        for w1, w2 in zip(reversed(words1), reversed(words2)):
          if w1 == w2: common_suffix.insert(0, w1)
          else: break
        if common_suffix and len(common_suffix) < len(words1) and len(common_suffix) < len(words2):
          suffix_str = " ".join(common_suffix)
          if not suffix_str.endswith('s') and not suffix_str[-1].isdigit(): suffix_str += 's'
          rem1, rem2 = " ".join(words1[:-len(common_suffix)]), " ".join(words2[:-len(common_suffix)])
          title_str = f"{suffix_str}: {rem1} vs. {rem2}"
          
    if pair == 'g_alpha_s_vs_g_alpha_i': title_str = r'G Proteins: G(s) $\alpha$ vs. G(i) $\alpha$'
    
    ax.set_title(title_str, fontsize=15.5, fontweight='bold', pad=10)
    ax.set_ylabel('')
    ax.grid(True, axis='y', linestyle='--', alpha=0.7)
    
  # Hide unused subplots
  for j in range(i + 1, len(axes)):
    fig.delaxes(axes[j])
    
  plt.tight_layout()
  return fig
