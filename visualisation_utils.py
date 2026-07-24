import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import math
import matplotlib.lines as mlines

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
  showing the maximum test vs train LCSS scores for each paralog pair.
  
  Parameters:
  lcss_df (pd.DataFrame): DataFrame containing 'Pair', 'Family', and 'Max_Train_LCSS'
  """
  def clean_pair_name(pair):
    title_str = pair.replace('_vs_', ' vs. ').replace('_', ' ').title()
    title_str = title_str.replace(' Vs. ', ' vs. ')
    title_str = title_str.replace('Gpcr', 'GPCR')
    title_str = title_str.replace('Cdk', 'CDK')
    title_str = title_str.replace('Shsp', 'sHSP')
    title_str = title_str.replace('Alpha', r'$\alpha$')
    title_str = title_str.replace('Beta', r'$\beta$')
    title_str = title_str.replace('Gamma', r'$\gamma$')
    if pair == 'g_alpha_s_vs_g_alpha_i':
      title_str = r'G Proteins: G(s) $\alpha$ vs. G(i) $\alpha$'
    
    parts = title_str.split(' vs. ')
    if len(parts) == 2:
      words1 = parts[0].split()
      words2 = parts[1].split()
      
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
          
    return title_str
    
  lcss_df = lcss_df.copy()
  lcss_df['Clean_Pair'] = lcss_df['Pair'].apply(clean_pair_name)
  
  plt.figure(figsize=(10, 8))
  
  sns.boxplot(
    data=lcss_df, 
    x='Max_Train_LCSS', 
    y='Clean_Pair', 
    color='lightgray',
    showfliers=False
  )
  
  sns.stripplot(
    data=lcss_df, 
    x='Max_Train_LCSS', 
    y='Clean_Pair', 
    hue='Clean_Pair',
    alpha=0.6,
    jitter=True,
    size=4,
    legend=False
  )
  
  plt.xlabel('Max Test vs Train LCSS', fontsize=12)
  plt.ylabel('')
  plt.title('Max Test vs Train LCSS Scores per Paralog Pair', fontsize=14, pad=15, fontweight='bold')
  
  plt.grid(True, axis='x', linestyle='--', alpha=0.7)
  plt.tight_layout()
  
  return plt.gcf()
