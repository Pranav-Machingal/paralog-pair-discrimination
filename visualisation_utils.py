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
    Different colors represent Train/Val/Test (darkest for Test).
    Different symbols represent the different features.
    
    Parameters:
    results_df (pd.DataFrame): DataFrame containing the classification results.
    metric_suffix (str): The metric to plot. Will look for Train_{metric}, 
                         Val_{metric}, and Test_{metric} columns.
    """
    # Get unique pairs and features
    pairs = results_df['Pair'].unique()
    features = results_df['Feature'].unique()
    
    # Set up marker dictionary for features
    markers = ['o', 's', '^', 'D', 'v', 'p', '*', 'h', '<', '>']
    feature_markers = {feat: markers[i % len(markers)] for i, feat in enumerate(features)}
    
    # Set up colors for train/val/test (light to dark blues)
    colors = sns.color_palette("Blues", 4)
    train_color, val_color, test_color = colors[1], colors[2], colors[3]
    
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
        
        # Connect the train/val/test points for the same feature with a light line first
        for feat in features:
            feat_df = pair_df[pair_df['Feature'] == feat]
            if feat_df.empty: continue
            row = feat_df.iloc[0]
            train_col = f'Train_{metric_suffix}'
            val_col = f'Val_{metric_suffix}'
            test_col = f'Test_{metric_suffix}'
            
            scores = [row.get(train_col, row.get('Train_Accuracy', np.nan)), 
                      row.get(val_col, row.get('Val_Balanced_Accuracy', np.nan)), 
                      row.get(test_col, np.nan)]
            ax.plot([feat, feat, feat], scores, color='gray', linestyle=':', alpha=0.5, zorder=2)
            
        # Plot scatters for each feature
        for feat in features:
            feat_df = pair_df[pair_df['Feature'] == feat]
            if feat_df.empty:
                continue
                
            row = feat_df.iloc[0]
            train_col = f'Train_{metric_suffix}'
            val_col = f'Val_{metric_suffix}'
            test_col = f'Test_{metric_suffix}'
            
            train_score = row.get(train_col, row.get('Train_Accuracy', np.nan))
            val_score = row.get(val_col, row.get('Val_Balanced_Accuracy', np.nan))
            test_score = row.get(test_col, np.nan)
            
            x_vals = [feat, feat, feat]
            y_vals = [train_score, val_score, test_score]
            c_vals = [train_color, val_color, test_color]
            
            # Plot the points
            for x, y, c in zip(x_vals, y_vals, c_vals):
                if not pd.isna(y):
                    ax.scatter(x, y, color=c, marker=feature_markers[feat], s=100, 
                               edgecolor='k', linewidth=0.5, zorder=3)
                           
        ax.set_title(pair, fontsize=12, pad=10)
        ax.set_ylim(-0.05, 1.05)
        ax.set_ylabel(f'{metric_suffix.replace("_", " ")}')
        ax.tick_params(axis='x', rotation=45)
        ax.grid(True, linestyle='--', alpha=0.6, zorder=1)
        
    # Hide unused subplots
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])
        
    # Create custom legends
    # Legend for Splits (Colors)
    split_handles = [
        mlines.Line2D([], [], color=train_color, marker='o', linestyle='None', markersize=8, label='Train'),
        mlines.Line2D([], [], color=val_color, marker='o', linestyle='None', markersize=8, label='Val'),
        mlines.Line2D([], [], color=test_color, marker='o', linestyle='None', markersize=8, label='Test')
    ]
    
    # Legend for Features (Markers)
    feat_handles = [
        mlines.Line2D([], [], color='gray', marker=feature_markers[f], linestyle='None', markersize=8, label=f)
        for f in features
    ]
    
    # Add legends outside the plot
    fig.legend(handles=split_handles, title="Split", loc='center left', bbox_to_anchor=(1.02, 0.6))
    fig.legend(handles=feat_handles, title="Feature", loc='center left', bbox_to_anchor=(1.02, 0.4))
    
    plt.tight_layout()
    return fig
