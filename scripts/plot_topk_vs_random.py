import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.config import BASE_DIR, RESULTS_DIR


FEAT_META = [
  ('aac', 'AAC (20d)'),
  ('dpc', 'DPC (400d)'),
  ('2oaac', '2-OAAC (400d)'),
  ('tpc', 'TPC (8,000d)'),
  ('3oaac', '3-OAAC (8,000d)'),
]


def main():
  import argparse
  parser = argparse.ArgumentParser()
  parser.add_argument('--val-dir', type=str, default=os.path.join(RESULTS_DIR, 'validation'))
  parser.add_argument('--out-fig', type=str, default=os.path.join(RESULTS_DIR, 'figures', 'swissprot_topk_vs_random.png'))
  args = parser.parse_args()

  sum_df = pd.read_csv(os.path.join(args.val_dir, 'topk_vs_random_tuned_swissprot_summary.csv'))
  pp_df = pd.read_csv(os.path.join(args.val_dir, 'topk_vs_random_tuned_swissprot_per_pair.csv'))

  plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 9.0,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 0.8,
    'savefig.facecolor': 'white',
    'figure.facecolor': 'white',
  })

  fig, axes = plt.subplots(1, 5, figsize=(15.5, 3.45), sharey=True)
  k_vals = [3, 5, 7, 10]
  x = np.arange(len(k_vals))

  c_top = '#0072B2'
  c_rand = '#E69F00'
  c_bot = '#D55E00'

  for ax, (feat, title) in zip(axes, FEAT_META):
    sub_s = sum_df[sum_df['Feature'] == feat].sort_values('K')
    sub_p = pp_df[pp_df['Feature'] == feat]

    top_m = sub_s['TopK_Mean'].to_numpy()
    rand_m = sub_s['RandomK_Mean'].to_numpy()
    bot_m = sub_s['BottomK_Mean'].to_numpy()

    # Shaded 25th-75th percentile band across the 24 pairs for random-k draws
    r_q25 = [sub_p[sub_p['K'] == k]['RandomK_Test_AM_Mean'].quantile(0.25) for k in k_vals]
    r_q75 = [sub_p[sub_p['K'] == k]['RandomK_Test_AM_Mean'].quantile(0.75) for k in k_vals]
    ax.fill_between(x, r_q25, r_q75, color=c_rand, alpha=0.18, linewidth=0, zorder=1)

    ax.plot(x, top_m, marker='o', markersize=5.5, linewidth=2.0, color=c_top, label='Top-$k$ MCI', zorder=4)
    ax.plot(x, rand_m, marker='s', markersize=4.8, linewidth=1.7, linestyle='--', color=c_rand, label='Random-$k$ (30 draws)', zorder=3)
    ax.plot(x, bot_m, marker='^', markersize=5.0, linewidth=1.7, linestyle=':', color=c_bot, label='Bottom-$k$ MCI', zorder=2)

    # Significance marker for top-k vs. random-k Wilcoxon test
    for xi, (pv, ym) in enumerate(zip(sub_s['Wilcoxon_p_vs_Random'].to_numpy(), top_m)):
      stars = '***' if pv < 1e-3 else ('**' if pv < 1e-2 else ('*' if pv < 5e-2 else ''))
      if stars:
        ax.text(xi, ym + 0.018, stars, ha='center', va='bottom', fontsize=8.0, fontweight='bold', color=c_top)

    ax.set_title(title, fontsize=10.5, fontweight='bold', pad=8)
    ax.set_xticks(x)
    ax.set_xticklabels([str(k) for k in k_vals])
    ax.set_xlabel('Number of amino acids ($k$)', fontsize=9.0)
    ax.set_ylim(0.50, 1.02)
    ax.grid(axis='y', linestyle=':', alpha=0.45)

  axes[0].set_ylabel('Mean test AM score (24 pairs)', fontsize=9.5)
  handles, labels = axes[0].get_legend_handles_labels()
  fig.legend(
    handles, labels, loc='upper center', ncol=3, frameon=False,
    fontsize=9.5, bbox_to_anchor=(0.5, 1.03)
  )
  fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])

  out_fig = args.out_fig
  os.makedirs(os.path.dirname(out_fig), exist_ok=True)
  fig.savefig(out_fig, dpi=300, bbox_inches='tight')
  plt.close(fig)

  paper_fig = os.path.join(BASE_DIR, 'paralog-paper', 'review_commons', 'Figures', 'swissprot_topk_vs_random.png')
  if os.path.isdir(os.path.dirname(paper_fig)):
    shutil.copy2(out_fig, paper_fig)
    print(f'Saved {out_fig} and copied to {paper_fig}')
  else:
    print(f'Saved {out_fig}')


if __name__ == '__main__':
  main()
