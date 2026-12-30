import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.lines as mlines

from src.config import BASE_DIR


PAIR_LABELS = {
  'lysozyme_c_vs_alpha_lactalbumin': r'Lysozyme C vs. $\alpha$-Lactalbumin',
  'trypsin_vs_chymotrypsin': 'Trypsin vs. Chymotrypsin',
  'gale_vs_rmlb': 'GalE vs. RmlB',
  'ldh_a_vs_ldh_b': 'LDH-A vs. LDH-B',
  'alpha_crystallin_vs_shsp_other': r'$\alpha$-Crystallin vs. sHSP Other',
  'alpha_amylase_vs_alpha_glucosidase': r'$\alpha$-Amylase vs. $\alpha$-Glucosidase',
  'c3_nsat_vs_c4_nsat': 'C3-NSAT vs. C4-NSAT',
  'cytochrome_p450_cyp3_vs_cytochrome_p450_cyp51': 'CYP3 vs. CYP51',
  'adenylate_cyclase_vs_guanylate_cyclase': 'Adenylate vs. Guanylate cyclase',
  'cdk1_vs_cdk2': 'CDK1 vs. CDK2',
  'lactate_dehydrogenase_vs_malate_dehydrogenase': 'LDH vs. MDH',
  'gpcr_glutamate_like_vs_gpcr_secretin_like': 'GPCR: Glutamate vs. Secretin',
}

FEAT_ORDER = ['esmc_600m', '3oaac', '2oaac', 'dpc', 'tpc', 'aac']
FEAT_LABELS = {
  'tpc': 'TPC\n(8,000d)',
  'dpc': 'DPC\n(400d)',
  'esmc_600m': 'ESM-C\n(1,152d)',
  '2oaac': '2-OAAC\n(400d)',
  '3oaac': '3-OAAC\n(8,000d)',
  'aac': 'AAC\n(20d)',
}

METHOD_ORDER = ['linear', 'rbf', 'poly2', 'poly3', 'best_nl']
METHOD_LABELS = {
  'linear': 'Linear SVM',
  'rbf': 'RBF',
  'poly2': 'Poly-2',
  'poly3': 'Poly-3',
  'best_nl': 'Best NL*',
}
METHOD_COLORS = {
  'linear': '#2C3E50',
  'rbf': '#0072B2',
  'poly2': '#009E73',
  'poly3': '#E69F00',
  'best_nl': '#8E44AD',
}
METHOD_MARKERS = {
  'linear': 'o',
  'rbf': 's',
  'poly2': '^',
  'poly3': 'v',
  'best_nl': 'D',
}


def setup_style():
  plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 9.2,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 0.8,
    'savefig.facecolor': 'white',
    'figure.facecolor': 'white',
  })


def compute_best_nl_pair(nlf_df):
  tie_order = {'rbf': 0, 'poly2': 1, 'poly3': 2}
  df = nlf_df.copy()
  df['tie_rank'] = df['Kernel'].map(tie_order)
  df = df.sort_values(
    ['Pair', 'Feature', 'Fold', 'Val_Balanced_Accuracy', 'tie_rank'],
    ascending=[True, True, True, False, True],
  )
  best_folds = df.groupby(['Pair', 'Feature', 'Fold'], as_index=False).first()
  return best_folds.groupby(['Pair', 'Feature'], as_index=False)['Test_Balanced_Accuracy'].mean()


def p_stars(p):
  if p < 0.001:
    return '***'
  if p < 0.01:
    return '**'
  if p < 0.05:
    return '*'
  return ''


def main():
  import argparse
  parser = argparse.ArgumentParser()
  parser.add_argument('--sp-dir', type=str, default=os.path.join(BASE_DIR, 'saved_results', 'v2_sp_mm95_gram'))
  args = parser.parse_args()
  setup_style()
  sp_dir = args.sp_dir
  lin_df = pd.read_csv(os.path.join(sp_dir, 'results_linear_svm.csv'))
  esmc_df = pd.read_csv(os.path.join(sp_dir, 'results_esmc.csv'))
  hmm_df = pd.read_csv(os.path.join(sp_dir, 'results_hmm.csv'))
  nl_df = pd.read_csv(os.path.join(sp_dir, 'results_nonlinear_svm.csv'))
  nlf_df = pd.read_csv(os.path.join(sp_dir, 'results_nonlinear_svm_folds.csv'))

  lin_all = pd.concat([
    lin_df[['Pair', 'Feature', 'Test_Balanced_Accuracy']],
    esmc_df[['Pair', 'Feature', 'Test_Balanced_Accuracy']],
  ], ignore_index=True)
  best_nl_pair = compute_best_nl_pair(nlf_df)
  pairs = sorted(lin_df['Pair'].unique())
  hmm_mean = float(hmm_df['Test_Balanced_Accuracy'].mean())

  fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(12.6, 4.05), gridspec_kw={'width_ratios': [1.28, 1.0]}
  )

  # Panel (a): Linear vs RBF / Poly-2 / Poly-3 / Best NL* (mean ± s.d. across 24 pairs)
  x_centers = np.arange(len(FEAT_ORDER))
  offsets = np.linspace(-0.30, 0.30, len(METHOD_ORDER))

  ax1.axhline(hmm_mean, color='#C0392B', linestyle='--', lw=1.1, alpha=0.8, zorder=1)
  ax1.text(
    len(FEAT_ORDER) - 0.50, hmm_mean + 0.003, f'Profile HMM ({hmm_mean:.3f})',
    ha='right', va='bottom', fontsize=7.0, color='#C0392B', fontweight='bold',
    bbox=dict(facecolor='white', edgecolor='none', pad=1.0, alpha=0.90), zorder=4,
  )

  for f_idx, feat in enumerate(FEAT_ORDER):
    if f_idx % 2 == 1:
      ax1.axvspan(f_idx - 0.45, f_idx + 0.45, color='#F4F6F7', zorder=0)
    lin_s = lin_all[lin_all['Feature'] == feat].set_index('Pair').loc[pairs, 'Test_Balanced_Accuracy']

    for m_idx, method in enumerate(METHOD_ORDER):
      if method == 'linear':
        s = lin_s
      elif method == 'best_nl':
        s = best_nl_pair[best_nl_pair['Feature'] == feat].set_index('Pair').loc[pairs, 'Test_Balanced_Accuracy']
      else:
        s = nl_df[(nl_df['Feature'] == feat) & (nl_df['Kernel'] == method)].set_index('Pair').loc[pairs, 'Test_Balanced_Accuracy']

      mean_v = float(s.mean())
      sd_v = float(s.std(ddof=0))
      xp = x_centers[f_idx] + offsets[m_idx]
      ax1.errorbar(
        xp, mean_v, yerr=sd_v,
        fmt=METHOD_MARKERS[method], markersize=5.6,
        color=METHOD_COLORS[method], markeredgecolor='white', markeredgewidth=0.5,
        ecolor=METHOD_COLORS[method], elinewidth=1.35, capsize=2.2, alpha=0.95, zorder=3,
      )

      if method != 'linear':
        diff = (s - lin_s).to_numpy()
        if np.any(np.abs(diff) > 1e-12):
          p = float(wilcoxon(diff, zero_method='wilcox', alternative='two-sided').pvalue)
          stars = p_stars(p)
          if stars:
            y_star = min(1.018, mean_v + sd_v + 0.005)
            star_color = '#009E73' if diff.mean() > 0 else '#C0392B'
            ax1.text(
              xp, y_star, stars, ha='center', va='bottom',
              fontsize=8.0, fontweight='bold', color=star_color,
            )

  ax1.set_xticks(x_centers)
  ax1.set_xticklabels([FEAT_LABELS[f] for f in FEAT_ORDER], fontsize=8.1)
  ax1.set_xlim(-0.52, len(FEAT_ORDER) - 0.48)
  ax1.set_ylim(0.835, 1.032)
  ax1.set_yticks([0.85, 0.90, 0.95, 1.00])
  ax1.set_ylabel('Mean Test AM Score (24 Pairs)', fontsize=9.3, fontweight='bold')
  ax1.set_title('(a) Linear vs. Non-Linear Kernel SVMs (Mean $\\pm$ s.d.)', fontsize=10.2, fontweight='bold', pad=7)
  ax1.grid(axis='y', linestyle='--', alpha=0.45, zorder=0)

  legend_a = [
    mlines.Line2D(
      [], [], marker=METHOD_MARKERS[m], color=METHOD_COLORS[m],
      markeredgecolor='white', markersize=5.6, lw=1.3, label=METHOD_LABELS[m]
    )
    for m in METHOD_ORDER
  ]
  ax1.legend(
    handles=legend_a, loc='lower left', ncol=3, fontsize=7.1,
    frameon=True, facecolor='white', edgecolor='#D0D3D4', framealpha=0.95,
    columnspacing=0.9, handletextpad=0.4,
  )

  # Panel (b): ESM-C 600M Linear -> Best NL* dumbbell on the 10 pairs where linear < 0.99
  e_lin = esmc_df.set_index('Pair')['Test_Balanced_Accuracy']
  e_bnl = best_nl_pair[best_nl_pair['Feature'] == 'esmc_600m'].set_index('Pair')['Test_Balanced_Accuracy']
  low_pairs = list(e_lin[e_lin < 0.99].sort_values(ascending=True).index)
  y_pos = np.arange(len(low_pairs))[::-1]

  for y, pair in zip(y_pos, low_pairs):
    if y % 2 == 0:
      ax2.axhspan(y - 0.5, y + 0.5, color='#F4F6F7', zorder=0)
    lv = float(e_lin.loc[pair])
    bv = float(e_bnl.loc[pair])
    seg_color = '#009E73' if bv > lv + 1e-6 else ('#C0392B' if bv < lv - 1e-6 else '#BDC3C7')
    ax2.plot([lv, bv], [y, y], color=seg_color, lw=2.0, alpha=0.9, zorder=2)
    ax2.scatter(
      lv, y, s=36, marker='o', facecolor='white',
      edgecolor='#2C3E50', lw=1.4, zorder=3,
    )
    ax2.scatter(
      bv, y, s=38, marker='D', color='#8E44AD',
      edgecolor='white', lw=0.45, zorder=4,
    )
    delta = bv - lv
    if abs(delta) >= 0.005:
      x_txt = max(lv, bv) + 0.005
      ax2.text(
        x_txt, y, f'{delta:+.2f}', va='center', ha='left',
        fontsize=6.9, color=seg_color, fontweight='bold',
      )

  ax2.set_yticks(y_pos)
  ax2.set_yticklabels([PAIR_LABELS[p] for p in low_pairs], fontsize=7.6)
  ax2.set_xlim(0.775, 1.038)
  ax2.set_ylim(-0.6, len(low_pairs) - 0.4)
  ax2.set_xlabel('Test AM Score (Balanced Accuracy)', fontsize=9.3, fontweight='bold')
  ax2.set_title('(b) ESM-C 600M Pairs with Linear AM < 0.99', fontsize=10.2, fontweight='bold', pad=7)
  ax2.grid(axis='x', linestyle='--', alpha=0.45, zorder=1)

  legend_b = [
    mlines.Line2D([], [], marker='o', color='none', markerfacecolor='white',
                  markeredgecolor='#2C3E50', markeredgewidth=1.4, markersize=5.8, label='Linear ESM-C'),
    mlines.Line2D([], [], marker='D', color='none', markerfacecolor='#8E44AD',
                  markeredgecolor='white', markersize=5.8, label='Best NL* ESM-C'),
    mlines.Line2D([], [], color='#009E73', lw=2.0, label='Gain'),
    mlines.Line2D([], [], color='#C0392B', lw=2.0, label='Drop'),
  ]
  ax2.legend(
    handles=legend_b, loc='lower left', ncol=2, fontsize=7.0,
    frameon=True, facecolor='white', edgecolor='#D0D3D4', framealpha=0.95,
    columnspacing=0.9, handletextpad=0.4,
  )

  fig.tight_layout(w_pad=2.1)
  out_dir = os.path.join(sp_dir, 'figures')
  os.makedirs(out_dir, exist_ok=True)
  out_path = os.path.join(out_dir, 'swissprot_nonlinear_vs_linear.png')
  paper_fig_dir = os.path.join(BASE_DIR, 'paralog-paper', 'review_commons', 'Figures')
  fig.savefig(out_path, dpi=300, bbox_inches='tight', pad_inches=0.06)
  plt.close(fig)
  if os.path.isdir(paper_fig_dir):
    paper_path = os.path.join(paper_fig_dir, 'swissprot_nonlinear_vs_linear.png')
    with open(out_path, 'rb') as f_in, open(paper_path, 'wb') as f_out:
      f_out.write(f_in.read())
    print(f'Saved {out_path} and copied to {paper_path}')
  else:
    print(f'Saved {out_path}')


if __name__ == '__main__':
  main()
