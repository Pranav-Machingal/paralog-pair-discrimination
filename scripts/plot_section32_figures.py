import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.stats import spearmanr, hypergeom

from src.config import BASE_DIR, RESULTS_DIR, get_all_pairs


FAMILY_SHORT = {
  'lysozyme_c': 'Lysozyme C',
  'alpha_lactalbumin': r'$\alpha$-Lact.',
  'trypsin': 'Trypsin',
  'chymotrypsin': 'Chymo.',
  'tubulin_alpha': r'Tub-$\alpha$',
  'tubulin_beta': r'Tub-$\beta$',
  'interleukin_1_alpha': r'IL-1$\alpha$',
  'interleukin_1_beta': r'IL-1$\beta$',
  'histone_h2a': 'H2A',
  'histone_h2b': 'H2B',
  'cytochrome_p450_cyp3': 'CYP3',
  'cytochrome_p450_cyp51': 'CYP51',
  'myoglobin': 'Myoglobin',
  'hemoglobin_alpha': r'Hb-$\alpha$',
  'hemoglobin_beta': r'Hb-$\beta$',
  'lactate_dehydrogenase': 'LDH',
  'malate_dehydrogenase': 'MDH',
  'ldh_a': 'LDH-A',
  'ldh_b': 'LDH-B',
  'g_alpha_s': r'G(s)$\alpha$',
  'g_alpha_i': r'G(i)$\alpha$',
  'cdk1': 'CDK1',
  'cdk2': 'CDK2',
  'alpha_crystallin': r'$\alpha$-Cryst.',
  'shsp_other': 'sHSP Other',
  'c3_nsat': 'C3-NSAT',
  'c4_nsat': 'C4-NSAT',
  'gale': 'GalE',
  'rmlb': 'RmlB',
  'adenylate_cyclase': 'AC',
  'guanylate_cyclase': 'GC',
  'alpha_amylase': r'$\alpha$-Amy.',
  'alpha_glucosidase': r'$\alpha$-Gluc.',
  'gpcr_rhodopsin_like': 'Rhod.',
  'gpcr_glutamate_like': 'Glut.',
  'gpcr_secretin_like': 'Secr.',
  'gpcr_lipid': 'Lipid',
  'gpcr_peptide': 'Peptide',
  'gpcr_aminergic': 'Amin.',
}

PAIR_TITLES = {
  'lysozyme_c_vs_alpha_lactalbumin': r'Lysozyme C vs. $\alpha$-Lactalbumin',
  'trypsin_vs_chymotrypsin': 'Trypsin vs. Chymotrypsin',
  'tubulin_alpha_vs_tubulin_beta': r'Tubulin $\alpha$ vs. $\beta$',
  'interleukin_1_alpha_vs_interleukin_1_beta': r'IL-1 $\alpha$ vs. $\beta$',
  'histone_h2a_vs_histone_h2b': 'Histone H2A vs. H2B',
  'cytochrome_p450_cyp3_vs_cytochrome_p450_cyp51': 'CYP3 vs. CYP51',
  'myoglobin_vs_hemoglobin_alpha': r'Myoglobin vs. Hemoglobin-$\alpha$',
  'myoglobin_vs_hemoglobin_beta': r'Myoglobin vs. Hemoglobin-$\beta$',
  'hemoglobin_alpha_vs_hemoglobin_beta': r'Hemoglobin-$\alpha$ vs. $\beta$',
  'lactate_dehydrogenase_vs_malate_dehydrogenase': 'LDH vs. MDH',
  'ldh_a_vs_ldh_b': 'LDH-A vs. LDH-B',
  'g_alpha_s_vs_g_alpha_i': r'G(s) $\alpha$ vs. G(i) $\alpha$',
  'cdk1_vs_cdk2': 'CDK1 vs. CDK2',
  'alpha_crystallin_vs_shsp_other': r'$\alpha$-Crystallin vs. sHSP Other',
  'c3_nsat_vs_c4_nsat': 'C3-NSAT vs. C4-NSAT',
  'gale_vs_rmlb': 'GalE vs. RmlB',
  'adenylate_cyclase_vs_guanylate_cyclase': 'Adenylate vs. Guanylate cyclase',
  'alpha_amylase_vs_alpha_glucosidase': r'$\alpha$-Amylase vs. $\alpha$-Glucosidase',
  'gpcr_rhodopsin_like_vs_gpcr_glutamate_like': 'GPCR: Rhodopsin vs. Glutamate',
  'gpcr_rhodopsin_like_vs_gpcr_secretin_like': 'GPCR: Rhodopsin vs. Secretin',
  'gpcr_glutamate_like_vs_gpcr_secretin_like': 'GPCR: Glutamate vs. Secretin',
  'gpcr_lipid_vs_gpcr_peptide': 'GPCR: Lipid vs. Peptide',
  'gpcr_lipid_vs_gpcr_aminergic': 'GPCR: Lipid vs. Aminergic',
  'gpcr_peptide_vs_gpcr_aminergic': 'GPCR: Peptide vs. Aminergic',
}

COLOR_FAM1 = '#0072B2'  # class 0 (negative SVM coefficient)
COLOR_FAM2 = '#D55E00'  # class 1 (positive SVM coefficient)


def setup_style():
  plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 9.0,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 0.8,
    'savefig.facecolor': 'white',
    'figure.facecolor': 'white',
  })


def get_mean_coefs(models_dir, pair):
  splits = joblib.load(os.path.join(models_dir, pair, 'aac_all_splits.pkl'))
  coefs = []
  for m in splits.values():
    step = [v for _, v in m.named_steps.items() if hasattr(v, 'coef_')][0]
    coefs.append(step.coef_[0])
  return np.mean(np.array(coefs), axis=0)


def plot_aac_mci_grid(fi_df, models_dir, out_path):
  """
  6x4 grid of top-10 Swiss-Prot-only AAC MCI scores (5-fold mean ± s.d.),
  colored by the mean linear SVM coefficient sign across the 5 folds.
  """
  aac = fi_df[fi_df['Feature_Group'] == 'aac'].copy()
  ordered_pairs = [f"{p[1]}_vs_{p[2]}" for p in get_all_pairs()]
  fam_map = {f"{p[1]}_vs_{p[2]}": (p[1], p[2]) for p in get_all_pairs()}

  nrows, ncols = 6, 4
  fig, axes = plt.subplots(nrows, ncols, figsize=(15.2, 16.4), sharey=True)
  axes = axes.flatten()

  for i, pair in enumerate(ordered_pairs):
    ax = axes[i]
    sub = aac[aac['Pair'] == pair].sort_values('MCI_Score', ascending=False).head(10)
    mean_c = get_mean_coefs(models_dir, pair)

    labels = sub['Amino_Acid'].tolist()
    means = sub['MCI_Score'].to_numpy()
    stds = sub['MCI_Score_Std'].to_numpy()
    idxs = sub['Feature_Idx'].astype(int).to_numpy()
    colors = [COLOR_FAM2 if mean_c[idx] >= 0 else COLOR_FAM1 for idx in idxs]

    x = np.arange(len(labels))
    yerr_low = np.minimum(stds, means)
    yerr_high = np.minimum(stds, 1.0 - means)
    ax.bar(x, means, color=colors, edgecolor='white', linewidth=0.5, width=0.72, zorder=3)
    ax.errorbar(x, means, yerr=[yerr_low, yerr_high], fmt='none', ecolor='#333333',
                elinewidth=0.9, capsize=2.0, alpha=0.8, zorder=4)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5, fontweight='bold')
    for tick, c in zip(ax.get_xticklabels(), colors):
      tick.set_color(c)

    ax.set_ylim(0.0, 1.16)
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.tick_params(axis='y', labelsize=8.5)
    ax.grid(axis='y', linestyle='--', alpha=0.4, zorder=0)
    ax.set_title(PAIR_TITLES[pair], fontsize=10.2, fontweight='bold', pad=6)

    f1, f2 = fam_map[pair]
    h1 = mpatches.Patch(color=COLOR_FAM1, label=FAMILY_SHORT[f1])
    h2 = mpatches.Patch(color=COLOR_FAM2, label=FAMILY_SHORT[f2])
    ax.legend(handles=[h1, h2], loc='upper right', fontsize=7.6, frameon=True,
              facecolor='white', edgecolor='#E0E0E0', framealpha=0.92,
              handlelength=1.0, handletextpad=0.4, borderpad=0.3)

  for col in range(ncols):
    axes[(nrows - 1) * ncols + col].set_xlabel('Top-10 Amino Acids (ranked by mean MCI)', fontsize=9.0)
  for row in range(nrows):
    axes[row * ncols].set_ylabel('MCI Score', fontsize=9.5, fontweight='bold')

  fig.tight_layout(h_pad=1.6, w_pad=0.9)
  os.makedirs(os.path.dirname(out_path), exist_ok=True)
  fig.savefig(out_path, dpi=300, bbox_inches='tight')
  plt.close(fig)
  print(f'Saved {out_path}')


def plot_mci_stability_and_overlap(fi_df, out_path):
  """
  Two-panel diagnostic figure:
    (a) Mean pairwise Jaccard overlap of top-10 amino acids across the 5 representations.
    (b) Per-fold AAC MCI rank stability (mean pairwise Spearman rho across 10 fold pairs).
  """
  fgs = ['aac', 'dpc', '2oaac', 'tpc', '3oaac']
  fg_labels = ['AAC', 'DPC', '2-OAAC', 'TPC', '3-OAAC']
  pairs = sorted(fi_df['Pair'].unique())

  jac_mat = np.zeros((len(fgs), len(fgs)))
  for i, f1 in enumerate(fgs):
    for j, f2 in enumerate(fgs):
      vals = []
      for p in pairs:
        s1 = set(fi_df[(fi_df['Pair'] == p) & (fi_df['Feature_Group'] == f1)].nlargest(10, 'MCI_Score')['Amino_Acid'])
        s2 = set(fi_df[(fi_df['Pair'] == p) & (fi_df['Feature_Group'] == f2)].nlargest(10, 'MCI_Score')['Amino_Acid'])
        vals.append(len(s1 & s2) / len(s1 | s2))
      jac_mat[i, j] = float(np.mean(vals))

  rv = hypergeom(20, 10, 10)
  rand_jac = sum(rv.pmf(k) * (k / (20 - k)) for k in range(11))

  # Fold-to-fold Spearman rho for AAC MCI
  aac = fi_df[fi_df['Feature_Group'] == 'aac']
  rho_rows = []
  for p in pairs:
    sub = aac[aac['Pair'] == p].sort_values('Feature_Idx')
    rs = []
    for a in range(5):
      for b in range(a + 1, 5):
        r, _ = spearmanr(sub[f'MCI_Score_Fold{a}'], sub[f'MCI_Score_Fold{b}'])
        if np.isfinite(r):
          rs.append(r)
    rho_rows.append((p, float(np.mean(rs))))
  rho_rows.sort(key=lambda x: x[1])

  fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(12.6, 5.8), gridspec_kw={'width_ratios': [0.92, 1.32]}
  )

  im = ax1.imshow(jac_mat, cmap='Blues', vmin=0.25, vmax=1.0)
  ax1.set_xticks(range(len(fgs)))
  ax1.set_yticks(range(len(fgs)))
  ax1.set_xticklabels(fg_labels, fontsize=9.5, fontweight='bold')
  ax1.set_yticklabels(fg_labels, fontsize=9.5, fontweight='bold')
  for i in range(len(fgs)):
    for j in range(len(fgs)):
      val = jac_mat[i, j]
      txt_color = 'white' if val >= 0.65 else '#222222'
      ax1.text(j, i, f'{val:.2f}', ha='center', va='center',
               fontsize=9.5, fontweight='bold', color=txt_color)
  cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
  cbar.set_label('Mean Jaccard Overlap', fontsize=9)
  ax1.set_title(f'(a) Top-10 AA Overlap (Random = {rand_jac:.2f})', fontsize=10.8, fontweight='bold', pad=10)
  ax1.spines['top'].set_visible(True)
  ax1.spines['right'].set_visible(True)

  y_pos = np.arange(len(rho_rows))
  vals = [r[1] for r in rho_rows]
  labels = [PAIR_TITLES[r[0]].replace('Hb-', 'Hemoglobin-') for r in rho_rows]
  bar_colors = ['#0072B2' if v >= 0.5 else ('#56B4E9' if v >= 0.0 else '#D55E00') for v in vals]

  ax2.barh(y_pos, vals, color=bar_colors, height=0.72, edgecolor='white', lw=0.4, zorder=3)
  ax2.axvline(0.0, color='#444444', lw=0.9, zorder=2)
  med_rho = float(np.median(vals))
  ax2.axvline(med_rho, color='#C0392B', linestyle='--', lw=1.2,
              label=f'Median $\\rho$ = {med_rho:.2f}', zorder=4)
  ax2.set_yticks(y_pos)
  ax2.set_yticklabels(labels, fontsize=8.0)
  ax2.set_xlim(0.0, 1.04)
  ax2.set_xlabel(r'Mean Pairwise Spearman $\rho$ Across 5 Folds', fontsize=9.8, fontweight='bold')
  ax2.set_title('(b) AAC MCI Rank Stability Across Folds', fontsize=10.8, fontweight='bold', pad=10)
  ax2.grid(axis='x', linestyle='--', alpha=0.45, zorder=0)
  ax2.legend(loc='lower right', fontsize=8.5, frameon=True,
             facecolor='white', edgecolor='#D0D3D4', framealpha=0.95)

  fig.tight_layout(w_pad=2.4)
  os.makedirs(os.path.dirname(out_path), exist_ok=True)
  fig.savefig(out_path, dpi=300, bbox_inches='tight')
  plt.close(fig)
  print(f'Saved {out_path}')


def main():
  import argparse
  parser = argparse.ArgumentParser()
  parser.add_argument('--fi-file', type=str, default=os.path.join(RESULTS_DIR, 'feature_importance_scores_swissprot_only.csv'))
  parser.add_argument('--models-dir', type=str, default=os.path.join(BASE_DIR, 'saved_classifiers_swissprot'))
  parser.add_argument('--out-dir', type=str, default=os.path.join(RESULTS_DIR, 'figures'))
  args = parser.parse_args()

  setup_style()
  fi_df = pd.read_csv(args.fi_file)
  models_dir = args.models_dir
  out_dir = args.out_dir
  paper_fig_dir = os.path.join(BASE_DIR, 'paralog-paper', 'review_commons', 'Figures')
  os.makedirs(out_dir, exist_ok=True)

  f1 = 'aac_mci_scores_swissprot.png'
  f2 = 'mci_stability_and_overlap.png'

  plot_aac_mci_grid(fi_df, models_dir, os.path.join(out_dir, f1))
  plot_mci_stability_and_overlap(fi_df, os.path.join(out_dir, f2))

  if os.path.isdir(paper_fig_dir):
    for fname in (f1, f2):
      src = os.path.join(out_dir, fname)
      dst = os.path.join(paper_fig_dir, fname)
      with open(src, 'rb') as fin, open(dst, 'wb') as fout:
        fout.write(fin.read())
      print(f'Copied to {dst}')


if __name__ == '__main__':
  main()
